"""v0.9.3: previous source exclusions are not silently sent to paid LLMs.

Fresh/unreviewed source and old positive review choices remain fully optional.
Unverifiable explicit exclusions require human confirmation to prevent
accidental transmission of previously excluded text.
"""
from __future__ import annotations
import tempfile
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.io_utils import write_json
from src.pipeline.pre_llm_review import (
    new_review, set_evidence_decision, refresh_review, reviewed_selection,
    ReviewRequired, confirm_refresh,
)


class R:
    entries = {'property': []}
    by_iri = {}


def st(text='The measured resistivity is 12 ohm.'):
    return {
        'title': 'A paper',
        'sections': [{'id':'S','heading':'Results','role':'results'}],
        'paragraphs':[{'id':'P','section_id':'S','role':'results','page':1,'text':text},
                      {'id':'P2','section_id':'S','role':'results','page':1,'text':'Sample cooled to 5 K.'}],
        'semantic_evidence':[{'id':'P:s1','paragraph_id':'P','section_id':'S',
                              'section_role':'results','page':1,'source_kind':'text',
                              'sentence':text,'span_start':0,'span_end':len(text)},
                             {'id':'P2:s1','paragraph_id':'P2','section_id':'S',
                              'section_role':'results','page':1,'source_kind':'text',
                              'sentence':'Sample cooled to 5 K.', 'span_start':0, 'span_end':21}],
        'figures':[],'tables':[],
    }


def cand(st_, key):
    return {'candidate_fingerprint':key,'resolver_fingerprint':key,
            'candidates':[],'evidence_blocks':[], 'concept_registry':[], 'acronyms':[]}


def main():
    old=st(); c1=cand(old,'v1'); r=R()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'pre_llm_review.json'
        rev=new_review(old,c1)
        write_json(path,rev)
        new_c=cand(old,'v2')
        mig=refresh_review(path,old,new_c,r)['review']
        # No human review decisions: the normal optional workflow continues.
        selected=reviewed_selection(old,new_c,mig,r)
        assert [e['id'] for e in selected['extract']]==['P:s1','P2:s1']
        assert not selected['approved_visuals'] and not selected['hints']
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'pre_llm_review.json'
        rev=new_review(old,c1)
        set_evidence_decision(rev,'P:s1','exclude')
        write_json(path,rev)
        new_c=cand(old,'v2')
        mig=refresh_review(path,old,new_c,r)['review']
        selected=reviewed_selection(old,new_c,mig,r)
        assert 'P:s1' not in {e['id'] for e in selected['extract']}, 'Previously excluded source was silently included'
        assert mig['evidence']['P:s1']['decision']=='pending', 'Migrated manifest mutated'
        assert mig['refresh']['status']=='awaiting_confirmation'
        assert refresh_review(path,old,new_c,r)['status']=='current'
        # A second changed source must not silently remove the first pending exclusion.
        newer=st('The measured resistivity is 13 ohm.')
        newer_c=cand(newer,'v3')
        try:
            refresh_review(path,newer,newer_c,r)
        except ReviewRequired as exc:
            assert 'prior source review' in str(exc)
        else:
            raise AssertionError('Nested refresh lost previous explicit exclusion')
        write_json(path,rev)  # separate stale-source case, starting from original explicit exclusion
        after=refresh_review(path,newer,newer_c,r)['review']
        try:
            reviewed_selection(newer,newer_c,after,r)
        except ReviewRequired as exc:
            assert 'exclusion' in str(exc)
        else:
            raise AssertionError('Unverifiable exclusion silently sent to the LLM')
        # A deliberate discard of old decisions permits automatic source inclusion.
        confirm_refresh(path,newer,newer_c,r,accept_verified=False)
        from src.pipeline.io_utils import read_json
        selected=reviewed_selection(newer,newer_c,read_json(path),r)
        assert selected['extract']
    print('PASS: optional default, verified exclusion guard, changed-source block, intentional discard')


if __name__=='__main__':
    main()
