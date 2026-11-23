"""Offline checks for v0.9.2 prompt deduplication, selective 3b and estimates.

Run: python scripts/test_compact_context_v092.py
No OWL parse, provider calls or Neo4j access required.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.algorithmic_context import (
    context3a_input, context3b_input, planned_context_inputs,
    run_algorithmic_context, _registry_view_for_packet,
)
from src.pipeline.ontology_context import compact_terms_for_packet, llm_terms_for_packet
from src.pipeline.cost import estimate, OUTPUT_GUESS, PRICES


def fixture():
    texts = {
        'P1': 'A single crystal of Ni3In2S2 was synthesized.',
        'P2': 'Magnetoresistance of Ni3In2S2 was measured at 2 K.',
        'P3': 'Our magnetoresistance result agrees with prior work [12].',
    }
    e = lambda k: [{'paragraph_id': k, 'quote': texts[k]}]
    reg = {
        'pass1': {
            'materials': [{'id': 'M1', 'name': 'Ni3In2S2', 'formula': 'Ni3In2S2', 'evidence': e('P1')}],
            'samples': [{'id': 'S1', 'name_in_paper': 'single crystal',
                         'material_ids': ['M1'], 'evidence': e('P1')}],
            'process_steps': [{'id': 'PR1', 'name_in_text': 'synthesized', 'evidence': e('P1')}],
        },
        'pass2': {'measurements': [{'id': 'ME1', 'property_name_in_text': 'magnetoresistance',
                                    'technique_name_in_text': 'transport', 'value_text': None,
                                    'sample_ids': ['S1'], 'material_ids': ['M1'], 'evidence': e('P2')}]},
        'ontology_term_candidates': [],
        'context_questions': [
            {'id': 'AMB1', 'paragraph_id': 'P2', 'evidence_id': 'P2:s1',
             'issue_kind': 'relation_context', 'reason': 'measurement sample ambiguous',
             'question': 'Clarify sample association.', 'related_term_ids': ['T1'], 'candidate_values': []},
            {'id': 'AMB2', 'paragraph_id': 'P2', 'evidence_id': 'P2:s1',
             'issue_kind': 'relation_context', 'reason': 'measurement sample ambiguous',
             'question': 'Clarify sample association.', 'related_term_ids': ['T2'], 'candidate_values': []},
            {'id': 'AMB3', 'paragraph_id': 'P3', 'evidence_id': 'P3:s1',
             'issue_kind': 'assertion_context', 'reason': 'publication attribution ambiguous',
             'question': 'Separate cited and current work.', 'related_term_ids': [], 'candidate_values': []},
        ],
        'ambiguities': [],
    }
    def term(n, pid, status='exact_match', ambiguous=False):
        return {'id': f'T{n}', 'evidence_id': f'{pid}:s1', 'paragraph_id': pid,
                'canonical_term': 'magnetoresistance', 'surface_terms': ['MR'],
                'scientific_role': 'property', 'match_status': status,
                'source_spans': [[0,2]], 'possible_meanings': [
                    {'label': 'Magnetoresistance', 'candidate_kind': 'exact_source_match',
                     'related_terms': [{'term': 'Resistance', 'relation': 'broader'}],
                     'relationship_hints': [{'relationship': 'can characterize'}]}] + (
                    [{'label': 'Magnetic resistance model', 'candidate_kind': 'suggestion',
                      'related_terms': [], 'relationship_hints': []}] if ambiguous else [])}
    reg['ontology_term_candidates'] = [term(1,'P2'), term(2,'P3'), term(3,'P3', status='ambiguous', ambiguous=True)]
    structure = {'paragraphs': [{'id': k, 'text': text} for k,text in texts.items()],
                 'semantic_evidence': [{'id': k + ':s1', 'paragraph_id': k, 'sentence': text}
                                       for k,text in texts.items()],
                 'source_assertions': [{'paragraph_id': 'P3', 'claim_kind': 'comparison'}]}
    blocks = [f'[{k} | Results | page 1 | sentence {k}:s1 | PRIMARY]\n{text}'
              for k,text in texts.items()]
    docs = [{'chunk': 0, 'paragraph_ids': list(texts), 'text':
             'PAPER TITLE: Example\n\n'+'\n\n'.join(blocks)}]
    return reg, structure, docs, texts


def test_compact():
    reg, st, docs, texts = fixture()
    d = docs[0]
    terms = compact_terms_for_packet(reg, d['paragraph_ids'])
    assert len(terms['concepts']) == 1, terms
    assert len(terms['mentions']) == 3
    assert len({m[-1] for m in terms['mentions']}) == 1
    assert all('iri' not in str(c).lower() for c in terms['concepts'].values())
    assert 'possible_relationships' in next(iter(terms['concepts'].values())), 'ambiguous match needs hints'
    src, task = context3a_input(reg,d)
    obj = json.loads(task.split('\n',1)[1].split('\nExtract',1)[0])
    assert len(obj['questions']) == 2, obj['questions']
    assert set(obj['questions'][0]['issues'][0]['ids']) == {'AMB1','AMB2'}
    assert len(obj['registry']['materials']) == 1
    # There is exactly one source copy; task contains only IDs and term forms.
    assert texts['P2'] in src['text'] and texts['P2'] not in task
    assert texts['P3'] not in task
    # 3b references only comparison-relevant source evidence.
    b = context3b_input(reg,st,d)
    assert b is not None
    bdoc,btask = b
    assert texts['P3'] in bdoc['text']
    assert texts['P2'] in bdoc['text'] and texts['P1'] not in bdoc['text']
    assert 'possible_relationships' not in btask
    assert texts['P3'] not in btask
    assert 'AMB3' in btask and 'AMB1' not in btask
    assert 'possible_relationships' not in btask
    # Check within-packet registry scoping and cross-referenced sample identities.
    local = _registry_view_for_packet(reg, ['P2'])
    assert {s['id'] for s in local['samples']} == {'S1'}
    assert {m['id'] for m in local['materials']} == {'M1'}
    assert not local['process_steps']
    old_view = {'registry': {'materials': reg['pass1']['materials'],
                             'samples': reg['pass1']['samples'],
                             'process_steps': reg['pass1']['process_steps'],
                             'measurements': reg['pass2']['measurements']},
                'terms': llm_terms_for_packet(reg,d['paragraph_ids']),
                'questions': reg['context_questions']}
    old_size = 2*len(json.dumps(old_view,ensure_ascii=False))
    new_size = len(task)+len(btask)
    assert new_size < old_size, (new_size,old_size)
    return reg,st,docs,texts,old_size,new_size


def test_call_skips(reg,structure,docs,texts):
    class Mock:
        def __init__(self): self.calls=[]
        def ask(self,label,*,system,document,task,schema,paper_id):
            self.calls.append((label,document,task))
            if '3a' in label:
                return {'entities': [], 'contextual_links': [], 'assessments': []}
            return {'applications': [], 'comparisons': [], 'assessments': []}
    mock=Mock()
    run_algorithmic_context(mock, docs, reg, structure, 'PAPER')
    assert len(mock.calls)==2
    assert texts['P3'] in mock.calls[0][1] and texts['P3'] in mock.calls[1][1]
    assert texts['P2'] in mock.calls[1][1] and texts['P1'] not in mock.calls[1][1]
    reg2 = {**reg, 'context_questions': []}
    doc2 = {**docs[0], 'paragraph_ids':['P1','P2'],
            'text': '\n\n'.join(docs[0]['text'].split('\n\n')[:3])}
    mock2=Mock()
    run_algorithmic_context(mock2,[doc2],reg2,structure,'PAPER2')
    assert len(mock2.calls)==1 and mock2.calls[0][0].startswith('alg_context3a')
    return doc2


def test_cost(reg,st,docs,doc2):
    plans=planned_context_inputs(reg,st,docs)
    assert len(plans)==1 and plans[0]['run3b']
    rows=[]
    for doc in (docs[0], doc2):
        p=planned_context_inputs(reg,st,[doc])[0]
        tokens=lambda t: (len(t)+2)//3
        rows.append({'paper_id':'P','doc_tokens':[tokens(doc['text'])],
                     'images':0,'saved':False, 'algorithmic_inputs_by_chunk':[
             {'source3a_tokens':tokens(p['source3a']),
              'task3a_tokens':tokens(p['task3a']),
              'source3b_tokens':tokens(p['source3b']) if p['run3b'] else 0,
              'task3b_tokens':tokens(p['task3b']) if p['run3b'] else 0,
              'run3b':p['run3b']} ]})
    output={k:(*v,'assumed') for k,v in OUTPUT_GUESS.items()}
    billed=estimate('claude-sonnet-5-5', 200, rows, output, passes=2, mode='algorithmic')
    assert billed['calls']==3, billed
    assert billed['rows'][0]['calls']==2 and billed['rows'][1]['calls']==1
    assert PRICES['claude-sonnet-5-5'][2]==.10

if __name__=='__main__':
    args=test_compact()
    test_call_skips(*args[:4])
    no_3b={**args[2][0], 'paragraph_ids':['P1','P2'],
          'text':'\n\n'.join(args[2][0]['text'].split('\n\n')[:3])}
    test_cost(args[0],args[1],args[2],no_3b)
    print('PASS: ontology concept deduplication and ambiguity-only neighbors')
    print('PASS: compact local registry, evidence-ID question grouping, no duplicated source')
    print('PASS: selective 3b evidence, 3b skip, prompt-cost builder parity')
    print(f'Example supplemental task chars (synthetic): {args[4]} old -> {args[5]} new')
