"""v0.8.2: decorative Docling pictures never enter preflight or paid stages.

Run: python scripts/test_decorative_preflight_v082.py
No PDF, model key, or OWL file required.
"""
from __future__ import annotations
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.evidence_context import enrich_structure
from src.pipeline.source_objects import _visual_assessment
from src import extract as X
from src.pipeline.source_rdf import write_source_rdf


def main():
    st = {'title': 'Test', 'sections': [{'id':'S','heading':'Results','role':'results'}],
          'paragraphs':[], 'figures':[], 'tables':[]}
    examples = [
        ('P1', 'logo', '', 'FERMI LEVEL', True),
        ('P2', 'icon', '', 'DECORATIVE 5 K', True),
        ('P3', 'watermark', '', 'WATERMARK', True),
        ('P4', 'decorative', '', 'PAGE ORNAMENT', True),
        ('P5', 'logo', 'Fig. 5 SEM surface morphology', 'Fig. 5 SEM surface morphology', True),
        ('P6', 'photo', '', '[Figure 6 | photo]', False),
        ('P7', 'scatter_chart', 'Fig. 7 resistivity (%) vs magnetic field (T)',
         'Fig. 7 resistivity (%) vs magnetic field (T)', False),
        ('P8', 'logo', 'An unidentified decorative-like object',
         'An unidentified decorative-like object', True),
    ]
    for pid, cls, cap, text, _ in examples:
        st['paragraphs'].append({'id':pid, 'section_id':'S', 'role':'results', 'kind':'figure',
                                 'page':1, 'text':text, 'caption':cap, 'classification':{'class':cls}})
        st['figures'].append({'paragraph_id':pid, 'classification':{'class':cls}, 'caption':cap,
                              'page':1, 'crop':f'crops/{pid}.png', 'label':f'figure {pid}'})
    st['paragraphs'].append({'id':'P9','section_id':'S','role':'results','kind':'text',
                             'page':1, 'text':'Measured SEM morphology at 5 K.'})
    st['paragraphs'].append({'id':'P10','section_id':'S','role':'results','kind':'figure',
                             'page':1,'text':'[Figure | signature]', 'caption':'',
                             'classification':{'class':'signature'}})
    original_ids = {p['id'] for p in st['paragraphs']}
    st = enrich_structure(st)
    excluded = {'P1','P2','P3','P4','P5','P8','P10'}
    kept = original_ids-excluded
    assert {p['id'] for p in st['paragraphs']} == kept
    assert {f['paragraph_id'] for f in st['figures']} == {'P6','P7'}
    assert {x['paragraph_id'] for x in st['excluded_decorative_pictures']} == excluded
    assert st['visual_filter_summary']['excluded_decorative_pictures'] == 7
    assert 'P5' in {x['paragraph_id'] for x in st['excluded_decorative_pictures']}  # caption is not independent proof
    assert _visual_assessment({'classification':{'class':'logo'},'caption':'Fig. 6 SEM morphology'})[0] == 'decorative_logo'
    assert {e['paragraph_id'] for e in st['semantic_evidence']} == kept
    assert all(e['paragraph_id'] not in excluded for e in st['semantic_evidence'])
    assert all(b['paragraph_id'] not in excluded for b in st['evidence_blocks'])
    assert all(a['paragraph_id'] not in excluded for a in st['source_assertions'])
    assert not {p['source_paragraph_id'] for p in st['plots']}.intersection(excluded)
    # No hidden PR labels or evidence IDs are renumbered after filtering.
    assert 'P9:s1' in {e['id'] for e in st['semantic_evidence']}

    # The text Claude reads never contains decorative-figure text.
    docs=X.build_documents(st,st.get('title',''),('references','acknowledgements','author_info','front_matter_meta'),120000)
    combined='\n'.join(d['text'] for d in docs)
    assert 'DECORATIVE 5 K' not in combined
    assert 'PAGE ORNAMENT' not in combined
    assert 'FERMI LEVEL' not in combined
    assert st['visual_filter_summary']['excluded_with_attached_caption'] == 2
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        rdf=root/'source_records.ttl'
        write_source_rdf(st,rdf,'test')
        assert 'PLOT_P1' not in rdf.read_text()
        # Re-enriching is idempotent: the audit isn't duplicated.
        again=enrich_structure(st)
        assert len(again['excluded_decorative_pictures']) == 7
    print('PASS: decorative figures excluded from evidence, RDF and the text sent to Claude; kept in the audit list')

if __name__=='__main__':main()
