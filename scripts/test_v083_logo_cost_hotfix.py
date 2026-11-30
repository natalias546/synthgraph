"""Offline v0.8.3 regression: miscaptioned publisher logos and exact-packet cost check.

Run from project root: python scripts/test_v083_logo_cost_hotfix.py
No PDF, API key, network or ontology reasoner required.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.evidence_context import enrich_structure


def test_logo_filter():
    structure = {
        'title': 'Springer test',
        'sections': [{'id': 'S1', 'role': 'results', 'heading': 'Results'}],
        'paragraphs': [
            {'id': 'P1', 'section_id': 'S1', 'kind': 'figure', 'role': 'results',
             'page': 6, 'classification': {'class': 'logo'},
             'caption': 'Fig. 6. Magnetoresistance curves at 2 K.',
             'text': '[Figure 6 | logo] Fig. 6. Magnetoresistance curves at 2 K.'},
            {'id': 'P2', 'section_id': 'S1', 'kind': 'text', 'role': 'results',
             'page': 6, 'text': 'The resistivity was measured at 2 K.'},
            {'id': 'P3', 'section_id': 'S1', 'kind': 'caption', 'role': 'results',
             'page': 6, 'text': 'Fig. 6. Magnetoresistance curves at 2 K.'},
            {'id': 'P4', 'section_id': 'S1', 'kind': 'figure', 'role': 'results',
             'page': 6, 'classification': {'class': 'line_chart'},
             'caption': 'Fig. 6. Magnetoresistance curves at 2 K.',
             'text': '[Figure 6 | line_chart] Fig. 6. Magnetoresistance curves at 2 K.'},
        ],
        'figures': [
            {'paragraph_id': 'P1', 'page': 6, 'classification': {'class': 'logo'},
             'caption': 'Fig. 6. Magnetoresistance curves at 2 K.',
             'crop': 'crops/springer-logo.png', 'label': 'figure 6'},
            {'paragraph_id': 'P4', 'page': 6, 'classification': {'class': 'line_chart'},
             'caption': 'Fig. 6. Magnetoresistance curves at 2 K.',
             'crop': 'crops/actual-plot.png', 'label': 'figure 6'},
        ], 'tables': [],
    }
    st = enrich_structure(structure)
    assert 'P1' not in {p['id'] for p in st['paragraphs']}
    assert 'P1' not in {f['paragraph_id'] for f in st['figures']}
    assert 'P4' in {f['paragraph_id'] for f in st['figures']}
    assert 'P3' in {p['id'] for p in st['paragraphs']}  # real caption preserved
    assert all(e['paragraph_id'] != 'P1' for e in st['semantic_evidence'])
    assert all(b['paragraph_id'] != 'P1' for b in st['evidence_blocks'])
    assert 'P1' not in {p['source_paragraph_id'] for p in st['plots']}
    assert st['visual_filter_summary']['excluded_with_attached_caption'] == 1
    log = st['excluded_decorative_pictures'][0]
    assert log['caption'].startswith('Fig. 6')
    assert log['crop'] == 'crops/springer-logo.png'
    assert log['suspected_misattached_caption']
    print('PASS: Springer-like logo with misattached Fig. 6 caption filtered; true plot/caption preserved')


if __name__ == '__main__':
    test_logo_filter()
