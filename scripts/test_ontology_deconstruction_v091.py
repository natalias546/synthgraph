"""Offline source-once, terminology-neighborhood, and provenance-payload checks.

Run: python scripts/test_ontology_deconstruction_v091.py --owl ontology/matsci-v11-evidence-context-enriched.owl
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology_loader import Ontology, Profile
from src.ontology_resolver.resolver import OntologyResolver, normalize
from src.pipeline.evidence_context import enrich_structure
from src.pipeline.pre_llm_review import make_candidates, new_review, reviewed_selection
from src.pipeline.algorithmic_extraction import build_algorithmic_registry, _source_quantities
from src.pipeline.algorithmic_context import run_algorithmic_context
from src.pipeline.ontology_context import llm_terms_for_packet


def test_real_owl(owl: Path):
    res = OntologyResolver(Profile(Ontology(owl), ROOT / 'ontology/slice_manifest.json'))
    source = ('The surface morphology and elemental compositions were examined by '
              'performing scanning electron microscopy (SEM) and energy-dispersive '
              'X-ray analysis (EDAX) measurements using Zeiss EVO-50.')
    claim = ('Whereas, in the third step the sample is slowly cooled down to 800 °C '
             'with a cooling rate of 1 °C/h and thereafter, the sample is air quenched.')
    paragraphs = [
        {'id': 'P1', 'section_id': 'S1', 'role': 'methods', 'kind': 'text', 'page': 1, 'text': source},
        {'id': 'P2', 'section_id': 'S1', 'role': 'methods', 'kind': 'text', 'page': 1, 'text': claim},
        {'id': 'P3', 'section_id': 'S1', 'role': 'results', 'kind': 'text', 'page': 1,
         'text': 'Ni 3 In 2 S 2 exhibits magnetoresistance of 45% at 2 K.'},
    ]
    structure = enrich_structure({'title': 'Test', 'sections': [], 'paragraphs': paragraphs,
                                  'figures': [], 'tables': []})
    cands = make_candidates(structure, res)
    selection = reviewed_selection(structure, cands, new_review(structure, cands), res)
    registry = build_algorithmic_registry(structure, cands, selection, res)
    inventory = registry['ontology_term_candidates']
    assert inventory, 'Scientific term deconstruction returned no candidates'
    sem = [row for row in inventory if normalize(row['canonical_term']) == 'scanning electron microscopy'
           and row['scientific_role'] == 'technique']
    assert len(sem) == 1, sem
    assert {'SEM', 'scanning electron microscopy'} <= set(sem[0]['surface_terms']), sem[0]
    assert any(x.get('label') == 'scanning electron microscopy' for x in sem[0]['possible_meanings'])
    relationships = [h for m in sem[0]['possible_meanings'] for h in m['relationship_hints']]
    assert any('can characterize' in x['relationship'].lower() for x in relationships)
    assert all(h['asserted_in_source'] is False for h in relationships)
    element = [row for row in inventory if 'elemental compositions' in row['surface_terms']]
    assert element and any('composition' in m['label'].lower() for m in element[0]['possible_meanings'])
    morphological = [row for row in inventory if row['canonical_term'] == 'surface morphology']
    assert morphological and not any(m['label'] == 'surface energy' for m in morphological[0]['possible_meanings'])
    assert not any(q['canonical_term'] == '2 S' for q in inventory)
    assert not _source_quantities({'sentence': paragraphs[2]['text']})[0]['text'] == '2 S'
    assert registry['version'] == '1.1'
    assert registry['context_questions']
    assert all('sentence' not in q and 'clause' not in q for q in registry['context_questions'])
    assert all('sentence' not in q and 'candidate_terms' not in q for q in registry['assertion_context_questions'])

    docs = [{'chunk': 0, 'paragraph_ids': ['P1', 'P2', 'P3'],
             'text': '\n'.join(p['text'] for p in paragraphs)}]
    terms = llm_terms_for_packet(registry, ['P1', 'P2', 'P3'])
    assert terms and all('iri' not in str(t).lower() for t in terms)
    assert all('sentence' not in t and 'class_iri' not in t for t in terms)

    class Mock:
        tasks = []
        def ask(self, label, *, system, document, task, schema, paper_id):
            self.tasks.append((label, document, task))
            if label.startswith('alg_context3a'):
                return {'entities': [], 'contextual_links': [], 'assessments': []}
            return {'applications': [], 'comparisons': [], 'assessments': []}
    mock = Mock()
    run_algorithmic_context(mock, docs, registry, structure, 'PAPER')
    assert len(mock.tasks) == 2
    for _, doc, task in mock.tasks:
        assert source in doc and source not in task
        assert claim in doc and claim not in task
        assert doc.count(source) == 1 and doc.count(claim) == 1
        if '3a' in _:
            assert 'DECONSTRUCTED SCIENTIFIC TERMS' in task
            assert 'AMBIGUITIES' in task
            assert 'scanning electron microscopy' in task
        else:
            assert 'COMPARISON/APPLICATION CONTEXT' in task
            assert 'possible_relationships' not in task
        assert 'https://w3id.org' not in task
    print('PASS: source-once input; explicit assertion questions; aliases and ontology neighbors; no OWL class selection')
    print('PASS: no chemically spurious 2 S value; schema relationships are suggestions only')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--owl', type=Path, default=ROOT / 'ontology/matsci-v11-evidence-context-enriched.owl')
    args=parser.parse_args()
    test_real_owl(args.owl.resolve())
