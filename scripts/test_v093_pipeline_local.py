"""Offline v0.9.3 real-OWL integration: immutable source/LLM, local override, no new paid calls."""
from __future__ import annotations
import sys, tempfile, types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.config import Config
from src.pipeline.runner import Pipeline
from src.pipeline.post_llm_review import set_mapping_override
from src.pipeline.io_utils import StageStore


def main(owl):
    # Minimal test containers may not include the Anthropic SDK. No live calls.
    if 'anthropic' not in sys.modules:
        try:
            import anthropic
        except ImportError:
            sys.modules['anthropic'] = types.SimpleNamespace(
                transform_schema=lambda schema: schema.model_json_schema())
    from reportlab.pdfgen import canvas
    with tempfile.TemporaryDirectory() as dirname:
        root=Path(dirname)
        pdf=root/'paper.pdf'
        c=canvas.Canvas(str(pdf),pagesize=(612,792));c.setFont('Helvetica',11)
        for y,t in [(740,'Small scientific study'),(720,'Methods'),
            (690,'Single crystals of Ni3In2S2 were synthesized and measured.'),
            (660,'Results'),
            (635,'Magnetoresistance of Ni3In2S2 was 45% at 2.5 K and 9 T.'),
            (611,'The observed signal was consistent with earlier work [12].')]:
            c.drawString(46,y,t)
        c.save()
        calls=[]
        def mock(label,schema,task,document):
            calls.append(label)
            if label.startswith('alg_context3a'):
                return {'entities': [], 'contextual_links': [{
                    'subject_text': 'Ni3In2S2', 'relation_phrase': 'unsupported phrase',
                    'object_text': 'Ni3In2S2', 'subject_term_id': None,
                    'object_term_id': None, 'scope': 'reported',
                    'evidence': [{'paragraph_id': 'P3', 'quote': 'Magnetoresistance'}],
                    'probability': 0.9}], 'assessments': []}
            if label.startswith('alg_context3b'):
                return {'applications': [],'comparisons':[], 'assessments':[]}
            raise AssertionError('unexpected model call '+label)
        cfg=Config(project_root=root,ontology_file=owl,profile_file=ROOT/'ontology/slice_manifest.json',
                   parser='pdfplumber',table_vision='never',figure_vision=False,
                   allow_live_calls=False,extraction_mode='algorithmic')
        pl=Pipeline(cfg,mock_responder=mock)
        r=pl.run_paper(pdf,until='resolve')
        assert 'context_reconcile' in r and 'post_llm_review' in r
        assert 'resolve' in r and 'semantic_escalation' in r
        assert r['semantic_escalation']['skipped']
        original_calls=len(calls)
        assert original_calls in (1,2),calls
        store=StageStore(cfg.outputs_dir,r['paper_id'])
        assert list((store.dir/'snapshots').glob('preflight_package_*.json'))
        assert list((store.dir/'snapshots').glob('original_pass3_*.json'))
        original_pass3=(store.dir/'pass3.json').read_bytes()
        # Make an explicit active-OWL manual class choice, without touching source.
        eligible=[m for m in r['post_llm_review']['mappings']
                  if (m['role'] in ('measurement_property','measurement_technique')
                      and m['group'] in pl.ontology_resolver.entries)]
        assert eligible, 'No mapped material-science measurement available to override'
        item=eligible[0]; group=item['group']
        active=next(iter(pl.ontology_resolver.entries[group]))
        set_mapping_override(store.dir/'mapping_decisions.json',item,active.iri,
                             pl.ontology_resolver,note='Test reviewer chose an active ontology IRI')
        rerun=pl.recompute_local_mappings(r['paper_id'])
        assert rerun['llm_calls']==0
        assert len(calls)==original_calls
        assert (store.dir/'pass3.json').read_bytes()==original_pass3
        assert rerun['ontology_resolve']['mapping_override_audit']['applied']
        # A regular pipeline rerun must also reuse its original paid extraction.
        again=pl.run_paper(pdf,until='resolve')
        assert len(calls)==original_calls
        assert again['ontology_resolve']['mapping_override_audit']['applied']
        print('PASS: immutable snapshots, optional local override, review manifest, zero new paid calls')

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--owl',type=Path,default=ROOT/'ontology/matsci-v11-evidence-context-enriched.owl')
    args=a.parse_args();main(args.owl.resolve())
