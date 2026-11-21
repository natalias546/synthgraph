"""v0.9.3 optional human mapping overlay, stale-source rejection, per-mapping audit."""
from __future__ import annotations
import sys,tempfile,copy
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.post_llm_review import (set_mapping_override,read_mapping_decisions,
    apply_mapping_overrides,build_post_llm_manifest)
from src.pipeline.mapping_dependencies import mapping_id,source_hash


def fixture():
    text='Magnetoresistance was observed in the crystal.'
    st={'paragraphs':[{'id':'P1','text':text}],
        'semantic_evidence':[{'id':'P1:s1','paragraph_id':'P1','sentence':text}]}
    obj={'id':'ME1','property_name_in_text':'Magnetoresistance','property_class':'OTHER',
         'property_iri':None,'proposed_property_label':'MR',
         'evidence':[{'paragraph_id':'P1','quote':'Magnetoresistance was observed'}]}
    extraction={'pass1':{'materials':[],'samples':[],'process_steps':[]},
                'pass2':{'measurements':[obj]},'pass3':{'entities':[],'applications':[],'relations':[], 'context_links':[]},
                'ontology_resolution':[{'id':'ME1','role':'measurement_property','group':'property',
                    'status':'missing_class','matched_iri':None,'term':'Magnetoresistance',
                    'candidates':[],'requires_review':True,'reason':'No exact active label'}]}
    entry=SimpleNamespace(group='property', iri='urn:valid-property',label='Magnetoresistance',synonyms=())
    resolver=SimpleNamespace(by_iri={('property','urn:valid-property'):entry},
                              entries={'property':[entry]},fingerprint='ontology-test',
                              _hits=lambda group,term: [(entry,'exact_label')] if term=='Magnetoresistance' else [])
    return st,extraction,resolver


def test_overlay():
    st,p,resolver=fixture()
    val={'items':[{'id':'ME1','status':'needs_review'}]}
    manifest=build_post_llm_manifest(val,p,st,resolver)
    assert manifest['mappings'] and manifest['mappings'][0]['review_status']=='not reviewed'
    item=manifest['mappings'][0]
    assert item['mapping_status']=='unmatched'
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)/'mapping_decisions.json'
        try:
            set_mapping_override(path,item,'urn:invented',resolver)
            raise AssertionError('invalid IRI accepted')
        except ValueError:
            pass
        decisions=set_mapping_override(path,item,'urn:valid-property',resolver,note='confirmed in paper')
        assert path.exists() and decisions['decisions'][0]['review_status']=='reviewed'
        applied=apply_mapping_overrides(p,decisions,resolver,st)
        assert applied['pass2']['measurements'][0]['property_iri']=='urn:valid-property'
        assert applied['mapping_override_audit']['applied']
        assert p['pass2']['measurements'][0]['property_iri'] is None, 'original extraction overwritten'
        manifest2=build_post_llm_manifest(val,applied,st,resolver,decisions,manifest)
        assert manifest2['mappings'][0]['review_status']=='reviewed'
        assert manifest2['invalidated_mapping_ids']
        changed=copy.deepcopy(st)
        changed['paragraphs'][0]['text']='The crystal magnetoresistance was measured.'
        assert apply_mapping_overrides(p,decisions,resolver,changed)['mapping_override_audit']['skipped']
        # Repeated explicit overrides create a timestamped backup.
        set_mapping_override(path,item,'urn:valid-property',resolver,note='confirmed again')
        assert list(Path(root).glob('mapping_decisions.backup_*.json'))
    print('PASS: active IRI required; source-current overlay; originals immutable; mapping invalidation')

if __name__=='__main__':test_overlay()
