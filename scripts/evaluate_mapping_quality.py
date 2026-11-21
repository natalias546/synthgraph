"""Evaluate mapping outcomes against manually labeled evidence (no model calls).

Usage:
  python scripts/evaluate_mapping_quality.py gold.jsonl predictions.jsonl
Each JSONL row: {"mapping_id":"...", "iri":"..." | null}
Predictions may also use ``matched_iri``. Null means abstained/unresolved.
Metrics are computed only for IDs in gold; unjudged predictions are excluded.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path


def _load(path):
    rows=[json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    if len({r['mapping_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate mapping IDs in '+str(path))
    return {r['mapping_id']: r.get('iri',r.get('matched_iri')) for r in rows}


def evaluate(gold,pred):
    ids=set(gold)
    tp=sum(gold[i] is not None and pred.get(i)==gold[i] for i in ids)
    wrong=sum(pred.get(i) is not None and pred.get(i)!=gold[i] for i in ids)
    missing=sum(gold[i] is not None and pred.get(i) is None for i in ids)
    abstained=sum(pred.get(i) is None for i in ids)
    correct_null=sum(gold[i] is None and pred.get(i) is None for i in ids)
    return {'n_labeled':len(ids),'correct_mapping':tp,'wrong_or_false_mapping':wrong,
            'missed_known_mapping':missing,'abstained':abstained,
            'correct_abstention':correct_null,
            'precision':tp/(tp+wrong) if tp+wrong else None,
            'recall':tp/(tp+missing+wrong) if tp+missing+wrong else None,
            'false_canonical_edge_rate':wrong/max(1,tp+wrong),
            'abstention_rate':abstained/max(1,len(ids))}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('gold',type=Path);ap.add_argument('predictions',type=Path)
    ns=ap.parse_args();print(json.dumps(evaluate(_load(ns.gold),_load(ns.predictions)),indent=2))
