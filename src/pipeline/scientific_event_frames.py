"""Source-scoped intermediate records. All interpretations are candidates."""
from dataclasses import dataclass, field, asdict
from hashlib import sha256
import re


def stable_id(prefix, *parts):
    return prefix + sha256(repr(parts).encode()).hexdigest()[:20]


def span(e, start, end):
    toks=list(re.finditer(r'\w+|[^\w\s]',e['sentence']))
    indices=[i for i,t in enumerate(toks) if t.start()<end and start<t.end()]
    return {'token_span':[indices[0],indices[-1]+1] if indices else None, 'evidence_id': e['id'], 'paragraph_id': e.get('paragraph_id'),
            'start': start, 'end': end, 'quote': e['sentence'][start:end],
            'paragraph_start': (e['span_start'] + start if e.get('span_start') is not None else None)}


@dataclass
class ScientificEvent:
    id: str
    event_type: str
    category: str
    trigger: dict
    participants: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    preceding_event_ids: list = field(default_factory=list)
    parent_event_id: str | None = None
    step_index: int | None = None
    attribution: str = 'unspecified'
    assertion_status: str = 'candidate'
    resolution_status: str = 'unresolved'
    ontology: dict = field(default_factory=dict)

    def record(self):
        return asdict(self)
