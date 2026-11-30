"""Bounded, section-scoped discourse. No future mention is an antecedent."""
from dataclasses import dataclass, field
from copy import deepcopy

@dataclass
class DiscourseContext:
    window: int = 3
    section: tuple | None = None
    paragraph: str | None = None
    ordinal: int = 0
    recent: list = field(default_factory=list)
    events: list = field(default_factory=list)
    paragraphs: list = field(default_factory=list)
    focus_id: str | None = None

    def enter(self, e):
        scope=(e.get('section_id'), e.get('section_role'))
        if self.section != scope:
            self.recent.clear(); self.events.clear(); self.paragraphs.clear()
            self.section=scope; self.paragraph=None; self.focus_id=None
        if self.paragraph != e.get('paragraph_id'):
            self.ordinal+=1; self.paragraph=e.get('paragraph_id')
        self.recent=[r for r in self.recent if self.ordinal-r['ordinal']<=self.window]
        self.paragraphs=[r for r in self.paragraphs if self.ordinal-r.get('ordinal',self.ordinal)<=self.window]
        self.events=[r for r in self.events if self.ordinal-r.get('context_ordinal',self.ordinal)<=self.window]
        if self.focus_id not in {r['id'] for r in self.recent}:self.focus_id=None

    def remember(self, entity):
        self.recent=[r for r in self.recent if r['id']!=entity['id']]
        self.recent.append(dict(entity,ordinal=self.ordinal))

    def snapshot(self):
        return deepcopy({'section':self.section,'paragraph_id':self.paragraph,
                'active_entities':[dict(r) for r in self.recent], 'focus_id':self.focus_id,
                'recent_events':self.events[-12:], 'preceding_evidence':self.paragraphs[-24:]})
