"""Read-only ontology lookups for checking roles and mappings.

Sharing a parent, a similar label or a domain/range never makes two classes the same.
"""
from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
from ..ontology_resolver.resolver import normalize

ROLE_GROUPS = {
    'material': 'material', 'product': 'material', 'sample': 'sample', 'process_step': 'process',
    'measurement': 'property', 'measured_property': 'property',
    'measurement_technique': 'technique', 'measurement_event': 'measurement', 'material_mention': 'material',
    'process_description': 'process', 'measurement_record': 'measurement',
    'fitting_parameter': 'property', 'fit_result': 'property',
}


class OntologySemanticIndex:
    def __init__(self, resolver):
        self.resolver = resolver
        self.ontology = getattr(resolver.profile, "ontology", None)
        self.relations = resolver.profile.relations
        self.record_relations = getattr(resolver.profile, 'raw', {}).get('record_relations', {})
        self.record_datatypes = getattr(resolver.profile, 'raw', {}).get('record_datatypes', {})
        self._property_labels = defaultdict(list)
        if self.ontology:
            for prop in getattr(self.ontology, "properties", {}).values():
                if prop.deprecated: continue
                for term in (prop.label, prop.iri.rsplit('/',1)[-1].rsplit('#',1)[-1]):
                    key = normalize(term)
                    if prop.iri not in self._property_labels[key]:
                        self._property_labels[key].append(prop.iri)

    @staticmethod
    def group_for(kind: str) -> str:
        return ROLE_GROUPS.get(kind, kind)

    @lru_cache(maxsize=32768)
    def ancestors(self, iri: str) -> tuple[str, ...]:
        seen, pending = set(), [iri]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            record = self.ontology.classes.get(node) if self.ontology else None
            pending.extend(p for p in record.parents if p not in seen) if record else None
        return tuple(sorted(seen))

    def exact_class(self, term: str, group: str):
        """Only unique exact matches; synonyms aren't auto-accepted."""
        group = self.group_for(group)
        if group not in self.resolver.entries:
            return None
        result = self.resolver.resolve(term, group)
        if result.get('status') != 'exact_match' or not result.get('matched_iri'):
            return None
        return {'iri': result['matched_iri'], 'label': result.get('matched_label'),
                'status': 'exact_match', 'method': result.get('method', 'exact')}

    def broad_class(self, group: str):
        """Return a profile class only if its exact label is unique."""
        group = self.group_for(group)
        generic = {
            'material': ('Material', 'Chemical Material'),
            'sample': ('Sample', 'Specimen'),
            'process': ('Process',),
            'technique': ('Measurement Technique', 'Technique'),
            'measurement': ('Measurement', 'Measurement Run'),
        }.get(group, ())
        for term in generic:
            matches = {e.iri: e for e in self.resolver.entries.get(group, [])
                       if normalize(e.label) == normalize(term)}
            if len(matches) > 1:
                specified = set(self.resolver.profile.raw.get('entity_groups', {})
                                .get(group, {}).get('roots', []))
                roots = {iri: entry for iri, entry in matches.items() if iri in specified}
                if len(roots) == 1:
                    matches = roots
            if len(matches) == 1:
                entry = next(iter(matches.values()))
                return {'iri': entry.iri, 'label': entry.label,
                        'status': 'broad_type', 'method': 'existing_profile_root_or_unique_superclass'}
        return None

    def registered_relation(self, relation: str, subject_group: str, object_group: str):
        """Use registered relations only, with both ends typed."""
        spec = self.relations.get(relation)
        if not spec or not spec.ontology_iri:
            return None
        subj = 'process' if subject_group == 'process_step' else subject_group
        obj = 'process' if object_group == 'process_step' else object_group
        if subj not in spec.subject_groups or obj not in spec.object_groups:
            return None
        return spec.ontology_iri

    def is_subclass_of(self, descendant: str | None, parent: str | None) -> bool:
        """Simple parent check, not equality by shared ancestor."""
        if not descendant or not parent: return False
        if descendant == parent: return True
        return parent in self.ancestors(descendant)

    def exact_existing_property(self, term: str, *, kind: str | None = None) -> dict | None:
        """Only a unique exact property; related synonyms don't count."""
        matches = [self.ontology.properties[iri] for iri in self._property_labels.get(normalize(term), ())
                   if iri in self.ontology.properties and
                   (kind is None or self.ontology.properties[iri].kind == kind)] if self.ontology else []
        if len(matches) != 1: return None
        p=matches[0]
        return {'property_iri':p.iri, 'label':p.label, 'kind':p.kind,
                'domain':p.domain,'range':p.range,
                'verification':'unique_exact_active_owl_property_label'}

    def record_relation(self, name: str) -> dict | None:
        """An existing OWL property that's outside the model's 12-relation list."""
        spec = self.record_relations.get(name)
        if not spec or not self.ontology: return None
        prop = self.ontology.properties.get(spec.get('ontology_property'))
        if not prop or prop.deprecated or prop.kind != spec.get('kind','object'):
            return None
        if (spec.get('subject_class') and spec['subject_class'] not in self.ontology.classes or
            spec.get('object_class') and spec['object_class'] not in self.ontology.classes):
            return None
        if any(not self.is_subclass_of(spec.get('subject_class'), d) for d in prop.domain):
            return None
        if spec.get('object_class') and any(not self.is_subclass_of(spec['object_class'],r)
                                        for r in prop.range if r in self.ontology.classes):
            return None
        return spec

    def verify_record_relation(self, name: str, subject_class: str | None,
                               object_class: str | None) -> dict | None:
        spec = self.record_relation(name)
        if not spec: return None
        prop = self.ontology.properties[spec['ontology_property']]
        if not (self.is_subclass_of(subject_class, spec.get('subject_class')) and
                (not spec.get('object_class') or self.is_subclass_of(object_class,spec['object_class']))):
            return None
        if any(not self.is_subclass_of(subject_class,d) for d in prop.domain):
            return None
        if any(not self.is_subclass_of(object_class,r) for r in prop.range
               if r in self.ontology.classes):
            return None
        return {'property_iri':prop.iri,'property_label':prop.label,
                'domain':list(prop.domain),'range':list(prop.range),
                'verification':'active_owl_property_domain_range_and_subclass_proof'}

    def alternatives(self, term: str, group: str, n: int = 3) -> list[dict]:
        g = self.group_for(group)
        return self.resolver._suggestions(g, term, limit=n) if g in self.resolver.entries else []

    def proposed_parent(self, kind: str) -> dict:
        """A suggestion, never a new axiom or confirmed match."""
        g = self.group_for(kind)
        node = self.broad_class(g)
        return {'category': g or 'unclassified',
                'parent_label': (node or {}).get('label'),
                'parent_iri': (node or {}).get('iri')}


def exact_semantic_graph_relation(index: OntologySemanticIndex, role: str,
                                  subject: dict, obj: dict) -> dict | None:
    """Map graph roles to existing OWL relations. Never makes a new IRI.

    Domain and range only show the edge fits; it stays tentative until the validator accepts it.
    """
    subcls = subject.get('ontology_class_iri')
    objcls = obj.get('ontology_class_iri')
    if not subcls or not objcls or not index.ontology:
        return None
    existing_record_roles={
        'has_process':'has_process_description',
        'has_measurement':'has_measurement_record',
        'has_result':'has_reported_value',
        'has_condition':'has_experimental_condition',
        'uses_method':'specified_by_method',
    }
    rel = index.verify_record_relation(existing_record_roles.get(role,role),subcls,objcls)
    if rel:
        return rel
    lookup_terms=(role,role.replace('_',' '))
    matches={}
    for term in lookup_terms:
        choice=index.exact_existing_property(term,kind='object')
        if choice:matches[choice['property_iri']]=choice
    if len(matches)!=1:return None
    candidate=next(iter(matches.values()))
    if any(not index.is_subclass_of(subcls,d) for d in candidate.get('domain',())
           if d in index.ontology.classes):
        return None
    if any(not index.is_subclass_of(objcls,r) for r in candidate.get('range',())
           if r in index.ontology.classes):
        return None
    return {**candidate,'verification':'unique_exact_existing_owl_property_and_typed_endpoints'}
