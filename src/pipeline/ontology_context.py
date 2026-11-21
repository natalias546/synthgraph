"""Bounded, source-grounded ontology deconstruction for algorithmic preflight.

This module suggests vocabulary neighborhoods, not RDF facts or approved OWL classes.
Only the local resolver may later assign class and relation IRIs. No model calls.
"""
from __future__ import annotations

import re
from collections import defaultdict

from ..ontology_resolver.resolver import normalize

VERSION = '1.2'
MAX_SUGGESTED_CLASSES = 3
MAX_RELATED_TERMS = 6
MAX_RELATION_HINTS = 5
# High-specificity scientific noun phrases not always present as exact OWL
# labels (for example a modifier + plural). These remain lexical hypotheses.
_INSTRUMENT_MODEL = re.compile(
    r"\b(?:Zeiss|Rigaku|Shimadzu|Quantum\s+Design)\s+[A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+){0,1}\b", re.I)
_SOURCE_TARGET = re.compile(
    r"\b(?:(?:surface|elemental|chemical|phase|crystal|optical|electrical|magnetic|thermal|"
    r"electronic|lattice|structural|atomic|spin|carrier)\s+){0,2}"
    r"(?:compositions?|morpholog(?:y|ies)|purity|structures?|band\s*gaps?|"
    r"lattice\s+parameters?|magnetic\s+anisotrop(?:y|ies)|conductivit(?:y|ies))\b", re.I)


def _class_name(ontology, iri):
    obj = ontology.classes.get(iri)
    return obj.label if obj and not obj.deprecated else None


def _ancestry(ontology, iri, max_depth=6):
    """Named asserted ancestors; avoid treating OWL as a full reasoner."""
    result = {iri: 0}
    queue = [(iri, 0)]
    for current, depth in queue:
        if depth >= max_depth:
            continue
        cls = ontology.classes.get(current)
        for parent in (cls.parents if cls else []):
            if parent not in result:
                result[parent] = depth + 1
                queue.append((parent, depth + 1))
    return result


def _ontology_neighborhood(ontology, iri):
    cls = ontology.classes.get(iri)
    if not cls or cls.deprecated:
        return {'aliases': [], 'related_terms': [], 'relationship_hints': []}
    related = []
    for parent in cls.parents:
        label = _class_name(ontology, parent)
        if label and label.lower() not in ('entity', 'continuant', 'occurrent', 'thing'):
            related.append({'term': label, 'relation': 'broader_than_source_concept'})
    for child in sorted(ontology.children.get(iri, []), key=lambda x: (_class_name(ontology, x) or '', x)):
        label = _class_name(ontology, child)
        if label:
            related.append({'term': label, 'relation': 'narrower_than_source_concept'})
    seen = set()
    related = [x for x in related if not (normalize(x['term']) in seen or seen.add(normalize(x['term'])))][:MAX_RELATED_TERMS]

    ancestors = _ancestry(ontology, iri)
    hints = []
    for prop in ontology.properties.values():
        if prop.kind != 'object' or prop.deprecated or not prop.domain or not prop.range:
            continue
        # Only named-domain/range schema edges touching the candidate or its
        # ancestors. These are *possible* relationships, never asserted edges.
        outgoing = [(ancestors[domain], target) for domain in prop.domain
                    if domain in ancestors for target in prop.range]
        incoming = [(ancestors[target], domain) for target in prop.range
                    if target in ancestors for domain in prop.domain]
        for direction, matches in (('outgoing', outgoing), ('incoming', incoming)):
            for distance, other in matches:
                target_label = _class_name(ontology, other)
                # Suppress BFO-root boilerplate, which would swamp scientific hints.
                if (not target_label or normalize(target_label) in {
                    'entity', 'continuant', 'occurrent', 'thing', 'information content entity'}):
                    continue
                hints.append((distance, prop.label.casefold(), {
                    'relationship': prop.label, 'direction': direction,
                    'related_type': target_label, 'asserted_in_source': False,
                }))
    hints.sort(key=lambda h: (h[0], h[1], h[2]['related_type']))
    keys = set()
    hints = [h[2] for h in hints if not ((h[2]['relationship'], h[2]['direction'], h[2]['related_type']) in keys
                                        or keys.add((h[2]['relationship'], h[2]['direction'], h[2]['related_type'])))][:MAX_RELATION_HINTS]
    return {'aliases': list(dict.fromkeys(cls.synonyms))[:4],
            'related_terms': related, 'relationship_hints': hints}


def build_ontology_term_inventory(structure: dict, candidate_stage: dict, selection: dict,
                                  resolver=None, pass1=None, pass2=None) -> list[dict]:
    """Deconstruct recognized terms into role, alternative senses and OWL neighbors.

    Not an exhaustive scientific NER system: coverage follows the deterministic
    candidate extractor and the explicit source quantities. Never invent edges.
    """
    extracted = {e['id'] for e in selection.get('extract', [])}
    if selection.get('full_paper'):
        extracted = {e['id'] for e in structure.get('semantic_evidence', [])
                     if e.get('section_role') not in {'references', 'acknowledgements', 'front_matter_meta'}}
    by_evidence = {e['id']: e for e in structure.get('semantic_evidence', []) if e['id'] in extracted}
    rows = {}
    ontology = resolver.profile.ontology if resolver is not None else None
    neighborhood_cache = {}
    def neighborhood(iri):
        if iri not in neighborhood_cache:
            neighborhood_cache[iri] = _ontology_neighborhood(ontology, iri)
        return neighborhood_cache[iri]
    for cand in candidate_stage.get('candidates', []):
        eid = cand.get('evidence_id')
        if eid not in by_evidence:
            continue
        term = (cand.get('term') or '').strip()
        if not term or len(term) > 100 or normalize(term) == normalize(by_evidence[eid].get('sentence', '')):
            continue
        group = cand.get('group') or 'other'
        canonical = cand.get('canonical_term') or term
        expanded_match = None
        # A document-defined abbreviation may have been assigned the wrong
        # group by the earlier matcher (e.g. SEM -> property). Recover the
        # unique *candidate* group from its spelled-out local definition.
        if resolver is not None and normalize(canonical) != normalize(term):
            exact = []
            for possible_group in resolver.entries:
                matches = resolver._hits(possible_group, canonical)
                if len(matches) == 1 and matches[0][1] in ('exact_label', 'approved_alias'):
                    exact.append((possible_group, matches[0][0].iri))
            if len(set(iri for _, iri in exact)) == 1:
                group, iri = exact[0]
                expanded_match = iri
        key = (eid, group, normalize(canonical))
        if key not in rows:
            rows[key] = {'id': cand['id'], 'concept_id': cand.get('concept_id'),
                         'evidence_id': eid, 'paragraph_id': cand.get('paragraph_id'),
                         'surface_terms': [], 'canonical_term': cand.get('canonical_term') or term,
                         'scientific_role': group, 'source_spans': [],
                         'match_status': ('document_expansion_candidate' if expanded_match else cand.get('match_status', 'unmatched')),
                         'possible_meanings': [], 'candidate_status': 'provisional_not_verified'}
        item = rows[key]
        if term not in item['surface_terms']:
            item['surface_terms'].append(term)
        span = [cand.get('sentence_span_start'), cand.get('sentence_span_end')]
        if all(isinstance(x, int) for x in span) and span not in item['source_spans']:
            item['source_spans'].append(span)
        entries = []
        if expanded_match:
            entries.append((expanded_match, 'document_expansion_candidate'))
        else:
            iri = cand.get('matched_iri')
            if iri:
                entries.append((iri, 'exact_source_match'))
            for opt in cand.get('suggestions', []):
                if opt.get('iri'):
                    entries.append((opt['iri'], 'unverified_ontology_suggestion'))
        for possible_iri, candidate_kind in entries:
            if any(m['iri'] == possible_iri for m in item['possible_meanings']):
                continue
            e = ontology.classes.get(possible_iri) if ontology else None
            if not e or e.deprecated:
                continue
            related = neighborhood(possible_iri)
            item['possible_meanings'].append({
                'iri': possible_iri, 'label': e.label, 'candidate_kind': candidate_kind,
                'definition': (e.definition or '')[:180], **related,
            })
            if len(item['possible_meanings']) >= MAX_SUGGESTED_CLASSES:
                break
    # Discover specific material-science noun phrases that were absent from
    # exact ontology matching. A near label is not a class assertion.
    for eid, ev in by_evidence.items():
        sentence = ev.get('sentence', '')
        existing = {(r['scientific_role'], normalize(f))
                    for r in rows.values() if r['evidence_id'] == eid
                    for f in r['surface_terms']}
        for match in _SOURCE_TARGET.finditer(sentence):
            raw = match.group().strip()
            group = 'property'
            if (group, normalize(raw)) in existing:
                continue
            key = (eid, 'source_phrase', normalize(raw))
            item = {'id': 'PH_' + eid + '_' + str(match.start()),
                    'evidence_id': eid, 'paragraph_id': ev['paragraph_id'],
                    'surface_terms': [raw], 'canonical_term': raw,
                    'scientific_role': group, 'source_spans': [[match.start(), match.end()]],
                    'match_status': 'source_phrase_unmatched',
                    'possible_meanings': [], 'candidate_status': 'provisional_not_verified'}
            if resolver is not None:
                singular = re.sub(r'(?i)(compositions|parameters|structures|gaps)$',
                                  lambda m: m.group().lower()[:-1], raw)
                singular = re.sub(r'(?i)anisotropies$', 'anisotropy', singular)
                # Keep the scientific head noun: superficial adjective overlap
                # must not suggest 'surface energy' for 'surface morphology'.
                head = normalize(singular).split()[-1]
                hints = [h for h in resolver._suggestions(group, singular, limit=20)
                         if head in normalize(h['label']).split()]
                hints = hints[:MAX_SUGGESTED_CLASSES]
                for hint in hints:
                    iri = hint.get('iri')
                    obj = ontology.classes.get(iri) if ontology else None
                    if obj and not obj.deprecated:
                        item['possible_meanings'].append({
                            'iri': iri, 'label': obj.label,
                            'candidate_kind': 'lexical_related_suggestion',
                            'definition': (obj.definition or '')[:180],
                            **neighborhood(iri)})
            rows[key] = item

    # Explicit entities recovered in algorithmic Pass 1/2 can be missing from
    # the active OWL profile. Preserve their surface spans as *untyped* terms.
    explicit_items = []
    for m in (pass1 or {}).get('materials', []):
        explicit_items.append((m.get('name') or m.get('formula'), 'material'))
    for m in (pass1 or {}).get('samples', []):
        explicit_items.append((m.get('name_in_paper'), 'sample'))
    for m in (pass1 or {}).get('process_steps', []):
        explicit_items.append((m.get('name_in_text'), 'process'))
    for m in (pass2 or {}).get('measurements', []):
        explicit_items.extend([(m.get('property_name_in_text'), 'property'),
                               (m.get('technique_name_in_text'), 'technique')])
    for eid, ev in by_evidence.items():
        sentence = ev.get('sentence', '')
        local_items = explicit_items + [(match.group(), 'instrument')
                                        for match in _INSTRUMENT_MODEL.finditer(sentence)]
        for raw, group in local_items:
            if not raw or len(raw) > 100:
                continue
            for hit in re.finditer(re.escape(raw), sentence, re.I):
                if any(r['evidence_id']==eid and r['scientific_role']==group
                       and normalize(raw) in [normalize(x) for x in r['surface_terms']]
                       for r in rows.values()):
                    continue
                key = (eid, 'explicit', group, normalize(raw))
                rows.setdefault(key, {'id': 'EX_' + eid + '_' + str(hit.start()),
                    'evidence_id': eid, 'paragraph_id': ev['paragraph_id'],
                    'surface_terms': [hit.group()], 'canonical_term': raw,
                    'scientific_role': group, 'source_spans': [[hit.start(), hit.end()]],
                    'match_status': 'locally_detected_source_term',
                    'possible_meanings': [], 'candidate_status': 'provisional_not_verified'})

    # Include source quantities even if they are not ontology-label candidates.
    # The local quantity filter protects chemical formulas such as Ni 3 In 2 S 2.
    from .algorithmic_extraction import _source_quantities
    for eid, ev in by_evidence.items():
        for q in _source_quantities(ev):
            raw = (q.get('text') or '').strip()
            if not raw or len(raw) > 80:
                continue
            key = (eid, 'quantity_mention', raw)
            rows.setdefault(key, {'id': 'Q_' + eid + '_' + str(q.get('span_start', 0)),
                'evidence_id': eid, 'paragraph_id': ev['paragraph_id'],
                'surface_terms': [raw], 'canonical_term': raw,
                'scientific_role': 'quantity_mention',
                'source_spans': [[q.get('span_start'), q.get('span_end')]],
                'match_status': 'unresolved_quantity_role',
                'quantity_kind': q.get('quantity_kind'),
                'possible_meanings': [], 'candidate_status': 'provisional_not_verified'})
    return sorted(rows.values(), key=lambda r: (r['paragraph_id'], r['evidence_id'],
                                                r['source_spans'][0][0] if r['source_spans'] else 0,
                                                r['scientific_role'], r['canonical_term']))


def llm_terms_for_packet(registry: dict, paragraph_ids) -> list[dict]:
    """Compact surface/ontology context: no sentence, no class/IRI choice for LLM."""
    allowed = set(paragraph_ids)
    items = []
    for c in registry.get('ontology_term_candidates', []):
        if c.get('paragraph_id') not in allowed:
            continue
        alternatives = []
        for sense in c.get('possible_meanings', [])[:MAX_SUGGESTED_CLASSES]:
            alternatives.append({
                'possible_meaning': sense['label'],
                'similar_terms': sense.get('aliases', [])[:3],
                'related_terms': sense.get('related_terms', [])[:MAX_RELATED_TERMS],
                'possible_relationships': sense.get('relationship_hints', [])[:MAX_RELATION_HINTS],
                'candidate_kind': sense.get('candidate_kind'),
            })
        items.append({'evidence_id': c['evidence_id'], 'term_id': c['id'],
                      'text': c['canonical_term'], 'source_forms': c['surface_terms'],
                      'role_hint': c['scientific_role'], 'match_status': c['match_status'],
                      'quantity_kind': c.get('quantity_kind'),
                      'possible_meanings': alternatives})
    return items

# v0.9.2: A prompt-local concept dictionary, rather than a repeated OWL
# neighborhood for every occurrence. The complete inventory above is kept for
# offline resolution, audit tables, and backward compatibility.
def compact_terms_for_packet(registry: dict, paragraph_ids) -> dict:
    """Return shared candidate concepts + source-mention IDs, without OWL IRIs.

    Neighbor lists are included only where the local mapping is ambiguous.
    This output is context for a model, never a class assertion or OWL schema.
    """
    import hashlib
    allowed = set(paragraph_ids)
    concepts: dict[str, dict] = {}
    mentions = []
    for entry in registry.get('ontology_term_candidates', []):
        if entry.get('paragraph_id') not in allowed:
            continue
        label = (entry.get('canonical_term') or '').strip()
        role = entry.get('scientific_role') or 'other'
        if not label:
            continue
        key = role + '|' + normalize(label)
        cid = 'C_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]
        senses = entry.get('possible_meanings') or []
        matched = entry.get('match_status') in ('exact_match', 'document_expansion_candidate')
        ambiguous = not matched or len(senses) > 1
        if cid not in concepts:
            c = {'label': label, 'role': role}
            if entry.get('quantity_kind'):
                c['quantity_kind'] = entry['quantity_kind']
            if senses:
                c['possible_meanings'] = [
                    {'label': s['label'], 'candidate_kind': s.get('candidate_kind')}
                    for s in senses[:MAX_SUGGESTED_CLASSES]]
            if ambiguous and senses:
                # Only ambiguity needs one-hop alternatives. Preserve the
                # scientific context without retransmitting a glossary per
                # occurrence or requiring the LLM to select a class IRI.
                c['related_terms'] = list(dict.fromkeys(
                    r.get('term') for s in senses[:MAX_SUGGESTED_CLASSES]
                    for r in s.get('related_terms', []) if r.get('term')))[:3]
                c['possible_relationships'] = list(dict.fromkeys(
                    h.get('relationship') for s in senses[:MAX_SUGGESTED_CLASSES]
                    for h in s.get('relationship_hints', []) if h.get('relationship')))[:3]
            concepts[cid] = c
        else:
            # Repeated mentions can expose *additional* plausible meanings.
            # Merge, rather than allowing the first (possibly exact) mention
            # to erase ambiguity found later in the same paper.
            c = concepts[cid]
            if senses:
                choices = c.setdefault('possible_meanings', [])
                for sense in senses[:MAX_SUGGESTED_CLASSES]:
                    if sense['label'] not in {x['label'] for x in choices}:
                        choices.append({'label': sense['label'],
                                        'candidate_kind': sense.get('candidate_kind')})
                del choices[MAX_SUGGESTED_CLASSES:]
            if ambiguous and senses:
                c['related_terms'] = list(dict.fromkeys(
                    c.get('related_terms', []) + [r['term'] for sense in senses
                    for r in sense.get('related_terms', []) if r.get('term')]))[:3]
                c['possible_relationships'] = list(dict.fromkeys(
                    c.get('possible_relationships', []) + [h['relationship'] for sense in senses
                    for h in sense.get('relationship_hints', []) if h.get('relationship')]))[:3]
        mentions.append([entry['id'], entry['evidence_id'], cid])
    # Column names occur once instead of once per source mention.
    return {'concepts': concepts,
            'mention_fields': ['term_id', 'evidence_id', 'concept_id'],
            'mentions': mentions}
