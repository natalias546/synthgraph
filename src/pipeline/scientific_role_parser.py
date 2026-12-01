"""Local, general-purpose scientific quantity and relation role interpretation.

First interpret grammatical operators, then check scientific property/unit roles.
No material names, paper IDs, fitted constants, or specific numerical values
are hard-coded. Optional spaCy dependencies may aid segmentation; model files
are never downloaded and a conservative rule fallback is always available.
No result is promoted to truth by this module.
"""
from __future__ import annotations
import re
from functools import lru_cache

# These cue families are scientific discourse functions, NOT material-specific
# detection rules. Apply them locally around individual quantity spans.
_RESULT = re.compile(r'\b(?:measured|found|obtained|yielded|determined|estimated|reported|calculated|'
                     r'evaluated|extracted|gave|gives|is|was|equals?|reached|show(?:s|ed)?)\b', re.I)
_CONDITION = re.compile(r'\b(?:at|under|with|in|during|using|applied|held|fixed|set|'
                        r'maintained|subjected|range(?:d)?|varied)\b', re.I)
_MATH = re.compile(r'\b(?:plot(?:ting|ted)?|extrapolat(?:e|ed|ing|ion)|intercept|'
                   r'axis|zero(?:-?crossing)?|limiting|constraint|boundary|equation|'
                   r'when|where|defined|definition|versus|vs\.?|fit(?:ting)?\s+function)\b', re.I)
_FIT = re.compile(r'\b(?:fit(?:ting|ted)?|regression|model|parameter|prefactor|coefficien\w*)\b', re.I)
_PROCESS = re.compile(r'\b(?:anneal\w*|heat\w*|cool\w*|grow\w*|synthesi\w*|'
                      r'deposit\w*|react\w*|press\w*|dry\w*|stir\w*|sinter\w*)\b', re.I)
_CONDITION_NOUN = re.compile(r'\b(?:temperature|pressure|field|duration|time|rate|'
                             r'wavelength|voltage|frequency|atmosphere|flow)\b', re.I)
# Grammar operates on close pre/post text; no paper-specific numerical patterns.
_PREP_CONDITION = re.compile(r'\b(?:at|under|in|during|with|using|applied|held|fixed|set)\s+'
                             r'(?:(?:an?|the|constant|external|applied|magnetic|electrical|'
                             r'transverse|measurement|field|temperature|pressure|of|strength|'
                             r'about|approximately|up\s+to)\s+){0,7}$', re.I)
_EQUALITY = re.compile(r'[α-ωA-Za-z_φϕ][\wφϕ]*\s*=\s*$', re.I)


@lru_cache(maxsize=1)
def _spacy_parser():
    try:
        import spacy
        for model in ('en_core_web_sm', 'en_core_web_md', 'en_core_web_trf'):
            try:
                return spacy.load(model, disable=['ner'])
            except (OSError, ImportError):
                continue
    except ImportError:
        pass
    return None


def _quantity_span(sentence: str, q: dict) -> tuple[int, int]:
    a, b = q.get('span_start'), q.get('span_end')
    if isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= len(sentence):
        return a, b
    literal = str(q.get('text') or '')
    a = sentence.find(literal)
    return (a, a + len(literal)) if a >= 0 else (-1, -1)


def classify_quantity(sentence: str, quantity: dict, *, property_name: str = '',
                      ontology_index=None) -> dict:
    """Return role and reasons; abstain on competing interpretations.

    In particular a unit denotes a *dimension*, not whether a number is an
    experimental condition or a measured output. A result association requires
    grammatical support, not mere proximity to a property label.
    """
    a, b = _quantity_span(sentence, quantity)
    if a < 0:
        return {'role': 'unresolved', 'basis': ['quantity_span_unavailable'], 'confidence': 'abstain'}
    before = sentence[max(0, a-115):a]
    after = sentence[b:b+85]
    local = before[-80:] + sentence[a:b] + after[:40]
    segment = sentence[max(0, a-85):min(len(sentence), b+75)]
    qkind = str(quantity.get('quantity_kind') or '')
    # A clause-specific extrapolation/axis condition is not a physical result.
    is_equality = bool(_EQUALITY.search(before[-28:]))
    math_context = bool(_MATH.search(segment))
    if is_equality and math_context and re.search(r'\b(?:extrapolat\w*|intercept|axis|'
                                                 r'zero|plot\w*|when|where)\b', segment, re.I):
        return {'role': 'mathematical_condition', 'basis': ['equation_assignment', 'extrapolation_or_axis_context'],
                'confidence': 'high'}
    prep = _PREP_CONDITION.search(before[-90:])
    nearby_condition = bool(_CONDITION_NOUN.search(before[-65:]))
    # Magnetization 'measured at field 250 Oe' and other applied inputs are
    # conditions; a measured coercive field remains a possible result below.
    if prep and (qkind in {'temperature', 'magnetic_field', 'pressure', 'time_or_rate',
                           'temperature_ramp_rate'} or nearby_condition):
        return {'role': ('process_parameter' if _PROCESS.search(before[-90:]) and not property_name else 'experimental_condition'),
                'basis': ['prepositional_experimental_setting'], 'confidence': 'high'}
    if re.search(r'\b(?:applied|fixed|set\s+to|held\s+at|maintained\s+at|'
                 r'measured\s+(?:at|under)|carried\s+out\s+(?:at|under))\b', before[-85:], re.I) and \
            (nearby_condition or qkind in {'temperature', 'magnetic_field', 'pressure'}):
        return {'role': 'experimental_condition', 'basis': ['experimental_control_cue'], 'confidence': 'high'}
    if is_equality and _FIT.search(segment):
        # A fitted parameter may be a result, but still needs the fitting event
        # represented rather than an arbitrary measured material property.
        return {'role': 'fitted_parameter', 'basis': ['explicit_parameter_assignment', 'fitting_context'],
                'confidence': 'medium'}
    # If a physical-property term is *not* in the same clause as the quantity,
    # never claim a result based on one nearby noun.
    stem = str(property_name or '').strip()
    property_near = bool(stem and re.search(re.escape(stem), segment, re.I))
    # In tables, a column/row association is a separate deterministic pathway.
    if property_near and _RESULT.search(before[-95:]) and not math_context:
        return {'role': 'measured_result', 'basis': ['local_property_reference', 'result_verb'],
                'confidence': 'medium'}
    if qkind == 'scientific_quantity' and property_near and \
            re.search(r'\b(?:value|magnitude|gap|ratio|coefficient|length|resistivity|'
                      r'conductivity|moment|field|temperature)\s+(?:of|is|was|=)\b', segment, re.I) and \
            not math_context:
        return {'role': 'measured_result', 'basis': ['property_value_syntax'], 'confidence': 'medium'}
    if qkind in {'temperature','magnetic_field','pressure','time_or_rate','temperature_ramp_rate'}:
        return {'role': 'unresolved', 'basis': ['physical_quantity_role_ambiguous'], 'confidence': 'abstain'}
    if is_equality and math_context:
        return {'role': 'mathematical_condition', 'basis': ['equation_context'], 'confidence': 'medium'}
    return {'role': 'unresolved', 'basis': ['insufficient_grammatical_association'], 'confidence': 'abstain'}


def parse_measurement_sentence(sentence: str, quantities: list[dict], *, property_name: str,
                               ontology_index=None) -> dict:
    records = [{**q, 'scientific_role': classify_quantity(
        sentence, q, property_name=property_name, ontology_index=ontology_index)}
        for q in quantities]
    results = [q for q in records if q['scientific_role']['role'] == 'measured_result']
    settings = [q for q in records if q['scientific_role']['role'] in
                ('experimental_condition','process_parameter','mathematical_condition')]
    fitted = [q for q in records if q['scientific_role']['role'] == 'fitted_parameter']
    unresolved = [q for q in records if q['scientific_role']['role'] == 'unresolved']
    mapped_property = (ontology_index.exact_class(property_name, 'property')
                       if ontology_index is not None else None)
    return {'quantities': records, 'results': results, 'settings': settings,
            'fitted_parameters': fitted, 'unresolved': unresolved,
            'property_ontology_mapping': mapped_property,
            'parser': 'local_scientific_role_rules',
            'dependency_parser_available': _spacy_parser() is not None}


def relation_analysis(sentence: str, relation_rules: list[tuple[str, object]]) -> dict:
    """Preserve multiple candidates instead of pretending a single predicate.

    The optional local dependency parser supplies token head/dependency metadata;
    absence of a model leaves the record provisional, not an invented edge.
    """
    matches = []
    for name, pattern in relation_rules:
        for m in re.finditer(pattern, sentence, re.I):
            matches.append({'relation': name, 'start': m.start(), 'end': m.end(),
                            'phrase': m.group(0)})
    parser = _spacy_parser()
    dep = []
    if parser is not None:
        try:
            doc = parser(sentence)
            dep = [{'text': t.text, 'dep': t.dep_, 'head': t.head.text}
                   for t in doc if t.dep_ in ('ROOT','nsubj','nsubjpass','dobj','pobj','agent')][:16]
        except Exception:
            pass
    statuses = 'no_relation_cue' if not matches else ('ambiguous_relation_cue' if len(matches)>1 else 'single_relation_cue')
    return {'candidate_relations': matches, 'parsing_status': statuses,
            'dependency_roles': dep, 'parser': 'spacy_dependency' if dep else 'lexical_fallback'}

# Conventional scientific observable notation is used only in the presence of
# measurement/curve/sweep syntax. This table is domain-wide rather than a
# material-, source-, or number-specific exception list.
_OBSERVABLE_NOTATION = (
    (re.compile(r'(?<!\w)M\s*\(\s*[TH]\s*\)', re.I), 'magnetization'),
    (re.compile(r'(?<!\w)(?:Δ\s*σ|delta\s+sigma|magneto[ -]?conductivity)', re.I), 'magnetoconductivity'),
    (re.compile(r'(?<!\w)ρ\s*\(\s*[TH]\s*\)', re.I), 'resistivity'),
)
_EVENT_CUE = re.compile(r'\b(?:plot|curve|sweep|measurement|measured|obtained|recorded|'
                        r'magnetization|magneto[ -]?conductivity)\b', re.I)
_PROTOCOL = re.compile(r'\b(?:zero[- ]field\s+cool(?:ed|ing)?|field\s+cool(?:ed|ing)?|'
                       r'ZFC|FC|four[- ]probe|two[- ]probe)\b', re.I)


def infer_measurement_property(sentence: str, recognized_properties=()) -> dict:
    """Distinguish the observable from its applied control variables.

    Report an unsupported/ambiguous event as unresolved rather than assigning
    a nearby condition property. A conventional observable notation must be
    accompanied by a measurement or curve cue to be decisive.
    """
    text = str(sentence or '')
    props = list(dict.fromkeys(str(p).strip() for p in recognized_properties if p))
    candidates = []
    for rx, label in _OBSERVABLE_NOTATION:
        if rx.search(text) and (_EVENT_CUE.search(text) or 'plot' in text.casefold()):
            candidates.append((label, 'observable_notation'))
    # Natural-language observable verbs take precedence over a field/temperature
    # mentioned only as an experimental control.
    for label in ('magnetization', 'magnetoresistance', 'resistivity',
                  'magnetoconductivity', 'conductivity', 'susceptibility'):
        if re.search(r'\b' + re.escape(label) + r'\b', text, re.I) and \
           _EVENT_CUE.search(text) and label not in {x[0] for x in candidates}:
            candidates.append((label, 'scientific_observable_noun'))
    # A source can genuinely discuss several observables; do not force one.
    distinct = list(dict.fromkeys(x[0] for x in candidates))
    if len(distinct) == 1:
        return {'property': distinct[0], 'confidence': 'supported',
                'basis': list(dict.fromkeys(x[1] for x in candidates)),
                'candidate_properties': props, 'abstained': False}
    if len(distinct) > 1:
        return {'property': None, 'confidence': 'abstain',
                'basis': ['multiple_measured_observables'],
                'candidate_properties': distinct, 'abstained': True}
    return {'property': None, 'confidence': 'abstain',
            'basis': ['no_independent_observable_identified'],
            'candidate_properties': props, 'abstained': True}


def interpret_measurement_event(sentence: str, quantities: list[dict], *,
                                candidate_properties=(), ontology_index=None) -> dict:
    """Build a local, qualified event, never a standalone numerical result."""
    detected = infer_measurement_property(sentence, candidate_properties)
    prop = detected['property'] or (list(candidate_properties)[0]
             if len(set(candidate_properties)) == 1 else '')
    parsed = parse_measurement_sentence(sentence, quantities, property_name=prop,
                                        ontology_index=ontology_index)
    return {'measured_property': detected['property'] or (prop if len(set(candidate_properties)) == 1 else None),
            'observable_detection': detected,
            'measured_result': parsed['results'],
            'experimental_conditions': [q for q in parsed['settings'] if
                q['scientific_role']['role'] == 'experimental_condition'],
            'mathematical_conditions': [q for q in parsed['settings'] if
                q['scientific_role']['role'] == 'mathematical_condition'],
            'process_parameters': [q for q in parsed['settings'] if
                q['scientific_role']['role'] == 'process_parameter'],
            'fitted_parameters': parsed['fitted_parameters'],
            'unresolved_quantities': parsed['unresolved'],
            'quantity_roles': parsed['quantities'],
            'protocols': list(dict.fromkeys(m.group(0) for m in _PROTOCOL.finditer(sentence))),
            'parser': parsed['parser']}
