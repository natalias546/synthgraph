"""Conservative, paper-independent scientific entity identity and role clues.

Chemical formulas are verified against the periodic table; a string with digits
is not necessarily a formula. Product/instrument references remain document-local
source entities, never implicitly chemical compositions or measurement samples.
No ontology mutation or external network access.
"""
from __future__ import annotations

import re

from .scientific_entity_identity_elements import ELEMENTS

FORMULA_TOKEN = re.compile(r'(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,12}$')
FORMULA_PART = re.compile(r'([A-Z][a-z]?)(\d*(?:\.\d+)?)')
# Surface cues describe semantic roles, not a paper, sample, or supplier.
PRODUCT_CONTEXT = re.compile(r'\b(?:epox(?:y|ies)|adhesive|resin|paste|glue|cement|'
                             r'contact\s+material|silver\s+paste|conductive\s+ink)\b', re.I)
INSTRUMENT_CONTEXT = re.compile(r'\b(?:spectrometer|instrument|analy[sz]er|microscope|'
                                r'cryostat|magnetometer|diffractometer|probe\s+station)\b', re.I)
PRODUCT_MENTION = re.compile(
    r'\b([A-Z][A-Za-z][\w-]*\s+(?:[A-Za-z]*\d+[A-Za-z\d-]*|\d+[A-Za-z\d-]*))\s+'
    r'((?:silver\s+|conductive\s+)?(?:epoxy|adhesive|resin|paste|cement|glue))\b', re.I)
CITATION_CONTEXT = re.compile(r'\b(?:previously\s+reported|prior\s+(?:study|work)|'
                              r'reported\s+by|literature|reference\s+material)\b', re.I)


def chemical_formula(token: str) -> bool:
    """Recognize fixed and symbolic multielement chemical formulas.

    This is syntax validation only, not chemical plausibility or identity.
    """
    from .scientific_formula import parse_formula
    return parse_formula(token) is not None


def mention_role(token: str, sentence: str) -> dict:
    text = str(sentence or '')
    token = str(token or '')
    if chemical_formula(token):
        return {'kind': 'chemical_formula', 'confidence': 'syntax_validated',
                'scientific_role': 'cited_material_mention' if CITATION_CONTEXT.search(text)
                 else 'source_material_mention'}
    if PRODUCT_CONTEXT.search(text) and re.search(r'\b(?:commercial|brand|supplied|'
           r'contact|adhesive|epoxy|resin|paste|glue|cement)\b', text, re.I):
        return {'kind': 'commercial_product', 'confidence': 'contextual_candidate',
                'scientific_role': 'laboratory_consumable'}
    if INSTRUMENT_CONTEXT.search(text):
        return {'kind': 'instrument_or_model', 'confidence': 'contextual_candidate',
                'scientific_role': 'instrument_designation'}
    return {'kind': 'unresolved_designation', 'confidence': 'abstain',
            'scientific_role': 'unknown'}


def extract_product_mentions(sentence: str) -> list[dict]:
    """Products are reportable entities but cannot become chemical samples."""
    result = []
    for hit in PRODUCT_MENTION.finditer(str(sentence or '')):
        label = hit.group(0)
        result.append({'label': label, 'model_designation': hit.group(1).split()[-1],
                       'role': 'laboratory_consumable', 'entity_kind': 'commercial_product',
                       'span': [hit.start(), hit.end()]})
    return result


def source_context(sentence: str) -> str:
    return 'cited_or_prior_work' if CITATION_CONTEXT.search(str(sentence)) else 'not_explicitly_cited'
