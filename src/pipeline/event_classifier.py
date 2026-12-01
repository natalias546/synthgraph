"""Conservative morphology and clause patterns; abstain on unseen constructions."""
import re
from .scientific_formula import find_formula_mentions

# Lexicon is scientific vocabulary, not document-specific rules.
_PATTERNS = {
 'Crystal growth': r'grown|grew|grow(?:ing|s)?|growth',
 'Synthesis': r'synthesi[sz](?:ed|ing|e|es)|synthesis|prepared|fabricated',
 'Mixing': r'mix(?:ed|ing|es)?', 'Grinding': r'ground|grind(?:ing|s)?',
 'Weighing': r'weigh(?:ed|ing|s)?', 'Pressing': r'press(?:ed|ing|es)?',
 'Encapsulation': r'seal(?:ed|ing|s)?', 'Heat treatment': r'heat treatment', 'Heating': r'heat(?:ed|ing|s)?',
 'Cooling': r'cool(?:ed|ing|s)?', 'Quenching': r'quench(?:ed|ing|es)?',
 'Annealing': r'anneal(?:ed|ing|s)?', 'Cleaving': r'cleav(?:ed|ing|es)?',
 'Crushing': r'crush(?:ed|ing|es)?', 'Mounting': r'mount(?:ed|ing|s)?',
 'Deposition': r'deposit(?:ed|ing|s)?', 'Sintering': r'sinter(?:ed|ing|s)?',
 'Measurement': r'measured|measurement|characterized|investigated|XRD',
 'Analysis': r'fitted|refinement|calculated|analysis',

}
_RX = re.compile(r'\b(?:'+'|'.join('(?P<t%d>%s)'%(i,p) for i,p in enumerate(_PATTERNS.values()))+r')\b',re.I)
_TYPES = list(_PATTERNS)
_AUX = re.compile(r'\b(?:was|were|is|are|been|being)\s+(?:(?:\w+ly|first|then|also)\s+){0,3}$',re.I)
_SPEC = re.compile(r'\s+(?:(?:single|thin|polycrystalline|as|mechanically|finely)\s+)*(?:crystals?|samples?|specimens?|flakes?|pellets?|powder)\b',re.I)


def classify(text, section_role=None):
    hits=[]
    for m in _RX.finditer(text):
        if m.group().lower()=="ground" and re.match(r"[\s-]+states?\b",text[m.end():],re.I):
            continue
        typ=_TYPES[int(m.lastgroup[1:])]; before=text[:m.start()]; after=text[m.end():]
        token=m.group().lower(); cat='processing'; why='lexical_candidate'
        # A formula can intervene between a participle and a specimen noun.
        after_formula=after
        f=next((f for f in find_formula_mentions(after) if not after[:f['start']].strip()),None)
        if f:after_formula=after[f['end']:] 
        if typ in ('Measurement','Analysis'): cat=typ.lower(); why='scientific_activity'
        elif typ=='Cooling' and re.search(r'(?:zero[- ]field|field)\s*$',before,re.I): cat='protocol';why='field_cooling'
        elif typ=='Crystal growth' and re.match(r'\s+(?:direction|axis|rate)\b',after,re.I): cat='property';why='noun_modifier'
        elif typ=='Crystal growth' and token=='growth' and (re.match(r'\s+(?:along|occurs|of)\b',after,re.I) or re.search(r'\b(?:layered|oriented|epitaxial)\s*$',before,re.I)): cat='phenomenon';why='nominal_growth'
        elif typ in ('Cooling','Heating','Crystal growth') and re.match(r'\s+(?:rate|direction|axis)\b',after,re.I): cat='property';why='quantity_kind_modifier'
        elif (re.search(r'\b(?:the|as|mechanically|finely|previously)\s*$',before,re.I) or _SPEC.match(after_formula)) and not _AUX.search(before) and (token.endswith(('ed','en')) or token=='grown'):  cat='history_modifier';why='adjectival_participle'
        elif re.search(r'\bduring\s+(?:the\s+)?$',before,re.I) or re.match(r'\s+process\b',after,re.I): cat='process_reference';why='nominal_reference'
        elif re.search(r'\b(?:to|in order to)\s*$',before,re.I) and token in ('grow','cool','heat','mix','grind','press'): cat='process_reference';why='purpose_infinitive'
        elif typ=='Heat treatment': cat='composite';why='composite_description'
        elif _AUX.search(before) or re.search(r'\b(?:and|then|thereafter|followed by)\s*$',before,re.I) or token.endswith('ing') or re.search(r'\b(?:was|were|is|are)\b',before,re.I): why='clause_candidate'
        else: cat='ambiguous';why='unconfirmed_event_grammar'
        hits.append({'type':typ,'category':cat,'basis':why,'start':m.start(),'end':m.end(),'text':m.group()})
    return hits
