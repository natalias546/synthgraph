"""Each specimen mention is its own thing; we never merge them by composition."""
import re
from .scientific_event_frames import stable_id, span
from .scientific_formula import find_formula_mentions
_SPEC=re.compile(r'\b(?P<det>the|a|an|these|this|resulting|obtained|as-grown)?\s*(?:(?:resulting|rectangular|single|thin|grown|synthesized|as-grown|polycrystalline)\s+)*(?P<kind>crystals?|samples?|specimens?|mixtures?|pellets?|flakes?|powder|films?)\b',re.I)

def mentions(e):
    text=e['sentence']; formulas=find_formula_mentions(text)
    for m in _SPEC.finditer(text):
        start=m.start(); end=m.end()
        if re.match(r'\s+(?:structure|growth|direction|axis|lattice|phase)\b',text[end:],re.I):continue
        while start<end and text[start].isspace():start+=1
        prior=[f for f in formulas if f['end']<=start and not text[f['end']:start].strip()]
        if not prior:prior=[f for f in formulas if f['start']>=end and re.fullmatch(r'\s+of\s+',text[end:f['start']],re.I)]
        yield {'id':stable_id('SPEC4_',e['id'],start,end),'role':'specimen','kind':m['kind'].lower().rstrip('s'),
               'label':text[start:end], 'span':span(e,start,end), 'formula':prior[-1]['composition']['normalized'] if prior else None,
               'definite':(m['det'] or '').lower() in ('the','these','this','resulting','obtained','as-grown')}
