"""Reversible normalization candidates; no global rewriting of source text."""
import re
from .scientific_formula import find_formula_mentions
from .scientific_context import quantities

def normalization_candidates(text):
    rows=[]
    for f in find_formula_mentions(text):
        if f['text']!=f['composition']['normalized']:
            rows.append({'start':f['start'],'end':f['end'],'original':f['text'],'normalized':f['composition']['normalized'],'kind':'formula','status':'grammar_validated'})
    for q in quantities(text):
        a,b=q['span_start'],q['span_end']; raw=text[a:b]
        # Lost superscript in pressure is plausible but not independently proven.
        if q['kind']=='scientific_notation_pressure':
            normalized=re.sub(r'(\d+)\s*[-−]\s*(\d+)\s*Torr',r'\1^-\2 Torr',raw.strip())
            rows.append({'start':a,'end':b,'original':raw,'normalized':normalized,'kind':'pressure_exponent','status':'candidate'})
        elif re.search(r'\d(?:Oe|Torr|°C|K)\b',raw):
            normalized=re.sub(r'(\d)(Oe|Torr|°C|K)\b',r'\1 \2',raw)
            rows.append({'start':a,'end':b,'original':raw,'normalized':normalized,'kind':'unit_spacing','status':'candidate'})
    for m in re.finditer(r'\bM\s+\(\s*T\s*\)',text):
        rows.append({'start':m.start(),'end':m.end(),'original':m.group(),'normalized':'M(T)','kind':'symbol_spacing','status':'candidate'})
    return rows
