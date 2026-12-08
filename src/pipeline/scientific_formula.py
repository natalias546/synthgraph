"""Recognizes chemical formulas in text, including symbolic ones.

This only checks the syntax, not whether the chemistry makes sense. Variables like x or n are kept as-is.
"""
from __future__ import annotations

import re
from .scientific_entity_identity_elements import ELEMENTS

_SUBS = str.maketrans('₀₁₂₃₄₅₆₇₈₉₊₋', '0123456789+-')
_LATEX = re.compile(r'\\(?:mathrm|text|ce)\s*\{([^{}]{1,120})\}')
_GROUP = re.compile(r'[A-Z][a-z]?')
_COEFF = re.compile(r'(?:\d+(?:\.\d+)?(?:\s*[-+]\s*[a-z](?:\d+)?)?|[a-z](?:\d+)?)')
_CANDIDATES = re.compile(r'(?<![\w])(?:\([A-Z][A-Za-z0-9.+\-−]*\)|[A-Z][a-z]?[0-9₀-₉]*)[A-Za-z0-9₀-₉()+·⋅.\-−]{1,95}(?![\w])')


def normalize_formula(text: str) -> str:
    value = str(text).translate(_SUBS).replace('−', '-').replace('⋅', '·')
    value = _LATEX.sub(lambda m: m.group(1), value)
    value = value.replace('$', '').replace(' ', '')
    value = re.sub(r'\\(?:left|right)', '', value)
    value = value.replace('_{', '').replace('^{', '').replace('{', '').replace('}', '')
    return value


def parse_formula(token: str):
    """Return the parsed composition, or None if it's ambiguous.

    Charges and isotopes aren't read as stoichiometry, and product codes like H20E are skipped.
    """
    s = normalize_formula(token).strip(' ,;:')
    if not s or len(s) > 120 or any(x in s for x in ('/', '=', ':')):
        return None
    s = s.rstrip('.')
    if s.count('(') != s.count(')') or s.count('(') > 4:
        return None
    parts = s.split('·')
    elements = []
    terms = []
    variables = set()
    def parse_segment(segment):
        i=0;parsed=[]
        if len(segment)>1 and segment[0] in 'nxyz' and segment[1].isupper():
            variables.add(segment[0]);parsed.append({'kind':'coefficient','symbol':segment[0]});i=1
        def coeff(pos):
            m=_COEFF.match(segment,pos)
            if not m:return '1',pos
            value=re.sub(r'\s+','',m.group())
            for var in re.findall(r'[a-z]',value):variables.add(var)
            return value,m.end()
        while i < len(segment):
            if segment[i]=='(':
                depth=1;j=i+1
                while j < len(segment) and depth:
                    if segment[j]=='(':depth+=1
                    if segment[j]==')':depth-=1
                    j+=1
                if depth:raise ValueError('unclosed group')
                inner=parse_segment(segment[i+1:j-1]);factor,i=coeff(j)
                parsed.append({'kind':'group','members':inner,'coefficient':factor});continue
            m=_GROUP.match(segment,i)
            if m is None:raise ValueError('invalid element or suffix')
            symbol=m.group()
            endpos=m.end()
            if symbol not in ELEMENTS and symbol[0] in ELEMENTS:
                symbol=symbol[0]
                endpos=i+1
            if symbol not in ELEMENTS:raise ValueError('invalid element or suffix')
            elements.append(symbol)
            factor,i=coeff(endpos)
            parsed.append({'kind':'element','symbol':symbol,'coefficient':factor})
        return parsed
    try:
        for part in parts:
            if not part: return None
            terms.append(parse_segment(part))
    except (ValueError,RecursionError):return None
    if len(elements)<2:return None
    if not (any(c.isdigit() for c in s) or '(' in s or variables):return None
    return {'original':str(token), 'normalized':s,'elements':sorted(set(elements)),
            'variables':sorted(variables),'terms':terms,
            'symbolic':bool(variables)}


def find_formula_mentions(text):
    """Find formulas with their positions in the source. No made-up chemicals."""
    original=str(text or '')
    results=[]
    for m in _CANDIDATES.finditer(original):
        textpart=m.group().rstrip('.,;:')
        obj=parse_formula(textpart)
        if obj:results.append({'text':textpart,'start':m.start(),
                               'end':m.start()+len(textpart),'composition':obj})
    latex_re=re.compile(r'\\(?:mathrm|text|ce)\{[^{}]{2,120}\}')
    for m in latex_re.finditer(original):
        obj=parse_formula(m.group())
        if obj:results.append({'text':m.group(),'start':m.start(),'end':m.end(),
                               'composition':obj})
    spaced = re.compile(r'(?<![\w])(?:[A-Z][a-z]?[ \t]*[0-9₀-₉]+[ \t]+){1,9}[A-Z][a-z]?[ \t]*[0-9₀-₉]+(?![\w])')
    for m in spaced.finditer(original):
        obj = parse_formula(m.group())
        if obj and len(obj['elements']) >= 2:
            results.append({'text':m.group(),'start':m.start(),'end':m.end(),
                            'composition':obj,'normalization_method':'chemical_token_reassembly'})
    chosen=[]
    for m in sorted(results,key=lambda r:(r['start'],-(r['end']-r['start']))):
        if any(m['start']<n['end'] and n['start']<m['end'] for n in chosen):continue
        chosen.append(m)
    return chosen
