"""Case-sensitive offline unit recognizer backed by the local JSON-LD vocabulary."""
import json
import re
from pathlib import Path

_REGISTRY = Path(__file__).resolve().parents[2] / "ontology/scientific_units.jsonld"



def _pattern(symbol):
    parts = re.split(r"(\^-?\d+|[ /])", symbol)
    tokens = []
    for part in parts:
        if part.startswith("^") and part[1:].lstrip("-").isdigit():
            exponent = part[1:]
            raised = exponent.translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
            sign = exponent.replace("-", "[-−]")
            tokens.append(r"(?:\^\{" + sign + r"\}|\^" + sign + "|" + (sign + "|" if exponent.startswith("-") else "") + raised + ")")
        elif part == " ":
            tokens.append(r"(?:\s+|\s*·\s*)")
        elif part == "/":
            tokens.append(r"\s*/\s*")
        else:
            tokens.append(re.escape(part))
    return "".join(tokens)


_rows = json.loads(_REGISTRY.read_text("utf8"))["@graph"]
_bases = {row["prefixSymbol"]: row["@id"] for row in _rows if "prefixSymbol" in row}
_prefixes = {
    "f": ("femto", -15), "p": ("pico", -12), "n": ("nano", -9),
    "µ": ("micro", -6), "μ": ("micro", -6), "u": ("micro", -6),
    "m": ("milli", -3), "c": ("centi", -2), "d": ("deci", -1),
    "k": ("kilo", 3), "M": ("mega", 6), "G": ("giga", 9), "T": ("tera", 12),
}
_entries = sorted(((symbol, row["@id"]) for row in _rows
                   for symbol in row["symbols"]), key=lambda item: -len(item[0]))
_patterns = [(re.compile(_pattern(symbol)), iri) for symbol, iri in _entries]
_POWER = r"(?:\^\{[+\-−]?\d+\}|\^[+\-−]?\d+|[ \t]*[+\-−]\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
_atom = "(?:" + "|".join(re.escape(s) for s, _ in _entries if re.fullmatch(r"[\wΩΩµμ°Å%]+", s)) + ")"
_factor = _atom + _POWER + "?"
# An operator or a power is evidence of another factor. Bare prose after
# whitespace is not. Admit conventional prefixed symbols without assigning an IRI.
_symbol = r"(?!(?i:and|to)\b)[A-Za-zµμΩΩÅ]+"
_prefixed = r"(?:[fpnuµμmkMGT](?:s|g|m|L|V|A|W|Hz|Pa|J|N|F|S|K|Ω)|Hz|kg|atm|dyn)"
_boundary = r"(?![\w⁺⁻^]|[-−]\d)"
_generated = "(?:" + "|".join(map(re.escape, _prefixes)) + ")(?:" + "|".join(map(re.escape, _bases)) + ")"
_bare = "(?:" + _atom + "|" + _generated + "|" + _prefixed + ")" + _POWER + "?"
_powered = _symbol + _POWER
_operand = "(?:" + _symbol + _POWER + "?" + ")"
_group = r"\(\s*" + _operand + r"(?:(?:\s+|\s*[·/]\s*)" + _operand + r")*\s*\)"
_after_operator = "(?:" + _group + "|" + _operand + ")"
_tail = (r"(?:\s*[·/]\s*" + _after_operator + _boundary +
         r"|\s+(?:" + _powered + "|" + _bare + ")" + _boundary + ")*")
# Match registered multi-token aliases first, then consume any extra factors.
_head = "(?:" + "|".join([pat.pattern for pat, _ in _patterns] + [_powered, _bare]) + ")"
UNIT = "(?-i:" + _head + _boundary + _tail + r"(?!\s*[·/]))"


_symbols = dict(_entries)
_term = re.compile(r"(?P<symbol>[A-Za-zµμΩΩÅ°%]+)(?P<power>" + _POWER + ")?")
_separator = re.compile(r"\s*[·/]\s*|\s+")
_digits = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹−", "+-0123456789-")


def _factors(raw):
    """Each factor retains its source spelling and its preceding separator."""
    factors = []
    pos = 0
    group = False
    while pos < len(raw):
        separator = _separator.match(raw, pos) if factors else None
        if factors and not separator:
            return []
        sep = separator[0] if separator else ""
        pos += len(sep)
        denominator = "/" in sep or group
        if raw.startswith("(", pos):
            if group or "/" not in sep:
                return []
            group = True
            pos += 1
        term = _term.match(raw, pos)
        if not term:
            return []
        symbol = term["symbol"].replace("Ω", "Ω")
        prefix = ""
        base = symbol
        if symbol not in _bases and symbol[:1] in _prefixes and symbol[1:] in _bases:
            prefix, base = symbol[0], symbol[1:]
        power = term["power"] or ""
        exponent = int(power.translate(_digits).strip().strip("^{}")) if power else 1
        name, scale = _prefixes.get(prefix, (None, 0))
        factors.append({"raw": term[0], "separator": sep, "prefix": prefix, "prefix_name": name,
                        "base_symbol": base, "base_iri": _bases.get(base) or _symbols.get(base),
                        "prefix_power10": scale, "power_text": power,
                        "exponent": -exponent if denominator else exponent})
        pos = term.end()
        if group and raw.startswith(")", pos):
            group = False
            pos += 1
    return [] if group else factors


def _signature(factors):
    if not factors or any(f["base_iri"] is None for f in factors):
        return None
    powers = {}
    scale = 0
    for factor in factors:
        base = factor["base_iri"]
        powers[base] = powers.get(base, 0) + factor["exponent"]
        scale += factor["prefix_power10"] * factor["exponent"]
    return tuple(sorted((base, n) for base, n in powers.items() if n)), scale


_equivalents = {key: iri for symbol, iri in _entries if (key := _signature(_factors(symbol)))}


def unit_metadata(raw):
    # In this conductance expression h is Planck's constant, not an hour.
    if re.fullmatch(_pattern("e^2/h"), raw):
        return {"unit_iri": "urn:synthgraph:unit:ElementaryChargeSquaredPerPlanckConstant",
                "unit_status": "resolved", "unit_factors": [], "unit_prefix_power10": None}
    # Docling occasionally joins the speed factors and separates the exponent.
    factor_text = re.sub(r"^mmh(?=\s*[-−]1$)", "mm h", raw)
    factor_text = re.sub(r"^([µμ]Ω)cmK(?=[⁻^−-])", r"\1 cm K", factor_text)
    factors = _factors(factor_text)
    key = _signature(factors)
    iri = next((iri for pattern, iri in _patterns if pattern.fullmatch(raw)), None)
    iri = iri or _equivalents.get(key)
    return {"unit_iri": iri, "unit_status": "resolved" if iri else "unresolved",
            "unit_factors": factors, "unit_prefix_power10": key[1] if key else None}
