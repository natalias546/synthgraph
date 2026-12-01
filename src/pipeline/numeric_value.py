"""Numeric grammar shared by quantity scanning and reported-value extraction."""
import math
import re

DECIMAL = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)"
POWER = r"(?:\^\s*(?:\{[+−-]?\d+\}|[+−-]?\d+)|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
NUMBER = rf"(?:(?:{DECIMAL}\s*[×x]\s*)?10\s*{POWER}|{DECIMAL}(?:[eE][+−-]?\d+)?)"
WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
DURATION = r"(?i:" + "|".join(WORDS) + r")(?=\s+(?:days?|seconds?|minutes?|weeks?|hours?)\b)"
# A space alone does not establish an exponent. Keep this entire candidate for review.
FLAT_POWER = r"10[ \t]+[+−-]?\d+"
SPELLED_OR_NUMBER = rf"(?:{FLAT_POWER}|{NUMBER}|{DURATION})"
_SUPER = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")


def magnitude(raw):
    if raw.lower() in WORDS:
        return WORDS[raw.lower()]
    if re.fullmatch(FLAT_POWER, raw):
        return None
    raw = raw.replace("−", "-").strip()
    power = re.fullmatch(rf"(?:({DECIMAL})\s*[×x]\s*)?10\s*({POWER})", raw)
    if power:
        exp = power[2].translate(_SUPER).strip("^{} ")
        raw = (power[1] or "1") + "e" + exp
    value = float(raw)
    return value if math.isfinite(value) else None
