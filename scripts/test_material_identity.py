"""Which materials count as the same across papers (no network).

Run: python scripts/test_material_identity.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.materials_link import normalize_formula
from src.pipeline.resolve import material_key

# Same formula written differently -> same material
assert material_key("x", "Bi2Se3") == material_key("y", "Se3Bi2")
assert material_key("Nickel") == material_key("x", "Ni"), "an element name matches its symbol"
assert material_key("x", "FeCl2·4H2O") == material_key("y", "FeCl2(H2O)4"), "hydrate written two ways"

# Different materials stay different
assert material_key("x", "Co3Sn2S2") != material_key("x", "CO3SN2S2"), "case matters: Co is cobalt, CO is not"
assert material_key("x", "Ni3In2S2") != material_key("x", "Ni3In2Se2")

# A placeholder is not a formula: these must not merge into one node
assert material_key("[PtSe] complex", "null") != material_key("Benzyl chloride", "null")

# Formula checks
assert normalize_formula("H20E")["status"] == "invalid_formula", "E is not an element"
assert normalize_formula("Bi2-xSbxTe3")["status"] == "variable_composition"
assert normalize_formula("CuSO4·5H2O")["status"] == "ok"

print("PASS material identity: formulas, element names, hydrates, placeholders")
