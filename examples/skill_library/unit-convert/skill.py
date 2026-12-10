"""Unit conversion, loaded with use_skill("unit-convert")."""

_FACTORS = {  # to a base unit per dimension
    "km": ("distance", 1000.0), "m": ("distance", 1.0), "mi": ("distance", 1609.344), "ft": ("distance", 0.3048),
    "kg": ("weight", 1.0), "lb": ("weight", 0.45359237),
    "l": ("volume", 1.0), "gal": ("volume", 3.785411784),
}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert value from one unit to another, e.g. convert(26.2, "mi", "km")."""
    a, b = from_unit.lower(), to_unit.lower()
    if {a, b} <= {"c", "f"}:
        if a == b:
            return float(value)
        return value * 9 / 5 + 32 if a == "c" else (value - 32) * 5 / 9
    (dim_a, fa), (dim_b, fb) = _FACTORS[a], _FACTORS[b]
    if dim_a != dim_b:
        raise ValueError(f"can't convert {dim_a} ({a}) to {dim_b} ({b})")
    return value * fa / fb
