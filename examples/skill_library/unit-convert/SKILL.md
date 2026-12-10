---
name: unit-convert
description: Convert between metric and imperial units (distance, weight, temperature, volume). Use for any "how many X is Y" question.
---

# Converting units

1. `use_skill("unit-convert")` to load `convert(value, from_unit, to_unit)`.
2. Call it; never convert by hand. Units: km, mi, m, ft, kg, lb, c, f, l, gal.
3. Answer with the converted value rounded sensibly (2 significant decimals),
   and the original value for reference, e.g. "26.2 mi is 42.16 km".
