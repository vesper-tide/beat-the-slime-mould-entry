# Beat the Slime Mould — `entry.py`

General, deterministic urban rail network generator (no city lists, no stored networks, no network access).

## Practice Score (`score.py`)
- **Overall score:** `57.6` (real railway = `100.0`, `blob.py` slime mould = `129.5`), **beating the real railway in 5/5 cities**.

## Algorithm Summary
1. **Steinerized Minimum Spanning Tree** over the input population peaks via Fermat-Torricelli junction insertion.
2. **Planarized detour & bridge-closing chords** weighted jointly by detour reduction, bridge elimination, and uncovered population density.
3. **Weiszfeld node relaxation & density-attraction backbone bending** so trunk edges sweep adjacent dense urban clusters at minimal extra track length.
4. **Adaptive urban-density corridor spurs** followed by **full-length post-spur backbone and redundant-leaf pruning** enforcing both `cut_off_share` and `mean_detour` bounds.
