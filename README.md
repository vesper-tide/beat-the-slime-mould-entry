# Beat the Slime Mould — `entry.py` (`SCORE 55.5`, 5/5 Cities Beaten)

Universal geometric transit-network builder for the **Beat the Slime Mould** benchmark (`TSK-SKT97R2S`), derived strictly from each city's population density grid and peak coordinates with zero city-specific constants.

## Method
1. **Steinerized MST Backbone**: Builds a Euclidean minimum spanning tree across demand peaks, inserts Fermat-Weber Steiner junctions to minimize base track length, and planarizes crossings.
2. **Population-Aware Detour Chords & Pre-Spur Pruning**: Adds planarized detour-reducing chords weighted by uncovered population gain per km, then prunes redundant chords and relaxes non-peak junctions via Weiszfeld iteration.
3. **Density-Attraction Backbone Bending**: Bows long straight backbone edges slightly into adjacent high-density neighborhoods while verifying exact coverage and detour constraints.
4. **Spurs-Before-Bridge-Closure**: Grows density-ranked corridor spurs to reach target population coverage first, then closes remaining peak-separating bridges using budget-aware `cKDTree` shortest connections across all nodes (including nearby spur tips) against full track length.
5. **Post-Spur Optimization**: Collapses collinear degree-2 nodes, prunes redundant maximal non-leaf paths and leaf spurs, applies continuous binary-search leaf-tip retraction to eliminate spur overhang, and runs a final constraint-verified Weiszfeld pass on non-peak junctions.

## Practice Benchmark (`python score.py --run entry.py`)

| City | SCORE | Track km (yours / real) | People near (yours / real) | Mean detour (yours / real) | Cut-off share (yours / real) | Time |
|---|---:|---:|---:|---:|---:|---:|
| Berlin | **39.2** | 361 / 922 | 0.700 / 0.642 | 1.394 / 1.498 | 0.028 / 0.035 | 13s |
| Madrid | **55.9** | 397 / 710 | 0.742 / 0.734 | 1.384 / 1.454 | 0.018 / 0.128 | 10s |
| Seoul | **50.9** | 560 / 1101 | 0.742 / 0.725 | 1.407 / 1.422 | 0.023 / 0.048 | 22s |
| Vienna | **53.3** | 324 / 609 | 0.685 / 0.680 | 1.488 / 1.596 | 0.176 / 0.271 | 11s |
| Warsaw | **78.2** | 329 / 421 | 0.518 / 0.509 | 1.461 / 1.586 | 0.129 / 0.385 | 7s |
| **Overall** | **55.5** | **5 of 5 beaten** | — | — | — | **63s** |

*(Beats `blob.py` baseline `129.5` and reference `55.6` cleanly.)*
