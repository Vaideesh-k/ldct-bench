# Band keep-gate test: sanity check

- unmodified output vs part 1, contrast kept (308 comparisons, 44 patches): max abs difference 4.5e-06 (limit 1e-3)
- gate variants at t = 0 vs the normal forward: max abs difference 0.0e+00 in unit space (limit 1e-5)
- whole run: 857 s on mps
- result: **PASS**
