# Changelog

## Breaking changes

- `setup_reference()` no longer runs QC filtering or HVG selection automatically. It raises an error and tells you which `scanpy` function to run first.
- `setup_reference()` dropped the `copy` parameter.
- `setup_reference()` and `setup_spatial()` return `AnnData` instead of `dict`.
- `remove_mt` was renamed to `warn_mt` in both functions. MT/HLA/RPL genes now get a warning instead of automatic removal.
- `DOT.fit()` no longer accepts `mode`, `ratios_weight`, or `max_spot_size`. Pass these to `DOT()` when you construct it instead. `max_spot_size` was renamed to `max_size`.
- `DOT.get_weights()` returns a `pandas.DataFrame` instead of a numpy array.
- `kmeans_define_subtypes()` now returns a `DataFrame`.

## New features

- `setup_reference()` now supports predefined subtype annotations. This works alongside the existing k-means discovery. New functions: `predefined_subtypes()`, `check_subtype_consistency()`, `summarize_subtypes()`, `select_de_genes()`, `validate_reference_input()`.
- `DOT()` accepts `gene_weight`, `spot_weight`, `spatial_weight`, `ratios_weight`, `sparsity_coef`, and `cluster_weight` directly. You can also override any lambda value directly, or pass your own `weights_to_lambdas` function.
- `cluster_weight` implements `l_c`. This is the cluster-wise cosine term from the R package. It matches R's behaviour and is off by default.
- `setup_reference()` exposes the k-means subtype-count heuristic and per-type cell cap through `kws_kmeans`. Defaults match the previous hardcoded values. It also adds `min_frac` to filter out small clusters as noise.
- `setup_reference()` can further sub-cluster predefined subtypes that are under-resolved relative to the k-means heuristic. Set `refine_undersized=True` and pass `kws_refine` to control it. New functions: `plan_subtype_refinement()`, `refine_predefined_subtypes()`.
- `setup_reference()` stores a diagnostic table in `uns['subtype_plan']` when using predefined sub-clusters, with per-label cell counts, expected-vs-current cluster counts, and (when `refine_undersized=True`) how many sub-clusters were actually produced.
- `kmeans_define_subtypes()` exposes `max_genes` to control the gene-narrowing threshold, previously hardcoded at 500.
- `DOT.print_config()` prints the resolved optimisation configuration.
- `get_weights()` and `get_cell_types()` accept a `level` parameter. This aggregates results at any level of the subtype hierarchy.
- `plot_spatial_weights()` and `plot_cell_type_proportions()` accept a `DataFrame` directly.
- Added `dotpy.ds.toy_reference()` for generating synthetic test data.

## Fixes

- Fixed `_safe_log2`. It returned different values than R's `safelog2` for zero and negative inputs. This affects the abundance-matching and spatial-coherence loss terms.

## Other

- Added a `pytest` test suite with about 349 tests and 97% line coverage.
- Updated `run_dot_cli.py`, `example.py`, `README.md`, and `QUICKSTART.md` for the new API.
