# Configuration Guide

Everything in ML-SAPIE is driven by a single YAML file, validated on load by the Pydantic models in [`src/config.py`](../src/config.py). If a value is missing, the documented default is used; if a value is invalid, the run stops immediately with a clear error.

The default configuration is [`src/input.yaml`](../src/input.yaml). This guide explains every section. Ready-to-use starting points are in [`input_templates/`](input_templates/).

> **Tip:** a timestamped copy of the exact config used (`input_used_<timestamp>.yaml`) is written to the output directory on every run, so results are always traceable to their settings.

---

## Top-level structure

```yaml
run_settings:        # parallelism, seed, ML on/off
io:                  # input/output paths
physics:             # surface, energy references, reactive states
analysis:            # fragmentation, PDF, SOAP
ml:                  # models, uncertainty, BO, discovery, adsorbates
structure:           # placement + geometry optimization
database_generator:  # settings for `build-db`
dft_optimizations:   # VASP parameters (used by the AiiDA orchestration)
```

---

## `run_settings`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `n_processes` | int ≥ 1 | 1 | Parallel worker processes for the `process` stage. |
| `enable_ml` | bool | true | If false, `train` skips model fitting (analysis only). |
| `enable_interactive_3d_viz` | bool | false | Generate interactive 3D views for generated candidates. |
| `random_seed` | int | 42 | Global seed for NumPy/Python RNG — set for reproducibility. |

---

## `io`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `base_directory` | path | `.` | Root searched recursively for DFT systems (folders containing both `OUTCAR` and `CONTCAR`). Must exist. |
| `output_directory` | path | `outputs` | Where all results, checkpoints, plots, and the config copy are written. |

---

## `physics`

Defines the chemical system and energetic references.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `surface_atom_types` | list[str] | `[]` | Chemical symbols treated as the surface (e.g. `[Au]`). |
| `ad_atoms` | str | `None` | Symbol of an adatom on the surface, if any. |
| `atomic_charges` | dict | `{}` | Optional partial charges per element (for dipole features). |

### `physics.energetic_references`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `surface_gas_phase_energy` | float | 0.0 | Energy (eV) of the clean relaxed surface. Used in `E_ads = E_total − E_surface − E_adsorbates`. |

> If a file named `slab_energy.txt` exists in the working directory, its value **overrides** this field at runtime (and the override is recorded in the saved config copy).

### `physics.reference_gas_phase_energies`

Dict mapping each adsorbate formula to its isolated gas-phase energy (eV), e.g.:

```yaml
reference_gas_phase_energies:
  C3H7NO2S: -79.075124   # neutral cysteine
  C3H6NO2S: -75.693615   # deprotonated cysteine
```

### `physics.energy_validation`

Bounds used to reject unphysical or unconverged DFT results during `process`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `max_total_energy` | float | 0.0 | Reject systems with total energy above this. |
| `max_adsorption_energy` | float | 10.0 | Reject systems with `E_ads` above this. |
| `min_adsorption_energy` | float | −15.0 | Reject systems with `E_ads` below this. Must be `< max_adsorption_energy`. |

### `physics.reactive_states`

Optional grand-canonical treatment of protonation/deprotonation. Leave `enabled: false` to ignore entirely.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | false | Enable state-aware adsorption-energy corrections. |
| `enumerate_protonation_states` | bool | false | Build protonated/deprotonated variants during `build-db`. |
| `protonation_site_elements` | list[str] | `[]` | Elements that may gain a proton (e.g. `[N]`). |
| `deprotonation_site_elements` | list[str] | `[]` | Elements that may lose a proton (e.g. `[O, S]`). |
| `protonation_site_priority` | dict | `{}` | Per-element priority (lower = preferred). |
| `deprotonation_site_priority` | dict | `{}` | Per-element priority (lower = preferred). |
| `max_protonations` | int ≥ 0 | 0 | Max protonations applied per template. |
| `max_deprotonations` | int ≥ 0 | 0 | Max deprotonations applied per template. |
| `proton_bond_length` | float > 0 | 1.05 | Bond length (Å) when adding a proton. |
| `reservoir_chemical_potentials` | dict | `{}` | Chemical potentials μᵢ (eV) for reservoir species (e.g. `H`, `e-`). |
| `state_stoichiometries` | dict | `{}` | Per-formula stoichiometries νᵢ; correction = Σ νᵢ·μᵢ. |
| `default_state_stoichiometry` | dict | `{}` | Fallback stoichiometry for formulas with no explicit entry. |

---

## `analysis`

Controls descriptor computation.

### `analysis.fragmentation`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `tolerance_bond_cutoff` | float ≥ 0 | 0.5 | Added to summed covalent radii for bond detection. Larger = more permissive bonding. |
| `replication` | int ≥ 1 | 6 | Periodic replication factor for inter-fragment distances. |

### `analysis.pair_distribution_function`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `r_max` | float ≥ 0 | 30.0 | Max distance (Å) for the PDF. |
| `bin_size` | float > 0 | 0.1 | Histogram bin width (Å). |

### `analysis.soap`

[SOAP](https://singroup.github.io/dscribe/) local-environment descriptors.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `r_cut` | float ≥ 0 | 6.0 | Cutoff radius (Å) for the local environment. |
| `n_max` | int ≥ 1 | 8 | Number of radial basis functions. |
| `l_max` | int ≥ 0 | 6 | Maximum angular degree. |

---

## `ml`

The machine-learning core.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `models` | list[str] | `[rf]` | Models to train: `rf`, `xgb`, `cb`, `ngb`. Use an ensemble (not `rf`-only) so inter-model variance grows out-of-distribution. |
| `test_size` | float | 0.2 | Held-out test fraction. |
| `cv_folds` | int | 5 | Cross-validation folds (read from YAML). |
| `random_state` | int | 42 | Seed for the ML split/models. |
| `stability_threshold` | float | −0.5 | `E_ads` (eV) below which a structure is considered stable. |
| `max_systems_for_plot` | int | 250 | Cap on systems drawn in heavy plots. |
| `generate_structures` | bool | false | Whether `generate` actually proposes structures. |
| `n_candidates` | int | 50 | Number of candidates to generate. |
| `n_best_candidates` | int | 15 | Number of top candidates to write out. |

### Per-model estimator counts

Read from YAML and applied to the corresponding model: `rf_n_estimators`, `xgb_n_estimators`, `cb_n_estimators` (e.g. `400`, `500`, `400`). More trees = more stable but slower.

### Uncertainty / OOD (`ml`)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `uncertainty_target_coverage` | float | 0.90 | Target coverage for the conformal multiplier. |
| `enable_ood_uncertainty` | bool | true | Add a distance-to-training-manifold penalty so far-from-data predictions report high uncertainty. |
| `ood_pca_components` | int | 40 | PCA components for the OOD distance. |
| `ood_k_neighbors` | int | 5 | k for the k-NN OOD distance. |

See [`src/ml/ood_uncertainty.py`](../src/ml/ood_uncertainty.py).

### `ml.feature_reduction`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable` | bool | false | Turn dimensionality reduction on. |
| `method` | str | `pca` | `pca` or `selectkbest`. |
| `n_components` | float (0–1) or int | 0.95 | For PCA: float = variance retained, int = component count. For `selectkbest`: int = number of features kept (scored against both energy targets). |

### `ml.similarity`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `metric` | str | `cosine` | Distance metric for system similarity. |
| `chunk_size` | int | 2000 | Batch size for similarity computation. |
| `pool_percentage` | float (0–100) | 30.0 | Fraction of systems pooled per category. |
| `selection_percentage_from_pool` | float (0–100) | 10.0 | Fraction randomly drawn from each pool for output. |

### `ml` — estimator and uncertainty settings

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `n_jobs` | int | -1 | Parallel jobs for tree ensembles (-1 = all cores). |
| `cv_folds` | int | 5 | Cross-validation folds used during training. |
| `rf_n_estimators` | int | 100 | Trees in the RandomForest model (`rf`). |
| `xgb_n_estimators` | int | 100 | Boosting rounds for XGBoost (`xgb`). |
| `cb_n_estimators` | int | 300 | Boosting rounds for CatBoost (`cb`). |
| `nn_hidden_layers` | list[int] | [256, 128, 64] | Hidden layer sizes for the MLP model (`nn`). |
| `uncertainty_target_coverage` | float (0–1) | 0.90 | Coverage targeted by the conformal uncertainty multiplier. |
| `enable_ood_uncertainty` | bool | true | Inflate uncertainty far from the training manifold. |
| `ood_pca_components` | int | 40 | PCA components used for the OOD distance metric. |
| `ood_k_neighbors` | int | 5 | Neighbours used for the OOD distance metric. |

### `ml.bayesian_optimization`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable` | bool | false | Use Bayesian optimization (skopt) instead of random sampling in `generate`. |
| `n_calls` | int ≥ 1 | 50 | Objective evaluations per optimization. |
| `n_initial_points` | int ≥ 1 | 10 | Random points before the surrogate kicks in. |
| `predefined_surfaces` | list[path] | null | Optional explicit surface files to optimize on. |
| `dimensions` | block | — | Search space (see below). |

### `ml.discovery` (iterative discovery loop)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable` | bool | false | Run the iterative discovery loop (1 exploitation + n−1 discovery iterations). |
| `n_iterations` | int ≥ 1 | 5 | Total iterations. |
| `novelty_weight` | float (0–1) | 0.5 | Exploration strength. The objective is `minimize(E_ads − novelty_weight·uncertainty)`; higher = explores more uncertain regions. |

### `ml.adsorbates`

List of adsorbates the generator may place. Each entry:

```yaml
- anchor_molecule: [C3H7NO2S]   # formula(s)
  placement_policy: adsorbed    # adsorbed | gas_phase | any
  anchor_element: [S]           # element(s) used as the surface anchor
```

---

## `structure`

Adsorbate placement and geometry optimization.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `n_molecules_min` / `n_molecules_max` | int ≥ 0 | 1 / 1 | Range of adsorbate molecules per generated system. |
| `min_mol_distance` | float ≥ 0 | 2.0 | Minimum center-of-mass separation (Å) between molecules. |
| `overlap_threshold` | float (0–1) | 1.0 | Atom-overlap collision threshold. |
| `always_reconstruct_surface` | bool | false | Rebuild the surface from parameters even if the input is already a slab. |

Synthetic-surface generation (used when building surfaces from a bulk): `surface_miller_index`, `surface_layers`, `surface_size`, `surface_layers_fixed`, `vacuum`, `crystal_structure`, `lattice_parameter`, `enumerate_terminations`, `min_slab_thickness`, `min_vacuum_thickness_for_slab_gen`, `symmetrize_slabs_in_gen`, and related fields (see `config.py` for the full list).

### Geometry optimization

ML-SAPIE applies up to three optimization levels before scoring a candidate:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `apply_height_optimization` | bool | true | **Level 1**: scan Z-height for the best energy. |
| `height_optimization_z_range` | float | 0.5 | ± Z range sampled (Å). |
| `height_optimization_n_samples` | int ≥ 2 | 5 | Number of Z samples. |
| `apply_geometry_relaxation` | bool | true | **Level 2**: BFGS relaxation with the chosen calculator. |
| `geometry_relax_fmax` | float | 0.1 | Force convergence (eV/Å). |
| `geometry_relax_max_steps` | int ≥ 1 | 50 | Max relaxation steps. |
| `apply_interaction_scoring` | bool | true | **Level 3**: score inter-molecular interactions for multi-adsorbate systems. |

**Pre-relaxation backend:**

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `relax_calculator` | str | `uff` | `mace` (universal MLIP — **recommended**, correct metal–thiolate bonds), `uff` (fast but inaccurate for Au–S), or `none`. |
| `use_uff_calculator` | bool | true | Legacy flag; used only when `relax_calculator` is unset (`true`→uff, `false`→none). |
| `mace_model` | str | `small` | `small`/`medium`/`large` or a path to a local model file (use a local path on offline nodes). |
| `mace_device` | str | `cpu` | `cpu` or `cuda`. |
| `mace_dispersion` | bool | true | Add D3 dispersion (needs `torch-dftd`); important for vdW systems, falls back gracefully if unavailable. |

> Using `uff` instead of `mace` was the source of 5–11 eV prediction errors for Au–S systems, because UFF cannot place the thiolate bond correctly. Prefer `mace` whenever you can cache the model.

**Z-bounds control** — choose exactly one:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `clamp_anchor_z` | bool | false | **Recommended.** Anchor atom may move within `[z_min, z_max]`. |
| `freeze_anchor_z` | bool | false | Lock the anchor Z at the value found by BO. |

---

## `database_generator` (for `build-db`)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable` | bool | false | Must be true to run `build-db`. |
| `surface_file` | str | null | CONTCAR/POSCAR/CIF for the surface or bulk. |
| `surface_type` | str | `auto` | `auto`, `slab`, or `bulk`. |
| `adsorbates` | list | null | Adsorbate files + placement policies. |
| `anchor_rules` | list | null | Per-formula allowed anchor elements. |
| `n_systems_to_generate` | int ≥ 1 | 100 | Number of diverse systems to build. |
| `output_database_directory` | str | null | Where to write the generated structures. |
| `dimensions` | block | null | Placement search space (see below). |

---

## Placement `dimensions`

Used by both `ml.bayesian_optimization` and `database_generator`. Coordinates are fractional (x, y) and absolute height (z, Å) relative to the highest surface atom; the angle is in degrees.

| Key | Default | Description |
|-----|---------|-------------|
| `x_min` / `x_max` | 0.0 / 1.0 | Fractional surface coords. |
| `y_min` / `y_max` | 0.0 / 1.0 | Fractional surface coords. |
| `z_min` / `z_max` | 1.0 / 3.0 | Adsorbed height range (Å). |
| `z_min_gas` / `z_max_gas` | 5.0 / 15.0 | Gas-phase height range (Å). |
| `angle_min` / `angle_max` | 0.0 / 360.0 | Rotation range (degrees). |

---

## `dft_optimizations`

Consumed by the AiiDA orchestration in `run_pipeline.py` (not by the ML-only commands). Contains `max_concurrent_jobs`, `code_label`, `potential_family`, a `vasp_parameters` block (`encut`, `ediff`, `ediffg`, `ismear`, `ibrion`, `nsw`, …), a `kpoints.distance`, and a job `options.resources` block. Tune these to your VASP setup and queue.

---

## See also

- [Tutorials](TUTORIALS.md) — apply these settings in a real run.
- [Feature Descriptions](../FEATURE_DESCRIPTIONS.md) — what the descriptors mean.
- [`input_templates/`](input_templates/) — ready-to-use configs.
