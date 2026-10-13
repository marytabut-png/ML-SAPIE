# ML-SAPIE

**Machine Learning for Surface Adsorption Prediction, Interpretation and Exploration**

[![License: PolyForm Strict 1.0.0](https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)

ML-SAPIE is a Python framework for the machine-learning-driven analysis and *de novo* generation of surface–adsorbate systems. It turns a set of first-principles (DFT) calculations into trained, uncertainty-aware ML models, and then uses those models to propose new, energetically favorable atomic configurations on a surface.

It was built around the study of molecular adsorption on metal surfaces (e.g. cysteine on Au), but the pipeline is general: point it at a directory of VASP calculations and it will extract physically meaningful descriptors, train models to predict total and adsorption energies, and search for more stable structures via Bayesian optimization.

---

## What ML-SAPIE does

| Stage | What happens |
|-------|--------------|
| **Build database** | Generate a diverse set of candidate structures (adsorbate placements, orientations, multiplicities, protonation states) ready for DFT. |
| **Process** | Read VASP outputs (`OUTCAR`/`CONTCAR`), fragment the system into surface + molecules, and compute structural, geometric, chemical, SOAP, and energetic descriptors. |
| **Train** | Train an ensemble of regressors (Random Forest, XGBoost, CatBoost, NGBoost) for total and adsorption energy, with conformal + out-of-distribution uncertainty calibration. |
| **Generate** | Propose new structures via Bayesian optimization, optionally with an iterative discovery loop that balances stability against model uncertainty. |
| **Outputs** | Produce analysis reports, parity plots, SHAP feature attributions, similarity heatmaps, and (optionally) interactive 3D visualizations. |

Key features:

- **Physically grounded descriptors** — SOAP local environments, pair-distribution peaks, coordination numbers, tilt angles, dipoles, adsorption-site classification. See [FEATURE_DESCRIPTIONS.md](FEATURE_DESCRIPTIONS.md).
- **Uncertainty-aware ML** — an ensemble plus conformal calibration and a distance-to-training-manifold (OOD) term, so generated candidates are not "confidently wrong" far from the training data.
- **Chemistry-aware pre-relaxation** — optional MACE universal MLIP relaxation places the adsorbate–surface bond near the DFT minimum before scoring.
- **Reactive-state support** — enumerate protonation/deprotonation states and apply grand-canonical energy corrections.
- **Reproducible** — global random seed, and a timestamped copy of the exact config used is saved with every run.

---

## Installation

```bash
conda env create -f environment_ml-sapie-env.yml
conda activate ml-sapie-env
```

This installs everything needed for the analysis, training, and generation stages (including the optional MACE pre-relaxation backend). The DFT-submission orchestration in `run_pipeline.py` additionally requires [AiiDA](https://www.aiida.net/), which is **not** part of this environment.

See **[tutorials/INSTALLATION.md](tutorials/INSTALLATION.md)** for cluster-specific notes, the MACE model cache step, and troubleshooting.

---

## Quick start

> **New here?** Start with the **[guided tour](tutorials/TUTORIALS.md)** — its first hands-on lesson generates real structures using the bundled example files in [`examples/structures/`](examples/structures/), with **no DFT required**.

All commands are run from the repository root and take the form:

```bash
python -m src.main <config.yaml> <command>
```

A ready-to-edit configuration lives at [`src/input.yaml`](src/input.yaml). Using it:

```bash
# 1. (Optional) Generate a database of candidate structures for DFT
python -m src.main src/input.yaml build-db

# --- run your DFT (VASP) calculations on the generated structures ---

# 2. Extract ML descriptors from the DFT outputs
python -m src.main src/input.yaml process

# 3. Train the ML models
python -m src.main src/input.yaml train

# 4. Generate new, more stable structures
python -m src.main src/input.yaml generate

# 5. Build analysis reports and plots
python -m src.main src/input.yaml outputs
```

Or run the whole ML side end-to-end:

```bash
python -m src.main src/input.yaml full_run
```

Then browse the results in your browser:

```bash
python -m src.main src/input.yaml gui
```

> **Input layout.** `process` discovers systems by recursively searching `io.base_directory` for folders that contain both an `OUTCAR` and a `CONTCAR`. Outputs are written under `io.output_directory` (default `outputs/`).

For a complete, copy-pasteable walkthrough, see **[tutorials/TUTORIALS.md](tutorials/TUTORIALS.md)**.

---

## Commands

| Command | Description |
|---------|-------------|
| `build-db` | Generate a structure database for DFT (requires `database_generator.enable: true`). |
| `process`  | Extract ML descriptors from DFT outputs into `processed_data.pkl`. |
| `train`    | Train the ML ensemble and run similarity/classification analysis. |
| `generate` | Propose new structures via Bayesian optimization / discovery. |
| `outputs`  | Build reports and plots from saved checkpoints. |
| `full_run` | Run `process → train → generate → outputs` in sequence. |
| `gui`      | Launch the Flask dashboard to browse the output directory. |

`run_pipeline.py` is a higher-level [Click](https://click.palletsprojects.com/) orchestrator that wires the ML-SAPIE stages together with AiiDA-managed VASP relaxations (slab relaxation, supercell creation, DFT submission/export). Use it when you want the *full* DFT + ML loop automated on a cluster; use `python -m src.main` directly for the ML-only workflow.

---

## Configuration

Everything is driven by a single YAML file, validated on load by Pydantic models in [`src/config.py`](src/config.py). The main sections are:

- `run_settings` — parallelism, random seed, ML on/off, 3D viz.
- `io` — input (`base_directory`) and output (`output_directory`) paths.
- `physics` — surface atoms, energy references, validation bounds, reactive (protonation) states.
- `analysis` — fragmentation, pair-distribution-function, and SOAP parameters.
- `ml` — model list, uncertainty/OOD settings, Bayesian optimization, discovery loop, adsorbate definitions.
- `structure` — adsorbate placement, geometry-optimization levels, MACE pre-relaxation, z-bounds control.
- `database_generator` — settings for the `build-db` stage.
- `dft_optimizations` — VASP/k-point parameters consumed by the AiiDA orchestration.

Every parameter is documented in **[tutorials/CONFIGURATION_GUIDE.md](tutorials/CONFIGURATION_GUIDE.md)**, and ready-to-use templates live in **[tutorials/input_templates/](tutorials/input_templates/)**.

---

## Documentation

- **[tutorials/TUTORIALS.md](tutorials/TUTORIALS.md)** — **start here**: a hands-on guided tour from setup to structure discovery.
- **[tutorials/INSTALLATION.md](tutorials/INSTALLATION.md)** — environment setup, MACE cache, troubleshooting.
- **[tutorials/CONFIGURATION_GUIDE.md](tutorials/CONFIGURATION_GUIDE.md)** — every config parameter explained.
- **[tutorials/input_templates/](tutorials/input_templates/)** — ready-to-use config files.
- **[tutorials/demo_data/](tutorials/demo_data/)** — 200 DFT single points of cysteine pairs on Au(111), to run `process`, `train` and `generate` without any DFT of your own.
- **[tools/shap_importance.py](tools/shap_importance.py)** — SHAP importances of the trained tree models (tutorial Lesson 10).
- **[examples/structures/](examples/structures/)** — bundled example structures (cysteine on gold) + how to source your own.
- **[FEATURE_DESCRIPTIONS.md](FEATURE_DESCRIPTIONS.md)** — reference of every computed descriptor.

---

## Project layout

```
ML-SAPIE/
├── run_pipeline.py              # Click orchestrator (DFT + ML loop via AiiDA)
├── environment_ml-sapie-env.yml # Conda environment
├── examples/structures/         # Bundled example inputs (gold crystal + cysteine)
├── src/
│   ├── main.py                  # CLI entry point (process/train/generate/outputs/build-db/gui)
│   ├── config.py                # Pydantic config schema + loader
│   ├── input.yaml               # Default configuration
│   ├── pipeline.py              # Per-system feature processing
│   ├── analysis/                # Chemistry, stereochemistry, protonation, descriptors
│   ├── ml/                      # Feature extraction (incl. SOAP), models, training, uncertainty
│   ├── generation/              # Surfaces, adsorbates, Bayesian optimization, discovery
│   ├── io/                      # VASP readers, writers, report generation
│   ├── plotting/                # Plots and output generation
│   └── templates/               # GUI HTML templates
└── tutorials/                   # Guided tour, installation, configuration docs + templates
```

---

## Citation

If you use ML-SAPIE in your research, please cite it. See [CITATION.cff](CITATION.cff) for details.

## License

ML-SAPIE is source-available under the [PolyForm Strict License 1.0.0](LICENSE).

- You may download the source code and use ML-SAPIE free of charge for any
  noncommercial purpose, including academic research and teaching.
- You may not modify the code, build derived works from it, or redistribute it,
  without written permission from the authors.
- Commercial use requires a separate license.

For permission to modify or redistribute the code, or for a commercial license,
please contact the authors.
