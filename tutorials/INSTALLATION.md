# Installation Guide

ML-SAPIE is distributed as a conda environment. This guide covers a standard install, the optional MACE pre-relaxation backend, cluster-specific notes, and common troubleshooting.

---

## 1. Prerequisites

- **conda** (Miniconda or Anaconda). [Miniforge](https://github.com/conda-forge/miniforge) is recommended.
- **Python 3.10** (pinned by the environment file).
- ~5 GB of free disk for the environment and the cached MACE model.
- A C++ runtime new enough to provide `GLIBCXX_3.4.30` (handled by `libstdcxx-ng>=12` in the environment).

> AiiDA + VASP are **only** needed if you use `run_pipeline.py` to orchestrate DFT. The ML-only workflow (`python -m src.main …`) does not require them.

---

## 2. Standard install

From the repository root:

```bash
conda env create -f environment_ml-sapie-env.yml
conda activate ml-sapie-env
```

Verify the install:

```bash
python -c "import ase, dscribe, sklearn, xgboost, catboost, ngboost, skopt; print('core OK')"
python -c "from mace.calculators import mace_mp; print('mace OK')"
```

If both print without error, you're ready.

### Why the environment is pinned

The environment file encodes several hard-won constraints (see the comments at the top of `environment_ml-sapie-env.yml`):

- **`numpy==1.26.4` is pinned** and re-pinned *after* the pip section. MACE/torch try to pull NumPy 2.x, which breaks CatBoost/Numba's ABI. Keep the 1.x ABI everywhere.
- **`matscipy`, `dscribe`, `spglib`, `pymatgen`, `h5py` come from conda-forge**, not pip — their pip builds fail to compile on many systems.
- **CPU-only PyTorch wheels** keep the environment lean (no CUDA packages). If you have a GPU, install the matching CUDA `torch` build instead and set `mace_device: cuda` in your config.
- **`libstdcxx-ng>=12`** supplies the modern C++ runtime that scipy/MACE's compiled extensions need.

---

## 3. Cache the MACE foundation model

ML-SAPIE's recommended pre-relaxation backend is the MACE-MP universal interatomic potential. The model is downloaded on first use, so cache it once on a machine with internet:

```bash
python -c "from mace.calculators import mace_mp; mace_mp(model='small')"
```

On clusters where compute nodes have no internet, run this on the login node first. The model is cached under `~/.cache/mace/` and loaded offline afterwards. To use a specific local model file, set `structure.mace_model` to its path.

If you do not want MACE at all, set `structure.relax_calculator: uff` (fast, but inaccurate for metal–thiolate bonds) or `none` in your config. See the [Configuration Guide](CONFIGURATION_GUIDE.md#geometry-optimization).

---

## 4. Installing on an HPC cluster

The system Anaconda often lives in a read-only path, so create the environment at a writable location using `-p` (a prefix) instead of `-n` (a name):

```bash
module load anaconda-py3      # or your cluster's module
conda env create -f environment_ml-sapie-env.yml -p $HOME/conda-envs/ml-sapie-env
conda activate $HOME/conda-envs/ml-sapie-env
```

Put the environment somewhere persistent with quota (`$HOME` or a project dir), **not** `/scratch`, which is typically wiped between jobs.

Then cache the MACE model on the login node (Section 3) so batch jobs on the compute nodes can load it offline.

---

## 5. Optional: AiiDA for DFT orchestration

`run_pipeline.py` automates the full DFT + ML loop (clean-slab relaxation, supercell creation, VASP submission, result export) through [AiiDA](https://www.aiida.net/). This is intentionally a **separate** environment from the ML-SAPIE generation environment.

Install AiiDA and `aiida-vasp` following the [AiiDA documentation](https://aiida.readthedocs.io/), configure a profile and your VASP code/computer, then pass the AiiDA Python interpreter explicitly:

```bash
python run_pipeline.py --aiida-python-path /path/to/aiida-env/bin/python full_run --supercell 2 2 1
```

---

## 6. Troubleshooting

| Symptom | Cause / Fix |
|---------|-------------|
| `ImportError: ... GLIBCXX_3.4.30 not found` | Old system C++ runtime. Ensure `libstdcxx-ng>=12` is in the env and the env is activated; on clusters, don't mix in `module load gcc` runtimes. |
| CatBoost / Numba crash after install | NumPy got upgraded to 2.x. Run `conda list numpy` — it must be `1.26.4`. Reinstall with `pip install numpy==1.26.4`. |
| `mace_mp` hangs or fails to download on a compute node | No internet on the node. Cache the model on the login node first (Section 3). |
| `XGBoost not available` / `CatBoost not available` warnings | Those optional models silently drop out. Reinstall from conda-forge if you need them; the pipeline runs with whatever survives. |
| `No VASP systems found!` during `process` | `io.base_directory` doesn't contain folders with both `OUTCAR` and `CONTCAR`. Check the path and structure (see [Tutorials](TUTORIALS.md)). |
| `torch-dftd` not found / dispersion disabled | D3 dispersion needs `torch-dftd`. The run falls back gracefully; install it or set `mace_dispersion: false`. |

---

## Next steps

- [Configuration Guide](CONFIGURATION_GUIDE.md) — understand every parameter.
- [Tutorials](TUTORIALS.md) — run your first end-to-end analysis.
