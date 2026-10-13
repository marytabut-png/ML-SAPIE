# A Guided Tour of ML-SAPIE

This is a hands-on walkthrough that takes you from a fresh checkout to discovering new surface–adsorbate structures. You don't need to know the codebase — each lesson tells you exactly **what you'll do**, the **command to run**, **what you'll see**, **what it means**, and **what to do if it breaks**.

The running example throughout is **cysteine on a gold (111) surface** — a classic, well-studied system. The repository ships the example structures you need, so **Lesson 3 runs on your machine right now**, with no extra downloads.

> **New here? Just want a quick win?** Do Lessons 0 → 3 to build trial structures, then Lessons 5 → 7 to process, train and generate on the **bundled demo data** (200 real DFT single points, in [`demo_data/`](demo_data/)). No DFT run is needed to follow the whole tour.

---

## Lesson 0 — The big picture (read this first)

ML-SAPIE is a loop. It learns from quantum-chemistry (DFT) calculations and proposes new structures that are likely to be stable, which you then verify with more DFT.

```
                          ┌─────────────────────────────────────────────┐
                          │                                             │
   build-db   ──▶  [ YOU run DFT (VASP) ]  ──▶  process  ──▶  train  ──▶  generate  ──▶  outputs
  (make trial           (compute energies        (extract     (learn     (propose NEW    (plots &
   structures)           of each structure)       features)    models)    structures)     reports)
                                                                              │
                                                                              └──▶ feed the new
                                                                                   structures back
                                                                                   into DFT…
```

Two things to internalize now:

1. **`build-db` needs no DFT.** It just arranges molecules on a surface to give you trial structures. You can run it today.
2. **`process`, `train`, and `generate` need DFT results** — folders of VASP `OUTCAR` + `CONTCAR` files. ML-SAPIE does **not** run DFT for you; that happens in the gap shown above. For this tour, the bundled [`demo_data/`](demo_data/) provides them. Lesson 4 explains what you need for your own system.

Every command has the same shape, run **from the repository root**:

```bash
python -m src.main <config.yaml> <command>
```

---

## Lesson 1 — Set up and sanity-check

**What you'll do:** activate the environment and confirm the tools import.

```bash
conda activate ml-sapie-env
python -c "import ase, dscribe, sklearn, xgboost, catboost; print('core OK')"
python -c "from mace.calculators import mace_mp; print('mace OK')"
```

**What you'll see:** `core OK` and `mace OK`.

**What it means:** you're ready. Make sure your shell is in the repository root (the folder containing `src/` and `examples/`) — every command below assumes that.

**If it breaks:** you haven't installed the environment yet, or it isn't activated. See [INSTALLATION.md](INSTALLATION.md), especially §6 (troubleshooting). A missing `mace` only matters from Lesson 3 onward.

---

## Lesson 2 — Understand your two inputs

**What you'll do:** look at the structures you'll build on.

ML-SAPIE places an **adsorbate molecule** onto a **surface**. The repo gives you both, under [`examples/structures/`](../examples/structures/):

| File | What it is |
|------|-----------|
| `Au_bulk.cif` | Face-centred-cubic gold crystal (the surface comes from slicing this). |
| `cysteine.xyz` | A single cysteine molecule (C₃H₇NO₂S) — the adsorbate. |

Take a peek (optional, needs a display):

```bash
ase gui examples/structures/cysteine.xyz
ase gui examples/structures/Au_bulk.cif
```

**What it means:** the surface is built from a *bulk* crystal — ML-SAPIE cuts a slab along a chosen face (here Au(111)). The molecule will anchor to that slab through its sulfur atom.

**Using your own system later:** any ASE-readable file works. Get crystals from [AFLOW](https://aflowlib.org/search/) and molecules from [PubChem](https://pubchem.ncbi.nlm.nih.gov/) — step-by-step instructions are in [`examples/structures/README.md`](../examples/structures/README.md).

---

## Lesson 3 — Generate your first structure database (`build-db`)

This is the lesson that runs **right now**, end to end.

**What you'll do:** create trial structures of cysteine on Au(111).

```bash
# Copy the ready-made config to the repo root and run it
cp tutorials/input_templates/database_build.yaml my_build.yaml
python -m src.main my_build.yaml build-db
```

The config already points at the bundled example files and asks for 20 structures, each with 2 cysteine molecules on an Au(111) slab.

**What you'll see** (abbreviated log):

```
Generating slabs for Miller indices [1, 1, 1] using Pymatgen.
Identified 1 distinct termination(s).
Processed and standardized slab: 111_Term1
Adsorbate pools prepared. Found 1 unique adsorbate templates.
Generating 111_Term1 Systems: 100%|██████████| 20/20
  - 20 systems generated with 2 molecules.
      * 20 systems: cysteine x2
```

and a new folder tree:

```
outputs/generated_database/
└── 111_Term1/              # the Au(111) termination
    ├── system_1/POSCAR     # one trial structure (VASP POSCAR format)
    ├── system_2/POSCAR
    └── ... (system_20)
```

Inspect one structure:

```bash
ase gui outputs/generated_database/111_Term1/system_1/POSCAR
```

You'll see a gold slab with two cysteine molecules sitting on top — roughly 92 atoms (64 gold + 2×14).

**What it means:** you have a *database* of candidate geometries. They are physically reasonable placements, but their energies are **unknown** — that's what DFT is for (next lesson). These `POSCAR` files are exactly what you'd submit to VASP.

**If it breaks:**
- `'database_generator' is not enabled` → you edited the wrong file; use the template as-is (it sets `enable: true`).
- A surface/adsorbate file "not found" → run from the repo root so `examples/structures/...` resolves.
- Want more/fewer structures? Change `n_systems_to_generate` in `my_build.yaml`. Want a different surface face? Change `structure.surface_miller_index`.

---

## Lesson 4 — The DFT step (happens *outside* ML-SAPIE)

> ML-SAPIE does not run DFT. For your own system you compute the energies with a DFT code (this project targets **VASP**). To follow the tour right away, skip to Lesson 5: the demo data already contain the DFT results.

**What you do for your own system:**

1. Run a single-point calculation or a geometry optimization on each `POSCAR` from Lesson 3. VASP writes an `OUTCAR` (energies) and a `CONTCAR` (final geometry) in each folder.
2. Compute, once, the **reference energies**:
   - the relaxed **clean slab**,
   - each **adsorbate formula** that can appear on the surface, in the gas phase (for cysteine: the neutral molecule C3H7NO2S and the thiolate C3H6NO2S),
   - the **hydrogen reservoir**, usually half the energy of H₂.
3. Put them in the config:

   ```yaml
   physics:
     surface_atom_types: [Au]
     energetic_references:
       surface_gas_phase_energy: -227.00484     # clean slab (eV)
     reference_gas_phase_energies:
       C3H7NO2S: -79.075124                      # neutral cysteine (eV)
       C3H6NO2S: -75.693615                      # thiolate (eV)
     reactive_states:
       reservoir_chemical_potentials:
         H: -3.3831509                           # 1/2 E(H2) (eV)
       state_stoichiometries:                    # H exchanged with the reservoir
         C3H7NO2S: {H: 0.0}
         C3H6NO2S: {H: 1.0}
         C3H8NO2S: {H: -1.0}
   ```

**What it means:** ML-SAPIE computes the adsorption energy **per cell**

```
E_ads = E_total − E_surface − Σ E_ref(fragment) ± n_H μ_H
```

summed over the molecules found on the surface, with `+μ_H` for each hydrogen a fragment has lost with respect to its reference and `−μ_H` for each hydrogen it has gained. More negative means more strongly bound. Divide by the number of molecules for a value per molecule. [FEATURE_DESCRIPTIONS.md](../FEATURE_DESCRIPTIONS.md) lists everything else computed from each structure.

---

## Lesson 5 — Extract descriptors from DFT results (`process`)

**What you'll do:** turn the demo DFT results into descriptors.

The demo data are 200 single-point calculations of cysteine pairs on Au(111), drawn at random from the 7,179 structures of the ML-SAPIE benchmark. ML-SAPIE finds systems by looking for folders that contain **both** an `OUTCAR` and a `CONTCAR`:

```
tutorials/demo_data/
├── dft/
│   ├── system_1010/
│   │   ├── CONTCAR        # the structure
│   │   └── OUTCAR         # minimal: only the energy and dipole lines ML-SAPIE reads
│   └── ... (200 folders)
└── reference_energies.json  # the adsorption energies obtained in the benchmark
```

Run:

```bash
python -m src.main tutorials/input_templates/demo_cysteine.yaml process
```

**What you'll see:** "Discovered 200 VASP systems", a progress log, and finally

```
outputs_demo/ml_analysis/processed_data.pkl
```

It takes about a minute on a laptop.

**Check it worked:** compare your adsorption energies with those of the benchmark. They should agree exactly.

```bash
python - <<'EOF'
import json, pickle
ref = json.load(open("tutorials/demo_data/reference_energies.json"))
res = pickle.load(open("outputs_demo/ml_analysis/processed_data.pkl", "rb"))
diff = max(abs(r["adsorption_energies"][0][0] - ref[r["name"]]["adsorption_energy_per_cell"]) for r in res)
print(f"{len(res)} systems, largest difference {diff:.2e} eV")
EOF
```

**What it means:** every structure has been split into surface and molecules, its adsorption energy computed as in Lesson 4, and its descriptors (SOAP, radial distribution functions, dipole statistics, tilt angles, binding sites) stored in `processed_data.pkl`.

**With your own data:** copy `analysis_only.yaml`, set `io.base_directory` to your folder of DFT results and fill in the `physics` block of Lesson 4.

**If it breaks:**
- `No VASP systems found!` → run from the repository root, or check that `io.base_directory` holds folders with *both* `OUTCAR` and `CONTCAR`.
- Systems are skipped → their energy falls outside `physics.energy_validation`, or a fragment formula has no entry in `reference_gas_phase_energies`.

---

## Lesson 6 — Train the models (`train`)

**What you'll do:** fit random forest, XGBoost and CatBoost to the total and adsorption energies.

```bash
python -m src.main tutorials/input_templates/demo_cysteine.yaml train
```

**What you'll see** under `outputs_demo/`:

```
ml_analysis/
├── features_data.pkl                  # standardized descriptors (used by 'generate')
├── models/trained_ml_models.pkl       # the trained models
├── total_energy_performance.csv       # R², MAE and cross-validation per model
├── adsorption_energy_performance.csv
├── individual/                        # parity plots per model and target
└── feature_importance/                # built-in importances of each model
classified_systems/                    # structures selected for relaxation (Lesson 9)
similarity_heatmaps/                   # cosine similarity between structures
```

Open the two `*_performance.csv` files. Each row is a model (`rf`, `xgb`, `cb`) or their mean (`ensemble`), with the test R² (closer to 1 is better), the test MAE in eV per cell (lower is better) and the cross-validation mean and spread.

**What it means:** with 200 structures the models are less accurate than in the paper, which used 7,179, but the workflow is the same. Two things are worth noticing:
- The total energy has a much higher R² than the adsorption energy, but a similar MAE. Total energies vary mainly with composition (here the number of hydrogens), which inflates R² without making the model more accurate.
- Each prediction also carries an uncertainty: the spread of the three models, rescaled on the test set and enlarged for structures far from the training data. `generate` uses it to flag unreliable candidates.

**If it breaks:**
- Fewer than 10 valid systems → `process` did not compute enough energies (Lesson 5).
- A model is reported as unavailable → it is skipped and training continues. Reinstall it (INSTALLATION.md) if you want it.

---

## Lesson 7 — Propose new structures (`generate`)

**What you'll do:** let the models propose new placements of two cysteines on Au(111), refine them and rank them.

```bash
python -m src.main tutorials/input_templates/demo_generation.yaml generate
```

`demo_generation.yaml` reads the models trained in Lesson 6 from `outputs_demo/`. It runs Bayesian optimization of the 12 placement parameters (position, height and orientation of each molecule), refines each proposal with a short MACE-MP-0 relaxation, and scores it with the models.

> MACE refinement on a CPU can take some time. For a first, faster try, set `structure.relax_calculator: uff` in the config. UFF does not describe the Au–S bond, so the geometries are rougher.

**What you'll see** under `outputs_demo/ml_analysis/generated_structures/`:

```
candidate_*.vasp                 # proposed structures, ready for DFT (POSCAR format)
candidates_summary.csv           # one row per candidate
geometry_validation_report.csv   # clashes and other geometric checks
ENERGY_EXPLANATION.md            # how to read the predicted energies
```

`candidates_summary.csv` gives, for each candidate, its formula, protonation labels, predicted total energy, predicted adsorption energy **per cell** with its uncertainty, and whether the geometry passed validation.

**What it means:** the predicted energies are useful to propose and filter candidates, not as final values. The models were trained on single points of unrelaxed structures, so they predict relaxed energies only roughly. Treat a very negative prediction with a large uncertainty as a guess. The `.vasp` files are your next DFT inputs: relax them, add the results to your data, and run `process` and `train` again. That closes the loop of Lesson 0.

> **Before submitting to VASP:** ML-SAPIE writes the species of each candidate in the order they appear in the structure (for example `Au C S H N O` or `Au C O H N S`). Always build the `POTCAR` from line 6 of each `POSCAR`. A `POTCAR` in the wrong order silently swaps elements with the same number of valence electrons, such as O and S.

**If it breaks:**
- `Trained models not found` or `Features data not found` → run Lessons 5 and 6 first, with the same `output_directory`.
- Molecules float above the surface or sulfur is not bonded → use `relax_calculator: mace` and cache the MACE model once (INSTALLATION.md §3).

---

## Lesson 8 — Read the chemical labels

**What you'll do:** see how ML-SAPIE labels protonation and chirality from the geometry.

At the start of `generate` (Lesson 7), ML-SAPIE lists the distinct molecules found in your structures, one line per fragment, for example:

```
Fragment: C3H6NO2S        | Enantiomer: L      | Protonation: COOH.NH3+       | Mean E_ads (train): ...
```

- **Protonation** is read from the geometry by counting the hydrogens bonded to each oxygen, nitrogen and sulfur atom. It is never copied from the input, because protons move during relaxation.
- **Enantiomer** comes from the Cahn–Ingold–Prelog rules (RDKit) applied to the three-dimensional structure and is mapped to L or D. For a pair of molecules it gives LL, DD or DL.

The protonation labels of each proposed candidate also appear in the `protonation` column of `candidates_summary.csv`.

**Why it matters:** when you relax many structures, these labels let you group them by protonation state and by chirality without inspecting them one by one.

---

## Lesson 9 — Choose which structures to relax

**What you'll do:** use the similarity analysis of Lesson 6 to pick a diverse subset for DFT relaxation.

`train` compares all structures through the cosine similarity of their descriptors and writes, in `outputs_demo/classified_systems/`:

```
most_similar_systems.txt       # structures with a very close neighbour
middle_similarity_systems.txt  # typical structures
most_different_systems.txt     # outliers, the most unusual configurations
classification_summary.txt
```

Each group is a pool of `ml.similarity.pool_percentage` (15 %) of the structures, from which `selection_percentage_from_pool` (5 %) are drawn. Relaxing a few structures from each group covers the database far better than picking at random.

---

## Lesson 10 — Interpret the models with SHAP

**What you'll do:** find which descriptors drive the predictions.

```bash
python tools/shap_importance.py outputs_demo/ml_analysis
```

This computes, for every feature, its mean absolute SHAP value over the test structures, for each tree model and both targets, and writes

```
outputs_demo/ml_analysis/shap_importances.csv     # target, model, feature_name, importance
outputs_demo/ml_analysis/shap_concentration.csv   # share carried by the top 1, 5, 20, 100 features
```

Sort `shap_importances.csv` by importance for one target and model. Feature names tell you the descriptor type: `soap_N_Au_n0_n3_l1` is a SOAP component coupling nitrogen and gold, `C_O_coord_number` a coordination number from the radial distribution functions (see [FEATURE_DESCRIPTIONS.md](../FEATURE_DESCRIPTIONS.md)).

**What to look for:** for the total energy, composition features (atom counts) dominate. For the adsorption energy, the important features describe the region where the molecules meet the surface, and the importance is spread over many of them.

---

## Lesson 11 — Make training faster (feature reduction)

The descriptor has thousands of components (8,324 for the cysteine pair). To train faster, keep only the most informative ones:

```yaml
ml:
  feature_reduction:
    enable: true
    method: selectkbest     # univariate F-test against both targets
    n_components: 1000      # number of features kept
```

Use a different `io.output_directory` so you keep the full-descriptor results, then run `train` again and compare the `*_performance.csv` files. In the paper, keeping 1,000 features made training about seven times faster at a small cost in accuracy. `tools/shap_importance.py` needs the full descriptor, so run it on a model trained without reduction.

---

## Lesson 12 — See everything (`outputs` and `gui`)

```bash
python -m src.main tutorials/input_templates/demo_cysteine.yaml outputs   # plots and report
python -m src.main tutorials/input_templates/demo_cysteine.yaml gui       # local dashboard
```

`outputs` rebuilds the parity plots, feature importance plots, correlation plots and an analysis report from the saved checkpoints. `gui` starts a local web server: open **http://localhost:5001** to browse them. Stop it with `Ctrl-C`.

---

## The loop, and where to go next

```
build-db → DFT → process → train → generate → DFT → …
```

- **Your own system:** start from `analysis_only.yaml` or `generation.yaml`, set the paths and the `physics` block (Lesson 4).
- **Everything in one command:** `python -m src.main my_run.yaml full_run` chains `process → train → generate → outputs`.
- **Every parameter:** [CONFIGURATION_GUIDE.md](CONFIGURATION_GUIDE.md).
- **Descriptors:** [FEATURE_DESCRIPTIONS.md](../FEATURE_DESCRIPTIONS.md).
- **Protonation states:** enable `physics.reactive_states` to enumerate protonated and deprotonated adsorbates when building structures.
- **Automating DFT:** with [AiiDA](https://www.aiida.net/), `run_pipeline.py` links VASP submission to the ML stages ([INSTALLATION.md §5](INSTALLATION.md#5-optional-aiida-for-dft-orchestration)).
