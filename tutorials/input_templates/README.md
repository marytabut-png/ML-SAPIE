# Input Templates

Ready-to-use ML-SAPIE configuration files. Copy one to the repository root (or anywhere), edit the marked values, and run:

```bash
cp tutorials/input_templates/<template>.yaml my_run.yaml
python -m src.main my_run.yaml <command>
```

| Template | Use it for | Needs DFT data? | Typical command |
|----------|------------|-----------------|-----------------|
| [`database_build.yaml`](database_build.yaml) | Generate a diverse structure database *before* you have any results. **Runs out-of-the-box** against the bundled [`examples/structures/`](../../examples/structures/) (cysteine on Au(111)). | No | `build-db` |
| [`demo_cysteine.yaml`](demo_cysteine.yaml) | Process and train on the **bundled demo data** ([`../demo_data/`](../demo_data/), 200 DFT single points of cysteine pairs on Au(111)). **Runs out of the box.** | No (bundled) | `process` → `train` → `outputs` |
| [`demo_generation.yaml`](demo_generation.yaml) | Propose new structures with the models trained on the demo data. **Runs out of the box** after `demo_cysteine.yaml`. | No (bundled) | `generate` |
| [`analysis_only.yaml`](analysis_only.yaml) | Train models and analyze an existing folder of DFT calculations. ML generation disabled. | Yes | `process` → `train` → `outputs` |
| [`generation.yaml`](generation.yaml) | Full ML workflow: process, train, and generate new stable structures via Bayesian optimization + discovery. | Yes | `full_run` |

> `database_build.yaml` and the two `demo_*` templates run with no DFT of your own. The [guided tour](../TUTORIALS.md) walks through them (Lessons 3, 5, 6 and 7).

Each template is commented. The single most important things to set for your system are:

- `physics.surface_atom_types` — your surface element(s).
- `physics.energetic_references.surface_gas_phase_energy` — clean relaxed slab energy (eV).
- `physics.reference_gas_phase_energies` — isolated gas-phase energy (eV) for each adsorbate formula.
- `io.base_directory` — where your DFT results live (for `process`).

See the [Configuration Guide](../CONFIGURATION_GUIDE.md) for every parameter, and the full reference config at [`src/input.yaml`](../../src/input.yaml).
