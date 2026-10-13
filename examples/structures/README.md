# Example Structures

Ready-to-use input structures so you can run the [guided tutorial](../../tutorials/TUTORIALS.md) — in particular `build-db` — without hunting for files first. The worked example throughout the docs is **cysteine on gold (Au)**, a classic, heavily studied surface-adsorbate system.

| File | What it is | Used as |
|------|-----------|---------|
| `Au_bulk.cif` | Face-centred-cubic (fcc) gold, conventional cubic cell, lattice parameter a = 4.078 Å (4 atoms). | The **surface** (`database_generator.surface_file`, with `surface_type: bulk`). ML-SAPIE slices a slab from it — e.g. Au(111) for Miller index `[1, 1, 1]`. |
| `cysteine.xyz` | A single L-cysteine molecule, C₃H₇NO₂S (14 atoms). | The **adsorbate** (`database_generator.adsorbates[].file`). It anchors to the surface through its sulfur (S) atom. |

Both are read with `ase.io.read`, so any ASE-supported format works if you swap in your own.

---

## Provenance

- **`Au_bulk.cif`** — fcc gold (space group Fm‑3m, #225; AFLOW prototype `A_cF4_225_a`), a = 4.078 Å (close to the experimental value). Generated reproducibly with ASE:
  ```python
  import ase.build, ase.io
  ase.io.write("Au_bulk.cif", ase.build.bulk("Au", "fcc", a=4.078, cubic=True))
  ```
- **`cysteine.xyz`** — L-cysteine, [PubChem CID 5862](https://pubchem.ncbi.nlm.nih.gov/compound/5862). 3D geometry generated from the SMILES `N[C@@H](CS)C(=O)O` and relaxed with the MMFF force field (RDKit). It is a starting geometry for structure generation, **not** a DFT-optimized minimum.

---

## Getting your own structures

You are not limited to these files. To study a different system, supply your own surface and molecule.

### Crystals / surfaces — AFLOW
The [AFLOW database](https://aflowlib.org/search/) holds hundreds of thousands of crystal structures.

1. Go to <https://aflowlib.org/search/> and search for your material (e.g. `Au`, `Pt`, `Cu`, or a compound).
2. Open an entry and download its structure file (CIF or POSCAR).
3. Point `database_generator.surface_file` at it and set `surface_type: bulk` (ML-SAPIE will cut the slab) or `surface_type: slab` if the file is already a slab.

For simple metals you can also just generate the bulk with the ASE one-liner above.

### Molecules — PubChem
For organic adsorbates, [PubChem](https://pubchem.ncbi.nlm.nih.gov/) is the easiest source.

1. Search for your molecule and open its page (cysteine is CID 5862).
2. Under **Structure → 3D Conformer**, download the `SDF` (3D).
3. Convert it to `.xyz` with ASE (`ase.io.read("x.sdf")` → `ase.io.write("x.xyz", ...)`) or Open Babel (`obabel x.sdf -O x.xyz`).
4. Point an entry in `database_generator.adsorbates` at the `.xyz` file.

> Tip: visualize any structure before using it with `ase gui examples/structures/cysteine.xyz`.
