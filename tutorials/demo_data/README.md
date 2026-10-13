# Demo data

200 single-point DFT calculations of two cysteine molecules on a p(4×4) Au(111) slab,
drawn at random (seed 42) from the 7,179 structures of the ML-SAPIE benchmark. They
let you run `process`, `train` and `generate` without any DFT calculation of your own
(see [TUTORIALS.md](../TUTORIALS.md), Lessons 5 to 7).

```
demo_data/
├── dft/
│   └── system_<id>/
│       ├── CONTCAR     # structure (VASP format)
│       └── OUTCAR      # minimal: final energy and dipole moment only
└── reference_energies.json
```

**Calculations.** VASP, PBE with Grimme's D3 dispersion correction (zero damping),
plane-wave cutoff of 450 eV, 3×3×1 k-point mesh, dipole correction along the surface
normal. The structures are unrelaxed configurations generated with SuSMoST, as in the
benchmark.

**Minimal OUTCARs.** A full OUTCAR is several megabytes. ML-SAPIE only reads the final
energy block (`energy(sigma->0)`) and the dipole moment (`dipolmoment`), so each file
keeps just these lines, with the values of the original calculation.

**reference_energies.json** gives, for each system, the total energy and the adsorption
energy per cell obtained in the benchmark. After `process`, your values should match
them exactly (Lesson 5 shows how to check).
