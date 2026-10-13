# Feature Descriptions for ML-SAPIE

Comprehensive reference of all machine learning descriptors computed by ML-SAPIE.

## Overview

Features fall into these categories:
- **Structural**: Atomic density, system size, elemental composition
- **Chemical**: Bond distances, coordination numbers, dipole moments
- **Geometric**: Tilt angles, molecular spacing, packing density
- **Local Environment**: SOAP descriptors
- **Energetic**: Total energy, adsorption energy

---

## 1. Structural Features

### `n_atoms`
- Total number of atoms in system
- Correlates with total energy

### `count_ELEMENT` (e.g., `count_Au`, `count_C`, `count_S`)
- Number of atoms of each element
- Automatically generated for all elements

### `volume`
- Volume of simulation box
- Affects system density

---

## 2. Geometric Features

### `mean_tilt_angle`
- Average angle between adsorbate and surface normal
- Range: 0° (upright) to 90° (flat)

### `std_tilt_angle`
- Standard deviation of tilt angles
- Measures ordering of molecular orientations

### `packing_density`
- Number of molecules per unit surface area
- Indicates molecular crowding

---

## 3. Pair Distribution Features

### `ELEMENT1_ELEMENT2_peak_pos`
- Most common distance between atom types
- Example: `C_S_peak_pos` = typical C-S bond length

### `ELEMENT1_ELEMENT2_coord_number`
- Average number of ELEMENT2 neighbors around ELEMENT1
- Essential for chemical coordination

### `ELEMENT1_ELEMENT2_peak_height`
- Height of peak in radial distribution
- Sharp = well-defined, Broad = disorder

---

## 4. Center of Mass (COM) Features

### `mean_com_distance`
- Average distance between molecule centers

### `min_com_distance`
- Closest distance between any two molecules
- Indicates steric clash risk

### `max_com_distance`
- Farthest distance between any two molecules

### `std_com_distance`
- Standard deviation of COM distances
- Low = regular, High = irregular spacing

---

## 5. Dipole Moment Features

### `mean_dipole_x`, `mean_dipole_y`, `mean_dipole_z`
- Average dipole moment vector components
- Captures electrostatic polarization

### `std_dipole_x`, `std_dipole_y`, `std_dipole_z`
- Variation in dipole directions

### `mean_dipole_magnitude`
- Average strength of molecular dipoles

### `std_dipole_magnitude`
- Variation in dipole strengths

---

## 6. Adsorption Site Features

### `n_atop`
- Number of molecules in atop position

### `n_bridge`
- Number of molecules in bridge position

### `n_hollow`
- Number of molecules in hollow position

### `n_other`
- Number in non-standard positions

---

## 7. SOAP (Smooth Overlap of Atomic Positions)

### `soap_i` (i = 1, 2, ..., typically 20-100)
- Local atomic environment fingerprints
- Rotation-invariant descriptors
- Often most predictive feature set
- Captures subtle structural differences

**Advantages:**
- Invariant to rotations and translations
- Captures local chemistry richly
- Excellent for distinguishing similar structures

---

## 8. Energy Features

### `total_energy`
- Total system energy from DFT (eV) (can be from single-point calculation)
- Primary ML target
- Lower = more stable

### `ads_energy` (Adsorption Energy)
- Calculated: E_ads = E_total - E_surface - E_adsorbates
- More negative = stronger binding

### `energy_per_atom`
- Total energy divided by atom count
- Enables fair cross-system comparison

---

## 9. Z-Bounds Constraint Features

### `z_constraint_satisfied`
- Boolean: z-bounds constraints met
- Used for quality control

### `z_violation_magnitude`
- Distance violating z-bounds (0.0 if satisfied)
- Used to penalize infeasible candidates

---

## 10. System Composition Features

### `n_molecules`
- Number of adsorbate molecules

### `surface_to_adsorbate_ratio`
- Ratio of surface to adsorbate atoms

### `has_ad_atom`
- Boolean: special ad-atom present

---

## Units & Normalization

- **Distance**: Ångströms (Å)
- **Energy**: eV (electron volts)
- **Angles**: Degrees (0-180°)
- **Dipole**: Debye (D)

Features standardized (mean=0, std=1) before ML training.
