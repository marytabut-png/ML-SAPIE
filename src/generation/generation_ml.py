# src/generation/generation_ml.py

import logging
import random
import numpy as np
import pickle
from ase.geometry import find_mic # Corrected import for find_mic
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from .surface import create_surface, extract_clean_surface, _get_surface_top_layer_atoms, get_surface_top_z_coordinate
from .adsorbate import AbsorbateBuilder
from ..analysis.chemistry import elements_to_formula, same_formula, get_covalent_bond_cutoff
from ase.data import covalent_radii, atomic_numbers, vdw_radii # Import vdw_radii here
from ase import Atom, Atoms
from typing import Dict, Any, List, Optional, Tuple, Union # Added for type hinting
from sklearn.preprocessing import StandardScaler # Added for type hinting
from sklearn.decomposition import PCA # Added for type hinting
from ..config import Config, MLConfig, MLAdsorbateConfig # Corrected Config and MLConfig imports

# Import the new function for feature extraction from generated structures
from ..ml.generation_features import extract_structural_features_from_MLgenerated_structure
from ..io.vasp import read_contcar

# Import geometry validator
from .geometry_validator import GeometryValidator

# For Bayesian Optimization
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args

# Import geometry optimizer for all 3 levels of improvement
from .geometry_optimizer import GeometryOptimizer

logger = logging.getLogger(__name__)


def _get_vdw_radius(element: str) -> float:
    """Returns van der Waals radius in angstroms for a given element symbol."""
    return vdw_radii[atomic_numbers[element]]

def is_collision(current_structure: Atoms, mol_atoms: Atoms, overlap_threshold: float) -> bool:
    """
    Checks for atomic collisions between a newly placed molecule and an
    existing structure, considering periodic boundary conditions.
    """
    if not current_structure or len(current_structure) == 0: # No existing atoms to collide with
        return False

    cell = current_structure.get_cell()
    
    mol_pos = mol_atoms.get_positions()
    mol_syms = mol_atoms.get_chemical_symbols()
    other_pos = current_structure.get_positions()
    other_syms = current_structure.get_chemical_symbols()

    for i, sym1 in enumerate(mol_syms):
        r1 = _get_vdw_radius(sym1)
        for j, sym2 in enumerate(other_syms):
            r2 = _get_vdw_radius(sym2)
            
            min_allowed_dist = (r1 + r2) * overlap_threshold
            
            diff_vector = mol_pos[i] - other_pos[j]
            mic_vector, _ = find_mic(diff_vector, cell)

            if np.linalg.norm(mic_vector) < min_allowed_dist:
                return True
    return False

def create_structure_from_params(base_surface: Atoms, adsorbate_conformation: Atoms, x_rel: float, y_rel: float, z_abs: float, rot_phi: float, rot_theta: float, rot_psi: float, overlap_threshold: float, apply_optimization: bool = True, structure_config: Optional[Any] = None, ml_config: Optional[Any] = None, anchor_element: Optional[List[str]] = None) -> Optional[Atoms]:
    """
    Creates a single adsorbate-surface structure with optional multi-level geometry optimization.
    
    Parameters
    ----------
    base_surface : Atoms
        The surface structure
    adsorbate_conformation : Atoms
        The adsorbate molecule conformation
    x_rel, y_rel, z_abs : float
        Placement parameters (relative XY, absolute Z offset)
    rot_phi, rot_theta, rot_psi : float
        Euler rotation angles (Z-Y-Z convention)
    overlap_threshold : float
        Van der Waals overlap factor for collision detection
    apply_optimization : bool
        Whether to apply 3-level geometry optimization (default: True)
    structure_config : Optional[StructureConfig]
        Configuration object with geometry optimization parameters
    ml_config : Optional[MLConfig]
        ML configuration with bayesian_optimization.dimensions containing z_min/z_max
    anchor_element : Optional[List[str]]
        Anchor element symbols (e.g., ['S']). If provided, z_abs will position the
        lowest anchor atom at the specified height. If None, uses minimum atom height.
        
    Returns
    -------
    Optional[Atoms]
        Complete structure or None if placement/optimization fails
    """
    surface = base_surface.copy()
    mol = adsorbate_conformation.copy()

    cell_x = surface.get_cell()[0, 0]
    cell_y = surface.get_cell()[1, 1]
    
    target_x = x_rel * cell_x
    target_y = y_rel * cell_y
    
    mol.center()
    mol.translate([target_x - mol.get_center_of_mass()[0], target_y - mol.get_center_of_mass()[1], 0])

    mol.rotate(rot_phi, 'z', center='COM')
    mol.rotate(rot_theta, 'y', center='COM')
    mol.rotate(rot_psi, 'z', center='COM')

    surface_max_z = np.max(surface.positions[:, 2]) if len(surface) > 0 else 0
    
    mol_symbols = mol.get_chemical_symbols()
    
    # Use anchor atom (S) as the z reference — always.
    # If non-anchor heavy atoms end up below S after rotation the molecule is
    # oriented "upside-down" (organic end toward surface, S away from it).
    # Return None in that case so BO avoids the offending rotation parameters.
    # H atoms are excluded from this check: they can legitimately sit at low z
    # when the side chain is tilted.
    if anchor_element and len(anchor_element) > 0:
        anchor_indices = [i for i, sym in enumerate(mol_symbols) if sym in anchor_element]
        if anchor_indices:
            anchor_idx = min(anchor_indices, key=lambda i: mol.positions[i, 2])
            ref_z = mol.positions[anchor_idx, 2]

            # Reject upside-down orientations before doing any translation
            anchor_min_z = np.min(mol.positions[np.array(anchor_indices), 2])
            non_anch_heavy_z = [mol.positions[j, 2] for j, sym in enumerate(mol_symbols)
                                 if sym not in anchor_element and sym != 'H']
            if non_anch_heavy_z and min(non_anch_heavy_z) < anchor_min_z - 0.05:
                logger.debug(
                    f"Placement rejected: non-anchor heavy atom z={min(non_anch_heavy_z):.3f} Å "
                    f"is > 0.05 Å below anchor {anchor_element} z={anchor_min_z:.3f} Å (upside-down orientation)"
                )
                return None
        else:
            ref_z = np.min(mol.positions[:, 2])
    else:
        ref_z = np.min(mol.positions[:, 2])
    
    z_shift = (surface_max_z + z_abs) - ref_z
    mol.translate([0, 0, z_shift])

    combined_structure = surface.copy()
    combined_structure.extend(mol)
    
    # CRITICAL: Validate that ALL molecule atoms are ABOVE surface layer
    # AND verify that anchor atoms (if specified) are the closest to surface
    mol_positions = combined_structure.positions[len(surface):]
    mol_min_z = np.min(mol_positions[:, 2]) if len(mol_positions) > 0 else surface_max_z
    min_distance_above_surface = mol_min_z - surface_max_z
    
    if min_distance_above_surface < 0.3:  # Molecules should be >0.3Å above surface
        logger.debug(f"Placement created molecules too close to surface: distance={min_distance_above_surface:.3f}Å (need ≥0.3Å)")
        # Adjust z_abs upward to place molecules higher
        min_height_adjustment = 0.3 - min_distance_above_surface + 0.1  # +0.1Å safety margin
        new_z_abs = z_abs + min_height_adjustment
        z_shift_corrected = (surface_max_z + new_z_abs) - ref_z
        mol_original_z = mol.positions[:, 2].copy()
        mol.translate([0, 0, z_shift_corrected - z_shift])
        
        # Recalculate combined structure
        combined_structure = surface.copy()
        combined_structure.extend(mol)
        mol_min_z = np.min(combined_structure.positions[len(surface):, 2]) if len(combined_structure) > len(surface) else surface_max_z
        logger.debug(f"Adjusted z_abs from {z_abs:.3f} to {new_z_abs:.3f}, new distance: {mol_min_z - surface_max_z:.3f}Å")
    
    # NOTE: Non-anchor atoms CAN be below anchor atoms - this is acceptable geometry
    # As long as actual molecular bonds (S-C, etc.) remain valid, molecule structure is preserved
    # The z-bounds constraint will ensure anchor atoms stay in [z_min, z_max] range

    # IMPROVED: Apply 3-level geometry optimization if enabled
    if apply_optimization:
        try:
            # Use config parameters if available, else defaults
            # Use getattr() with defaults to handle missing attributes gracefully
            use_uff = getattr(structure_config, 'use_uff_calculator', True) if structure_config else True
            relax_calculator = getattr(structure_config, 'relax_calculator', None) if structure_config else None
            mace_model = getattr(structure_config, 'mace_model', 'small') if structure_config else 'small'
            mace_device = getattr(structure_config, 'mace_device', 'cpu') if structure_config else 'cpu'
            mace_dispersion = getattr(structure_config, 'mace_dispersion', True) if structure_config else True
            fmax_relax = getattr(structure_config, 'geometry_relax_fmax', 0.1) if structure_config else 0.1
            max_relax_steps = getattr(structure_config, 'geometry_relax_max_steps', 50) if structure_config else 50
            z_range = getattr(structure_config, 'height_optimization_z_range', 0.5) if structure_config else 0.5
            n_samples = getattr(structure_config, 'height_optimization_n_samples', 5) if structure_config else 5
            
            # CRITICAL: Extract z-bounds constraint parameters for anchor atom placement
            clamp_anchor_z = getattr(structure_config, 'clamp_anchor_z', True) if structure_config else True
            freeze_anchor_z = getattr(structure_config, 'freeze_anchor_z', False) if structure_config else False
            
            # Get z_min/z_max from ML config (bayesian_optimization.dimensions) if available
            if ml_config and hasattr(ml_config, 'bayesian_optimization') and hasattr(ml_config.bayesian_optimization, 'dimensions'):
                z_min = ml_config.bayesian_optimization.dimensions.z_min
                z_max = ml_config.bayesian_optimization.dimensions.z_max
            else:
                z_min = getattr(structure_config, 'z_min_constraint', 2.0) if structure_config else 2.0
                z_max = getattr(structure_config, 'z_max_constraint', 6.0) if structure_config else 6.0
            
            logger.debug(f"[LEVEL 2] Z-bounds constraint parameters: clamp={clamp_anchor_z}, freeze={freeze_anchor_z}, z_range=[{z_min}, {z_max}] Å")
            
            optimizer = GeometryOptimizer(
                use_uff=use_uff, fmax_relax=fmax_relax, max_relax_steps=max_relax_steps,
                calculator=relax_calculator, mace_model=mace_model,
                mace_device=mace_device, mace_dispersion=mace_dispersion,
            )
            
            # LEVEL 1: Optimize height for minimum energy
            if structure_config is None or getattr(structure_config, 'apply_height_optimization', True):
                logger.debug("Applying LEVEL 1: Height Optimization...")
                optimal_z_abs, _ = optimizer.optimize_height(surface, mol, z_abs, z_range=z_range, n_samples=n_samples)
                
                # Recalculate structure with optimal height
                if abs(optimal_z_abs - z_abs) > 0.01:
                    mol_optimized = adsorbate_conformation.copy()
                    mol_optimized.center()
                    mol_optimized.translate([target_x - mol_optimized.get_center_of_mass()[0], target_y - mol_optimized.get_center_of_mass()[1], 0])
                    
                    mol_optimized.rotate(rot_phi, 'z', center='COM')
                    mol_optimized.rotate(rot_theta, 'y', center='COM')
                    mol_optimized.rotate(rot_psi, 'z', center='COM')
                    
                    # Use anchor atom if specified, otherwise use minimum atom
                    if anchor_element and len(anchor_element) > 0:
                        mol_symbols = mol_optimized.get_chemical_symbols()
                        anchor_indices = [i for i, sym in enumerate(mol_symbols) if sym in anchor_element]
                        if anchor_indices:
                            anchor_idx = min(anchor_indices, key=lambda i: mol_optimized.positions[i, 2])
                            ref_z_opt = mol_optimized.positions[anchor_idx, 2]
                        else:
                            ref_z_opt = np.min(mol_optimized.positions[:, 2])
                    else:
                        ref_z_opt = np.min(mol_optimized.positions[:, 2])
                    
                    z_shift_opt = (surface_max_z + optimal_z_abs) - ref_z_opt
                    mol_optimized.translate([0, 0, z_shift_opt])
                    mol = mol_optimized
                    
                    combined_structure = surface.copy()
                    combined_structure.extend(mol)
            
            # LEVEL 2: Light geometry relaxation
            if structure_config is None or getattr(structure_config, 'apply_geometry_relaxation', True):
                logger.debug("Applying LEVEL 2: Geometry Relaxation...")
                relaxed_structure = optimizer.relax_geometry(
                    surface, mol, freeze_surface=True,
                    clamp_anchor_z=clamp_anchor_z, freeze_anchor_z=freeze_anchor_z,
                    z_min=z_min, z_max=z_max
                )
                if relaxed_structure is not None:
                    combined_structure = relaxed_structure
            
            # LEVEL 3: Validate and score inter-molecular interactions
            if structure_config is None or getattr(structure_config, 'apply_interaction_scoring', True):
                logger.debug("Applying LEVEL 3: Inter-molecular Interaction Validation...")
                int_score = optimizer.score_intermolecular_interactions(combined_structure, n_molecules=1)
                logger.debug(f"Structure interaction score: {int_score:.4f}")
            
            # NOTE: Do NOT check collision with surface after optimization
            # Geometry optimization is designed to find minimum energy configurations
            # Some overlap with surface is normal and expected for adsorbed molecules
            # Inter-molecule collisions will be checked during reconstruction phase
            
            logger.debug("Geometry optimization (all 3 levels) completed successfully")
            
        except Exception as e:
            logger.warning(f"Geometry optimization failed ({e}). Using unoptimized structure.")
            pass
    
    # CRITICAL: Apply z-bounds constraint ALWAYS, regardless of apply_optimization setting
    # This ensures anchor atoms stay within configured z_min/z_max range (essential placement constraint)
    # Note: It's OK if non-anchor atoms are below anchor atoms or interact with surface,
    # as long as actual molecular bonds (S-C, etc.) remain valid
    if 'combined_structure' in locals() and combined_structure is not None:
        try:
            # Extract z-bounds parameters if not already extracted
            if 'clamp_anchor_z' not in locals():
                clamp_anchor_z = getattr(structure_config, 'clamp_anchor_z', True) if structure_config else True
                freeze_anchor_z = getattr(structure_config, 'freeze_anchor_z', False) if structure_config else False
                
                if ml_config and hasattr(ml_config, 'bayesian_optimization') and hasattr(ml_config.bayesian_optimization, 'dimensions'):
                    z_min = ml_config.bayesian_optimization.dimensions.z_min
                    z_max = ml_config.bayesian_optimization.dimensions.z_max
                else:
                    z_min = getattr(structure_config, 'z_min_constraint', 2.0) if structure_config else 2.0
                    z_max = getattr(structure_config, 'z_max_constraint', 6.0) if structure_config else 6.0
            
            logger.debug(f"[Z-BOUNDS POST-PROCESSING] clamp={clamp_anchor_z}, anchor_element={anchor_element}, z=[{z_min}, {z_max}]")
            
            # Apply z-bounds constraint if clamping is enabled and anchor elements exist
            if clamp_anchor_z and anchor_element and len(anchor_element) > 0:
                n_surface = len(surface)
                surface_max_z = np.max(surface.positions[:, 2]) if len(surface) > 0 else 0
                mol_symbols = combined_structure.get_chemical_symbols()[n_surface:]
                anchor_indices = []
                
                for i, sym in enumerate(mol_symbols):
                    if sym in anchor_element:
                        anchor_indices.append(n_surface + i)
                
                if anchor_indices:
                    z_min_absolute = surface_max_z + z_min
                    z_max_absolute = surface_max_z + z_max

                    # Find the largest single-atom shift needed so we can translate
                    # the WHOLE molecule together (rigid body).  Moving only the anchor
                    # atom would break the S-C (and other) bonds.
                    max_shift = 0.0
                    for idx in anchor_indices:
                        old_z = combined_structure.positions[idx, 2]
                        new_z = np.clip(old_z, z_min_absolute, z_max_absolute)
                        shift = new_z - old_z
                        if abs(shift) > abs(max_shift):
                            max_shift = shift

                    if abs(max_shift) > 1e-6:
                        for mol_i in range(n_surface, len(combined_structure)):
                            combined_structure.positions[mol_i, 2] += max_shift
                        logger.info(
                            f"[Z-BOUNDS CONSTRAINT] molecule rigid-body shift {max_shift:+.4f} Å in z"
                        )
        except Exception as e:
            logger.warning(f"Z-bounds constraint application failed: {e}")

    # Enforce Au-S distance ≤ 3.0 Å by shifting the molecule downward when needed.
    # Models were trained on relaxed structures with strong chemisorption (Au-S ~2.2-2.5 Å),
    # so placements with Au-S > 3.0 Å would fall outside the training distribution.
    AU_S_MAX_DIST = 3.0
    if combined_structure is not None and anchor_element and any(el == 'S' for el in anchor_element):
        try:
            n_surf = len(surface)
            struct_symbols = combined_structure.get_chemical_symbols()
            struct_positions = combined_structure.get_positions()
            cell = combined_structure.get_cell()

            s_indices = [n_surf + i for i, sym in enumerate(struct_symbols[n_surf:]) if sym == 'S']
            au_indices = [i for i, sym in enumerate(struct_symbols[:n_surf]) if sym == 'Au']

            if s_indices and au_indices:
                min_dist = float('inf')
                best_s, best_au = None, None
                for s_idx in s_indices:
                    for au_idx in au_indices:
                        diff = struct_positions[s_idx] - struct_positions[au_idx]
                        mic_diff, _ = find_mic(diff, cell)
                        dist = np.linalg.norm(mic_diff)
                        if dist < min_dist:
                            min_dist = dist
                            best_s, best_au = s_idx, au_idx
                            best_mic_diff = mic_diff

                if min_dist > AU_S_MAX_DIST:
                    h_dist = np.sqrt(best_mic_diff[0]**2 + best_mic_diff[1]**2)
                    if h_dist < AU_S_MAX_DIST - 0.05:
                        target_3d = AU_S_MAX_DIST - 0.05
                        target_dz = np.sqrt(target_3d**2 - h_dist**2)
                        current_dz = struct_positions[best_s, 2] - struct_positions[best_au, 2]
                        z_adjustment = target_dz - current_dz  # negative → shift down
                        for i in range(n_surf, len(combined_structure)):
                            combined_structure.positions[i, 2] += z_adjustment
                        # Safety: keep all molecule atoms above surface
                        surf_max_z = np.max(surface.positions[:, 2]) if len(surface) > 0 else 0
                        mol_min_z = np.min(combined_structure.positions[n_surf:, 2])
                        if mol_min_z < surf_max_z + 0.3:
                            push_up = surf_max_z + 0.3 - mol_min_z
                            for i in range(n_surf, len(combined_structure)):
                                combined_structure.positions[i, 2] += push_up
                            logger.debug(f"[AU-S CONSTRAINT] Safety push-up {push_up:.4f} Å to avoid surface penetration")
                        logger.debug(
                            f"[AU-S CONSTRAINT] Shifted molecule {z_adjustment:.4f} Å: Au-S {min_dist:.3f} → ~{target_3d:.3f} Å"
                        )
                    else:
                        logger.debug(
                            f"[AU-S CONSTRAINT] Cannot close Au-S to < {AU_S_MAX_DIST:.1f} Å: "
                            f"XY offset {h_dist:.3f} Å ≥ {AU_S_MAX_DIST:.1f} Å"
                        )
        except Exception as e:
            logger.warning(f"Au-S enforcement failed: {e}")

    return combined_structure


def get_adsorption_sites_from_surface(surface: Atoms) -> List[np.ndarray]:
    """
    Identifies potential high-symmetry adsorption sites on a given surface
    using pymatgen's `AdsorbateSiteFinder`.
    """
    pmg_structure = AseAtomsAdaptor.get_structure(surface)
    asf = AdsorbateSiteFinder(pmg_structure)
    ads_sites_dict = asf.find_adsorption_sites()

    # Get top z-coordinate of the surface
    if len(surface) > 0:
        top_z = max(surface.positions[:, 2])
    else:
        top_z = 0

    # Convert pymatgen sites to numpy coords
    adsorption_sites = []
    for site_list in ads_sites_dict.values():
        for site in site_list:
            coords = site.coords if not isinstance(site, np.ndarray) else site
            coords[2] = top_z
            adsorption_sites.append(coords)

    return adsorption_sites


class MLGenerator: # Renamed from StructureGenerator
    """
    Generates new candidate structures, places adsorbates on surfaces,
    and predicts their stability using pre-trained machine learning models.
    Supports both random sampling and Bayesian Optimization for structure generation.
    """

    def __init__(self, ml_config: MLConfig, full_config: Config, 
                 ml_adsorbates_configs: List[MLAdsorbateConfig], 
                 fragment_molecules: List[Atoms], 
                 results_for_generation: List[Dict[str, Any]], # New parameter for surface preparation
                 predictor_total: Optional[Any] = None, predictor_ads: Optional[Any] = None,
                 master_elements: Optional[List[str]] = None, master_pair_keys: Optional[List[str]] = None, feature_scaler: Optional[StandardScaler] = None,
                 pca_model: Optional[PCA] = None,
                 selector=None):
        """
        Initializes the MLGenerator with configuration, ML models, and feature parameters.
        """
        
        self.ml_config = ml_config
        self.full_config = full_config
        self.ml_adsorbates_configs = ml_adsorbates_configs
        self.fragment_molecules = fragment_molecules
        self.results_for_generation = results_for_generation # Store for surface preparation
        self.absorbate_builder = AbsorbateBuilder(ml_adsorbates_configs, fragment_molecules) # Initialize AbsorbateBuilder

        self.predictor_total = predictor_total
        self.predictor_ads = predictor_ads
        self.master_elements = master_elements
        self.master_pair_keys = master_pair_keys
        self.feature_scaler = feature_scaler
        self.pca_model = pca_model
        self.selector = selector

        # Load uncertainty calibration factors
        self.calibration_factor_total = 1.0
        self.calibration_factor_ads = 1.0
        self._load_uncertainty_calibration()

        # Load reference energies from config
        # Returns dict with surface_energy and reference_gas_phase_energies
        self.reference_energies_dict = self._calculate_reference_energies()
        self.reference_surface_energy = self.reference_energies_dict.get('surface_energy', 0.0)
        self.reference_adsorbate_energies = self.reference_energies_dict.get('adsorbate_energies', {})

        # Fragment selection weights derived from training adsorption energies.
        # Fragments with lower (more negative) mean training E_ads get higher weight,
        # so generation preferentially explores the chemically promising variants
        # (e.g. L vs D, COO-/NH3+ vs COOH/NH2).
        self.fragment_selection_weights = self._build_fragment_selection_weights()

        # PHASE 3: Discovery iteration state
        self.discovery_iteration = 1  # Current iteration (1-5)
        self.discovery_mode = False   # True for iterations 2-5
        self.iteration_best_candidates = []  # Top 5 candidates from current iteration
        self.discovery_progress = []  # Track best E_ads per iteration

        # Prepare surfaces internally
        self.available_surfaces = self._prepare_available_surfaces()

    def _load_uncertainty_calibration(self):
        """Load uncertainty calibration factors from training"""
        try:
            from pathlib import Path
            output_dir = Path(self.full_config.io.output_directory) / "ml_analysis"
            calib_path = output_dir / "uncertainty_calibration.pkl"
            
            if calib_path.exists():
                with open(str(calib_path), "rb") as f:
                    calib_data = pickle.load(f)
                self.calibration_factor_total = calib_data.get('calibration_factor_total', 1.0)
                self.calibration_factor_ads = calib_data.get('calibration_factor_ads', 1.0)
                logger.info(f"Loaded uncertainty calibration: total={self.calibration_factor_total:.2f}x, ads={self.calibration_factor_ads:.2f}x")
            else:
                logger.warning(f"Calibration file not found at {calib_path}. Using default factors (1.0x)")
        except Exception as e:
            logger.warning(f"Could not load calibration factors: {e}. Using defaults.")

    def _build_fragment_selection_weights(self) -> Optional[List[float]]:
        """
        Compute selection weights for each fragment variant from training adsorption energies.

        Uses the mean_ads_energy stored in adsorbates_with_policies (populated from training
        data in main.py).  Variants with more negative mean E_ads get higher probability so
        the generator preferentially explores chemically promising configurations
        (e.g. L vs D cysteine, COO-·NH3+ vs COOH·NH2).

        Returns None if no energy data is available, which falls back to uniform selection.
        """
        variants = self.absorbate_builder.adsorbates_with_policies
        if not variants:
            return None

        mean_energies = [v.get('mean_ads_energy') for v in variants]
        if all(e is None for e in mean_energies):
            logger.info("No training E_ads data found for fragment variants — using uniform selection.")
            return None

        # Per-formula-group balanced weights:
        # Each unique molecular formula gets equal total sampling probability (diversity across
        # protonation/enantiomer types).  Within each group, entries are ranked by mean E_ads
        # so lower-energy fragments are drawn more often.  This prevents energy weighting from
        # collapsing all selections onto a single formula (e.g. always thiolate, never thiol).
        from collections import defaultdict
        formula_groups: dict = defaultdict(list)
        for i, v in enumerate(variants):
            formula_groups[v.get('formula', 'unknown')].append(i)

        n_groups = len(formula_groups)
        weights = np.zeros(len(variants))
        temperature = 1.0  # eV — within-group energy selectivity

        for formula, indices in formula_groups.items():
            group_energies = np.array(
                [mean_energies[i] if mean_energies[i] is not None else 0.0 for i in indices],
                dtype=float,
            )
            log_w = -group_energies / temperature
            log_w -= log_w.max()
            group_w = np.exp(log_w)
            group_w /= group_w.sum()
            for idx, w in zip(indices, group_w):
                weights[idx] = w / n_groups  # equal share per formula group

        weights /= weights.sum()  # re-normalise for floating-point safety

        logger.info("Fragment selection weights (formula-balanced, energy-ordered within group):")
        for v, w, e in zip(variants, weights, mean_energies):
            e_str = f"{e:.3f} eV" if e is not None else "N/A"
            logger.info(
                f"  {v.get('formula','?'):12s} | enantiomer={v.get('enantiomer','?'):8s} | "
                f"protonation={v.get('protonation','?'):15s} | mean_E_ads={e_str:12s} | weight={w:.4f}"
            )

        return weights.tolist()

    def _calculate_reference_energies(self) -> Dict[str, Any]:
        """
        Load reference energies from configuration file.
        
        These reference energies allow us to calculate E_ads from E_total predictions:
            E_ads_calculated = E_total(predicted) - E_surface_ref - E_molecule_ref
        
        This ensures thermodynamic consistency: E_total and E_ads are never contradictory.
        
        The reference energies are taken from the input configuration:
            - Surface reference: physics.energetic_references.surface_gas_phase_energy
            - Adsorbate references: physics.reference_gas_phase_energies.[formula] (per molecule type!)
        
        Returns
        -------
        Dict[str, Any]
            Contains:
            - 'surface_energy': float
            - 'adsorbate_energies': Dict[str, float] mapping formula -> energy
        """
        try:
            # Get surface reference from config
            surface_ref = self.full_config.physics.energetic_references.surface_gas_phase_energy
            
            if surface_ref is None:
                logger.warning("Surface reference energy not found in config. Using 0.0 eV")
                surface_ref = 0.0
            
            # Get adsorbate references from config
            ref_gas_phase_energies = self.full_config.physics.reference_gas_phase_energies
            
            if not ref_gas_phase_energies:
                logger.warning("Reference gas phase energies not found in config. Using empty dict")
                ref_gas_phase_energies = {}
            else:
                logger.info(f"✓ Loaded reference energies from config:")
                logger.info(f"  Surface reference: {surface_ref:.6f} eV")
                logger.info(f"  Molecule-specific adsorbate references:")
                for formula, energy in ref_gas_phase_energies.items():
                    logger.info(f"    {formula}: {energy:.6f} eV")
                logger.info(f"  E_ads will be calculated as: E_ads = E_total - {surface_ref:.6f} - (n_molecules × E_molecule[formula])")
            
            return {
                'surface_energy': surface_ref,
                'adsorbate_energies': ref_gas_phase_energies
            }
            
        except Exception as e:
            logger.warning(f"Error loading reference energies from config: {e}. Using defaults")
            return {
                'surface_energy': 0.0,
                'adsorbate_energies': {}
            }

    def _prepare_available_surfaces(self) -> List[Atoms]:
        """
        Prepares the list of available surfaces based on configuration and processed data.
        If always_reconstruct_surface is True, it generates a single new surface.
        Otherwise, it extracts unique surfaces from the provided data.
        """
        if self.full_config.structure.always_reconstruct_surface:
            logger.info("Configuration set to always reconstruct surface. Generating a new synthetic surface.")
            synthetic_surf = create_surface(self.full_config.structure, self.full_config.physics)
            if synthetic_surf:
                logger.info(f"Using a single, newly generated synthetic surface for all generations.")
                return [synthetic_surf]
            else:
                logger.error("Failed to create a synthetic surface. Cannot proceed.")
                return []

        available_surfaces = []
        seen_surfaces = set()
        
        # Local imports for helper functions
        from ..io.vasp import read_contcar
        from .surface import extract_clean_surface
        
        if self.results_for_generation and len(self.results_for_generation) > 0:
            logger.info(f"Extracting base surfaces from {len(self.results_for_generation)} reference systems (ML generation)...")
            for s in self.results_for_generation:
                try:
                    # Use structure from pickle if available, otherwise read from disk
                    atoms = s.get("structure_atoms")
                    if not atoms:
                        atoms = read_contcar(s["contcar_path"], s["name"])

                    if atoms:
                        clean_surf = extract_clean_surface(atoms, self.full_config.structure, self.full_config.physics)
                        
                        if clean_surf: # Check if extraction was successful
                            # Create a unique key for the surface to avoid duplicates
                            formula = elements_to_formula(clean_surf.get_chemical_symbols())
                            positions_key = tuple(np.round(clean_surf.get_positions().flatten(), 3))
                            cell_key = tuple(np.round(clean_surf.get_cell().flatten(), 3))
                            surface_key = (formula, positions_key, cell_key)

                            if surface_key not in seen_surfaces:
                                available_surfaces.append(clean_surf)
                                seen_surfaces.add(surface_key)
                except Exception as e:
                    logger.warning(f"Could not process reference system {s['name']} for surface extraction: {e}")
        
        if not available_surfaces:
            logger.error("No available surfaces for generation. Cannot proceed with ML generation.")
            return []
            
        logger.info(f"Using a pool of {len(available_surfaces)} unique surface configurations for ML generation.")
        return available_surfaces

    def _is_collision(self, current_structure: Atoms, mol_atoms: Atoms) -> bool:
        """
        Checks for atomic collisions by calling the standalone is_collision function.
        """
        return is_collision(current_structure, mol_atoms, self.full_config.structure.overlap_threshold)

    def _create_structure_from_params(self, base_surface: Atoms, adsorbate_conformation: Atoms, x_rel: float, y_rel: float, z_abs: float, rot_phi: float, rot_theta: float, rot_psi: float, apply_optimization: bool = True, anchor_element: Optional[List[str]] = None) -> Optional[Atoms]:
        """
        Creates a single adsorbate-surface structure by calling the standalone create_structure_from_params function.
        Now with optional 3-level geometry optimization and anchor-aware placement.
        """
        return create_structure_from_params(base_surface, adsorbate_conformation, x_rel, y_rel, z_abs, rot_phi, rot_theta, rot_psi, self.full_config.structure.overlap_threshold, apply_optimization=apply_optimization, structure_config=self.full_config.structure, ml_config=self.full_config.ml, anchor_element=anchor_element)


    def _objective_function_for_bo(self, params_list: List[float]) -> float:
        """
        Objective function used by Bayesian Optimization to evaluate a candidate structure.
        It generates a structure from the given parameters, predicts its adsorption energy,
        and returns the negative of that energy (as `gp_minimize` performs minimization).

        Parameters
        ----------
        params_list : List[float]
            A list of continuous parameters defining the structure's placement and rotation:
            [x_rel_0, y_rel_0, z_abs_0, rot_phi_0, rot_theta_0, rot_psi_0, x_rel_1, y_rel_1, ...].

        Returns
        -------
        float
            The negative of the predicted adsorption energy. A high penalty (1000.0) is
            returned if the structure is invalid (e.g., due to collision) or prediction fails.
        """
        if not self._bo_surface:
            logger.error("BO Objective: No available surfaces to choose from.")
            return 1000.0

        # For BO, always use max to ensure consistent search space
        # (BO is designed for fixed parameter space)
        params_per_molecule = 6
        
        # DEBUG: Log initial state
        logger.info(f"BO Objective called: params_list length={len(params_list)}, expected for n_mol_max={self.full_config.structure.n_molecules_max}*6={self.full_config.structure.n_molecules_max*6}")
        logger.info(f"BO config: n_molecules_min={self.full_config.structure.n_molecules_min}, n_molecules_max={self.full_config.structure.n_molecules_max}")
        logger.info(f"Available surfaces: {len(self._bo_surface)}, adsorbate conformations: {len(self._bo_absorbate_conformations)}")
        
        # Randomly choose one of the available surfaces
        surface_idx = random.randint(0, len(self._bo_surface) - 1)
        surface = self._bo_surface[surface_idx].copy()
        logger.info(f"Selected surface [{surface_idx}] with {len(surface)} atoms, cell={surface.get_cell()[0,0]:.3f} x {surface.get_cell()[1,1]:.3f}")
        
        # CRITICAL: Store which surface was used for reconstruction later
        if not hasattr(self, '_bo_surface_indices_used'):
            self._bo_surface_indices_used = []
        
        last_mol_conformation_dict = None
        best_structure = None
        best_placed_count = 0
        best_placed_molecule_indices = []  # Track which molecule indices were placed

        # PHASE 3 ITERATION 1: During first iteration, explore each n_molecules separately
        # This ensures we see results for n=1,2,3,... not just n_max
        if self.discovery_iteration == 1:
            # Exploration mode: Try EACH specific n_molecules count, don't degrade to max
            exploration_counts = list(range(self.full_config.structure.n_molecules_max,
                                           self.full_config.structure.n_molecules_min - 1, -1))
            # Pick a specific count to try based on the BO evaluation number
            n_molecules_target = exploration_counts[self._bo_call_count % len(exploration_counts)]
            self._bo_call_count = getattr(self, '_bo_call_count', 0) + 1
            
            logger.info(f"BO EXPLORATION MODE (Iter 1): Forcing n_molecules={n_molecules_target} to explore count options")
            n_to_try = [n_molecules_target]
        else:
            # Iterations 2+: Use normal graceful degradation (fixed optimal n_molecules)
            n_to_try = range(self.full_config.structure.n_molecules_max, 
                            self.full_config.structure.n_molecules_min - 1, -1)
        
        # Graceful degradation: try to place target molecules
        for n_molecules_target in n_to_try:
            
            final_structure = surface.copy()
            target_conformation_dict = None
            all_placed = True
            molecules_placed_count = 0
            placed_molecule_indices = []  # Track which molecules were actually placed

            logger.info(f"BO Objective: Attempting to place {n_molecules_target} molecules (graceful degradation from max={self.full_config.structure.n_molecules_max}).")

            for i in range(n_molecules_target):
                start_idx = i * params_per_molecule
                end_idx = start_idx + params_per_molecule
                mol_params = params_list[start_idx:end_idx]
                logger.info(f"BO Objective: Molecule {i}: params_idx=[{start_idx}:{end_idx}], params={[f'{p:.4f}' for p in mol_params]}")
                x_rel, y_rel, z_abs, rot_phi, rot_theta, rot_psi = mol_params

                # Random selection from weighted pool (pool itself is already drawn with
                # fragment_selection_weights, so uniform pick here is correct)
                mol_idx = random.randrange(len(self._bo_absorbate_conformations))
                mol_conformation_dict = self._bo_absorbate_conformations[mol_idx]
                mol_conformation = mol_conformation_dict['molecule']
                logger.info(f"BO Objective: Molecule {i}: selected adsorbate '{mol_conformation_dict['policy']}' "
                            f"(enantiomer={mol_conformation_dict.get('enantiomer','?')}, "
                            f"protonation={mol_conformation_dict.get('protonation','?')}) "
                            f"with {len(mol_conformation)} atoms")
                
                placement_failed = False
                
                if not placement_failed:
                    # CRITICAL: Disable geometry optimization during BO
                    # Optimization can move molecules and break safe placements
                    candidate_mol_structure = self._create_structure_from_params(
                        surface, mol_conformation, x_rel, y_rel, z_abs, rot_phi, rot_theta, rot_psi, 
                        apply_optimization=False,
                        anchor_element=mol_conformation_dict.get('anchor_element')
                    )
                            
                    if candidate_mol_structure is None:
                        logger.info("BO Objective: Placement failed for molecule.")
                        placement_failed = True
                    else:
                        # extract the molecule from the structure
                        mol_atoms = candidate_mol_structure[len(surface):]
                        
                        # Note: Collision checks are disabled during BO search phase
                        # BO explores placement space quickly without strict validation
                        # Final candidates will be validated during reconstruction phase
                        
                        final_structure.extend(mol_atoms) # Add molecule to final structure
                        target_conformation_dict = mol_conformation_dict
                        molecules_placed_count += 1
                        placed_molecule_indices.append(mol_idx)  # Track which molecule index was placed
                        logger.info(f"BO Objective: Successfully placed molecule {i}/{n_molecules_target} (mol_idx={mol_idx}).")
                
                # If placement failed, stop trying for this target and degrade
                if placement_failed:
                    all_placed = False
                    break

            # If we successfully placed all target molecules, use this structure
            if all_placed and molecules_placed_count == n_molecules_target:
                best_structure = final_structure
                best_placed_count = molecules_placed_count
                best_placed_molecule_indices = placed_molecule_indices  # Store which molecules were placed
                last_mol_conformation_dict = target_conformation_dict
                logger.info(f"BO Objective: ✓ Successfully placed {n_molecules_target} molecules (graceful degradation).")
                break  # Don't try lower counts; we found our best
            else:
                logger.info(f"BO Objective: ✗ Failed to place {n_molecules_target} molecules. all_placed={all_placed}, molecules_placed_count={molecules_placed_count}")

        # Check if we have the minimum required molecules before proceeding
        if best_placed_count < self.full_config.structure.n_molecules_min or best_structure is None:
            self._bo_n_molecules_placed.append(best_placed_count)
            self._bo_surface_indices_used.append(-1)  # Mark as failed
            logger.warning(f"BO Objective: PENALTY RETURNED: Failed to place minimum {self.full_config.structure.n_molecules_min} molecules (only placed {best_placed_count}).")
            return 1000.0
        
        final_structure = best_structure

        if last_mol_conformation_dict is None:
            self._bo_n_molecules_placed.append(0)
            self._bo_surface_indices_used.append(-1)  # Mark as failed
            return 1000.0

        # Predict energy
        policy = last_mol_conformation_dict['policy']
        anchor_element = last_mol_conformation_dict['anchor_element']
        _placed_confs = [self._bo_absorbate_conformations[i] for i in best_placed_molecule_indices]
        candidate_data = {
            'structure': final_structure,
            'policy': policy,
            'anchor_element': anchor_element,
            'enantiomer': '/'.join(c.get('enantiomer', 'unknown') for c in _placed_confs),
            'protonation': '/'.join(c.get('protonation', 'unknown') for c in _placed_confs),
        }
        predictions = self.predict_candidates_stability([candidate_data])
        if predictions and predictions[0][1]['adsorption_energy'] is not None:
            # CORRECTED: BO objective to find STABLE structures (negative E_ads)
            # Bayesian Optimization MINIMIZES this objective:
            # - Negative E_ads → lower obj_value → better (stable structures)
            # - Positive E_ads → higher obj_value → worse (unstable structures)
            # - Uncertainty adds small penalty for confident predictions
            
            ads_energy = predictions[0][1]['adsorption_energy']
            ads_uncertainty = predictions[0][1].get('adsorption_energy_uncertainty', 0.0)
            
            # CORRECTED: Prioritize confidence (low uncertainty) over absolute energy
            # Generated structures will be out-of-distribution, so model certainty is more important
            # Objective: minimize (E_ads - penalty_for_high_uncertainty)
            # High uncertainty = high penalty = avoid this region
            # This encourages BO to find regions where predictions are RELIABLE
            
            # IMPROVED: Strong focus on stability with confidence check
            # - Uncertainty weight (0.5): Avoid unreliable predictions (not too strict)
            # - Energy weight (2.0): STRONGLY minimize E_ads (seek stability)
            # This FORCES BO to find STABLE structures (negative E_ads)
            # BO minimizes this: negative E_ads → very negative obj → excellent!
            # Example: E_ads=-0.5 eV → obj = 0.5*0.24 + 2.0*(-0.5) = -0.88 (very good!)
            #          E_ads=+1.4 eV → obj = 0.5*0.24 + 2.0*(+1.4) = +2.92 (very bad!)
            
            # FEASIBILITY GATE: a prediction that extrapolates beyond the training
            # adsorption-energy range is unreliable — the DFT validation found the
            # 5-11 eV errors (and 6/10 "stable" predictions actually unbound) exactly
            # in that regime. Penalise it strongly so BO avoids the region in BOTH
            # modes. With the OOD-aware uncertainty now in place, such candidates
            # also carry a large `ads_uncertainty`, which the exploitation term uses.
            extrapolating = False
            _pred_ref = getattr(self, 'predictor_ads', None)
            if _pred_ref is not None and getattr(_pred_ref, 'y_train_min', None) is not None:
                _span = _pred_ref.y_train_max - _pred_ref.y_train_min
                if (ads_energy < _pred_ref.y_train_min - 0.1 * _span or
                        ads_energy > _pred_ref.y_train_max + 0.1 * _span):
                    extrapolating = True
            extrap_penalty = 5.0 if extrapolating else 0.0   # eV, >> typical objective scale

            # PHASE 3: Switch objectives based on discovery mode
            # Iteration 1: Exploitation - minimize 0.5*uncertainty + 2.0*E_ads (+gate)
            # Iterations 2-5: Discovery - reward bounded epistemic novelty (+gate)
            if self.discovery_mode:
                # Reward novelty (high uncertainty) but CAP the reward, so a large
                # OOD uncertainty term cannot make an out-of-distribution candidate
                # look attractive — that was the failure mode of `E_ads - 0.5*unc`.
                novelty = min(ads_uncertainty, 0.5)          # cap epistemic reward at 0.5 eV
                obj_value = ads_energy - 0.5 * novelty + extrap_penalty
            else:
                # Exploitation: penalise uncertainty (now OOD-aware) and seek stability.
                obj_value = 0.5 * ads_uncertainty + 2.0 * ads_energy + extrap_penalty
            
            # Note: Old objective was ads_uncertainty - (ads_energy / 5.0) which prioritized
            # confidence over stability → found "confident" regions at +1.4 eV (wrong!)
            
            self._bo_n_molecules_placed.append(best_placed_count)
            # Also store the molecule indices for later use in reconstruction
            if not hasattr(self, '_bo_molecule_indices_placed'):
                self._bo_molecule_indices_placed = []
            self._bo_molecule_indices_placed.append(best_placed_molecule_indices)
            # CRITICAL: Store the surface index for reconstruction
            self._bo_surface_indices_used.append(surface_idx)
            logger.debug(f"BO Objective: Successfully placed {best_placed_count} molecules. "
                        f"Predicted E_ads: {ads_energy:.3f} eV, "
                        f"Uncertainty: {ads_uncertainty:.4f} eV, "
                        f"Total objective: {obj_value:.3f}")
            
            # DIAGNOSTIC: Log if prediction is suspiciously positive
            if ads_energy > 0.5:
                logger.warning(f"BO Objective: Generated structure has POSITIVE E_ads={ads_energy:.3f} eV "
                             f"with uncertainty={ads_uncertainty:.4f} eV (likely out-of-distribution).")
            
            return obj_value
        else:
            logger.debug("BO Objective: Prediction failed.")
            self._bo_n_molecules_placed.append(0) # Record that this attempt failed
            self._bo_surface_indices_used.append(-1)  # Mark as failed
            return 1000.0 # High penalty for failed prediction

    def _extract_placement_params_from_training(self, n_seeds: int = 5, perturbation_std: float = 0.1) -> Optional[List[List[float]]]:
        """
        Extracts placement parameters from the most stable training structures
        and creates BO seed points with small perturbations.
        
        This is the KEY IMPROVEMENT: Instead of random initialization,
        BO starts from KNOWN STABLE configurations found in training data,
        then explores nearby variations.
        
        Parameters
        ----------
        n_seeds : int
            Number of seed points to create from training data
        perturbation_std : float
            Standard deviation for random perturbations (as fraction of search space)
            
        Returns
        -------
        Optional[List[List[float]]]
            List of parameter vectors for BO warm-start, or None if extraction fails
        """
        try:
            from .surface import extract_clean_surface
            
            # Collect stable training structures with their energies
            stable_structures = []
            for r in self.results_for_generation:
                if 'adsorption_energies' in r and r['adsorption_energies']:
                    energy, _ = r['adsorption_energies'][0]
                    if energy < 0:  # Only consider stable structures
                        structure = r.get('structure_atoms')
                        if structure is None:
                            try:
                                structure = read_contcar(r['contcar_path'], r['name'])
                            except:
                                continue
                        if structure:
                            stable_structures.append((energy, structure))
            
            # Sort by energy and take from median region (not extremes)
            stable_structures.sort(key=lambda x: x[0])
            
            # IMPROVED: Extract from middle range instead of top (most stable = outliers far from mean)
            # This keeps BO exploration in the MODE of training distribution
            # Old behavior: Take top 1% most stable (E_ads < -2.2 eV) → outliers 3+ eV from mean!
            # New behavior: Take median 33-67% (E_ads ≈ -0.5 to -1.2 eV) → near distribution center
            n_total = len(stable_structures)
            mid_start = max(0, n_total // 3)          # Start at 33rd percentile
            mid_end = min(n_total, 2 * n_total // 3)  # End at 67th percentile
            median_stable = stable_structures[mid_start:mid_end]
            
            # Randomly sample n_seeds from the median range to get diversity
            if len(median_stable) >= n_seeds:
                import random as _random
                stable_structures = _random.sample(median_stable, min(n_seeds, len(median_stable)))
            else:
                stable_structures = median_stable
            
            if not stable_structures:
                logger.info("No stable training structures found for seed extraction.")
                return None
            
            # Enhanced logging to show improved seed strategy
            logger.info(f"Extracted {len(stable_structures)} stable training structures for BO seeding (from median 33-67 percentile)")
            energy_min = min(s[0] for s in stable_structures)
            energy_max = max(s[0] for s in stable_structures)
            energy_mean = np.mean([s[0] for s in stable_structures])
            logger.info(f"  Energy range: {energy_min:.3f} to {energy_max:.3f} eV (mean: {energy_mean:.3f} eV)")
            logger.info(f"  Strategy: Using median-stable seeds instead of most-stable outliers for better BO initialization")
            
            # For each stable structure, extract surface + adsorbate placement
            x0 = []
            params_per_mol = 6
            full_dimension = len(self._bo_search_space)  # Usually 18 for 3 molecules
            
            for energy, full_structure in stable_structures:
                # Extract clean surface
                try:
                    clean_surf = extract_clean_surface(full_structure, self.full_config.structure, self.full_config.physics)
                    if clean_surf is None:
                        logger.debug(f"Could not extract surface from training structure with E_ads={energy:.3f}")
                        continue
                    
                    # Get adsorbate atoms (atoms not in clean surface)
                    n_adsorbate_atoms = len(full_structure) - len(clean_surf)
                    if n_adsorbate_atoms <= 0:
                        continue
                    
                    adsorbate_atoms = full_structure[len(clean_surf):]
                    adsorbate_com = adsorbate_atoms.get_center_of_mass()
                    
                    # Extract placement parameters
                    cell_x = clean_surf.get_cell()[0, 0]
                    cell_y = clean_surf.get_cell()[1, 1]
                    z_top = max(clean_surf.positions[:, 2])
                    
                    x_rel = (adsorbate_com[0] % cell_x) / cell_x if cell_x > 0 else 0.5
                    y_rel = (adsorbate_com[1] % cell_y) / cell_y if cell_y > 0 else 0.5
                    z_abs = adsorbate_com[2] - z_top  # Height above surface
                    
                    # Simple orientation: use first atom's position relative to COM to estimate rotation
                    # For simplicity, use default rotations for seed
                    rot_phi = 0.0
                    rot_theta = 0.0
                    rot_psi = 0.0
                    
                    # Create parameter vector for 1 molecule (others will be perturbed by BO)
                    x_params = []
                    for i in range(self.full_config.structure.n_molecules_max):
                        if i == 0:
                            # First molecule: use extracted placement
                            x_params.append(np.clip(x_rel, 0.0, 1.0))
                            x_params.append(np.clip(y_rel, 0.0, 1.0))
                            x_params.append(np.clip(z_abs, 0.5, 3.0))
                            x_params.append(rot_phi)
                            x_params.append(rot_theta)
                            x_params.append(rot_psi)
                        else:
                            # Other molecules: centered, low height
                            x_params.append(0.5)
                            x_params.append(0.5)
                            x_params.append(0.5)
                            x_params.append(0.0)
                            x_params.append(0.0)
                            x_params.append(0.0)
                    
                    assert len(x_params) == full_dimension
                    
                    # Add perturbation
                    perturbation = np.random.normal(0, perturbation_std, full_dimension)
                    # Clip perturbation to stay within bounds
                    for j, dim in enumerate(self._bo_search_space):
                        x_params[j] = np.clip(x_params[j] + perturbation[j], dim.low, dim.high)
                    
                    x0.append(x_params)
                    
                except Exception as e:
                    logger.debug(f"Could not extract placement from training structure: {e}")
                    continue
            
            if x0:
                logger.info(f"Created {len(x0)} warm-start seed points from training structures")
                return x0
            else:
                logger.info("Could not extract valid seeds from training structures")
                return None
                
        except Exception as e:
            logger.debug(f"Error in _extract_placement_params_from_training: {e}")
            return None

    def _extract_parameter_bounds_from_training(self) -> Optional[Dict[str, Tuple[float, float]]]:
        """
        Disabled: previously computed z bounds from all atomic z-coordinates
        (surface layers + adsorbate), divided by 10, and fed to BO as
        height-above-surface bounds.  This is wrong — it overrides the
        config z_min=2.0 Å with ~0 Å, letting BO embed atoms inside the
        Au surface and produce unphysically negative E_total predictions.
        Always return None so BO uses the config defaults.
        """
        return None
        # --- dead code below, kept for reference ---
        try:
            x_placements = []
            y_placements = []
            z_placements = []
            
            # Extract parameters from all training structures
            for r in self.results_for_generation:
                try:
                    structure = r.get('structure_atoms')
                    if structure is None:
                        try:
                            from ..io.vasp import read_contcar
                            structure = read_contcar(r['contcar_path'], r['name'])
                        except:
                            continue
                    
                    if structure and len(structure) > 50:  # Has adsorbates
                        # Simple heuristic: extract atomic positions relative to surface center
                        # For now, use spread of atomic positions as proxy for placement
                        positions = structure.get_positions()
                        x_placements.extend(positions[:, 0])
                        y_placements.extend(positions[:, 1])
                        z_placements.extend(positions[:, 2])
                except:
                    continue
            
            if not x_placements or len(x_placements) < 100:
                logger.info("Not enough training data to extract parameter bounds. Using defaults.")
                return None
            
            # Calculate mean ± 2σ for each dimension
            bounds = {}
            
            for dim_name, dim_data in [
                ('x', x_placements),
                ('y', y_placements),
                ('z', z_placements),
            ]:
                mean = np.mean(dim_data)
                std = np.std(dim_data)
                lower = mean - 2 * std
                upper = mean + 2 * std
                
                # Normalize to [0,1] for x,y and [0,3] for z
                if dim_name in ['x', 'y']:
                    bounds[dim_name] = (max(0, lower / 10), min(1, upper / 10))
                else:  # z
                    bounds[dim_name] = (max(0, lower / 10), min(3, upper / 10))
                
                logger.info(f"Extracted {dim_name} bounds from training: {bounds[dim_name]}")
            
            return bounds if bounds else None
            
        except Exception as e:
            logger.debug(f"Could not extract parameter bounds from training: {e}")
            return None

    def bayesian_optimize_structures(self, available_surfaces: List[Atoms], absorbate_conformations: List[Dict[str, Any]], n_candidates: Optional[int] = None) -> List[Atoms]:
        """
        Uses Bayesian Optimization (BO) to efficiently search for promising
        candidate adsorbate-surface structures with favorable adsorption energies.
        
        Parameters
        ----------
        available_surfaces : List[Atoms]
            List of surface structures to place molecules on
        absorbate_conformations : List[Dict[str, Any]]
            List of adsorbate conformations to use
        n_candidates : int, optional
            Number of BO evaluations (n_calls). If None, uses config value.
        """
        if not available_surfaces:
            logger.error("No available surfaces provided for Bayesian Optimization. Aborting.")
            return []

        logger.info("Starting Bayesian Optimization for structure generation...")
        
        # IMPROVED: Log feature importance guidance for generation
        if self.predictor_ads and hasattr(self.predictor_ads, 'feature_importance'):
            try:
                importance_dict = self.predictor_ads.feature_importance
                if importance_dict:
                    # Get top model (prefer rf or cb for reliability)
                    for model_name in ['cb', 'rf', 'xgb']:
                        if model_name in importance_dict:
                            importances = importance_dict[model_name]
                            if importances is not None and len(importances) > 0:
                                top_indices = np.argsort(importances)[-10:][::-1]
                                top_importances = importances[top_indices]
                                logger.info(f"Feature importance guidance for {model_name.upper()} model:")
                                logger.info(f"  Top 10 feature indices (max indices): {list(top_indices)}")
                                logger.info(f"  Importance scores: {[f'{imp:.4f}' for imp in top_importances]}")
                                break
            except Exception as e:
                logger.debug(f"Could not extract feature importance: {e}")

        # Store these for the objective function
        self._bo_surface = available_surfaces
        self._bo_absorbate_conformations = absorbate_conformations
        self._bo_surface_indices_used = []  # Initialize surface index tracking
        self._bo_n_molecules_placed = []
        
        bo_config = self.ml_config.bayesian_optimization
        
        # Use provided n_candidates or fall back to config
        n_calls = n_candidates if n_candidates is not None else bo_config.n_calls
        
        # PHASE 2.1 FIX: Try to extract bounds from training data first
        # This constrains BO to explore regions where training data actually exists
        extracted_bounds = self._extract_parameter_bounds_from_training()
        
        # Define the search space for placement and rotation parameters for multiple molecules
        dimensions = []
        # Always define dimensions for the maximum possible number of molecules for fixed search space
        for i in range(self.full_config.structure.n_molecules_max):
            # Use extracted bounds if available, otherwise fall back to config defaults
            if extracted_bounds:
                x_min, x_max = extracted_bounds.get('x', (bo_config.dimensions.x_min, bo_config.dimensions.x_max))
                y_min, y_max = extracted_bounds.get('y', (bo_config.dimensions.y_min, bo_config.dimensions.y_max))
                z_min, z_max = extracted_bounds.get('z', (bo_config.dimensions.z_min, bo_config.dimensions.z_max))
                logger.info(f"Using extracted parameter bounds for BO search space (training-constrained)")
            else:
                x_min, x_max = bo_config.dimensions.x_min, bo_config.dimensions.x_max
                y_min, y_max = bo_config.dimensions.y_min, bo_config.dimensions.y_max
                z_min, z_max = bo_config.dimensions.z_min, bo_config.dimensions.z_max
                logger.info(f"Using default config bounds for BO search space (unconstrained)")
            
            dimensions.extend([
                Real(x_min, x_max, name=f'x_rel_{i}'),
                Real(y_min, y_max, name=f'y_rel_{i}'),
                Real(z_min, z_max, name=f'z_abs_{i}'),
                Real(bo_config.dimensions.angle_min, bo_config.dimensions.angle_max, name=f'rot_phi_{i}'),
                Real(bo_config.dimensions.angle_min, bo_config.dimensions.angle_max, name=f'rot_theta_{i}'),
                Real(bo_config.dimensions.angle_min, bo_config.dimensions.angle_max, name=f'rot_psi_{i}'),
            ])
        self._bo_search_space = dimensions
        
        # WARM-START: Seed BO with realistic parameter vectors from training data
        # Strategy: Extract actual placement parameters from most stable training structures
        # Then BO explores variations around these KNOWN STABLE configurations
        logger.info("═══ BAYESIAN OPTIMIZATION WARM-START ═══")
        
        # First, log training data statistics for context
        ads_energies = []
        for r in self.results_for_generation:
            if 'adsorption_energies' in r and r['adsorption_energies']:
                energy, _ = r['adsorption_energies'][0]
                ads_energies.append(energy)
            else:
                ads_energies.append(1.0)
        
        ads_energies_array = np.array(ads_energies)
        negative_count = np.sum(ads_energies_array < 0)
        logger.info(f"═══ TRAINING DATA REFERENCE ═══")
        logger.info(f"Total training systems: {len(ads_energies)}")
        logger.info(f"Mean E_ads (training): {np.mean(ads_energies_array):.3f} eV")
        logger.info(f"Min E_ads (training): {np.min(ads_energies_array):.3f} eV (most stable)")
        logger.info(f"Max E_ads (training): {np.max(ads_energies_array):.3f} eV (least stable)")
        logger.info(f"Stable systems (E_ads < 0): {negative_count}/{len(ads_energies)} ({100*negative_count/len(ads_energies):.1f}%)")
        logger.info(f"═════════════════════════════")
        
        # NEW: Try to extract placement parameters from actual training structures
        x0 = None
        try:
            x0 = self._extract_placement_params_from_training(n_seeds=5, perturbation_std=0.08)
            if x0:
                logger.info(f"BO WARM-START STRATEGY: Using extracted placement parameters from training data")
                logger.info(f"  Starting from {len(x0)} known stable configurations + small perturbations")
                logger.info(f"  BO will explore LOCAL regions around these proven good structures")
        except Exception as e:
            logger.debug(f"Could not extract training parameters, falling back to default: {e}")
            x0 = None
        
        # FALLBACK: If extraction fails, use generic reasonable placements
        if x0 is None:
            logger.info(f"BO WARM-START STRATEGY: Using generic reasonable placements (fallback)")
            try:
                # Create x0 points representing 1-3 molecules at reasonable positions
                # Let BO evaluate these naturally (don't fake y0 values)
                params_per_mol = 6  # x, y, z, phi, theta, psi
                full_dimension = len(self._bo_search_space)  # Usually 18 for 3 molecules
                
                z_min = 1.0  # Minimum z from search space bounds
                
                x0 = []
                
                for n_mols in range(1, min(4, self.full_config.structure.n_molecules_max + 1)):
                    # Create a parameter vector with FULL dimension
                    x_params = []
                    
                    # Set all parameters (active and inactive)
                    for i in range(self.full_config.structure.n_molecules_max):
                        if i < n_mols:
                            # Active molecule: realistic placement with staggered Z
                            x_params.append(0.5)  # x_rel: center
                            x_params.append(0.5)  # y_rel: center
                            x_params.append(z_min + (i * 0.5))  # z_abs: stacked
                            x_params.append(0.0)  # rot_phi
                            x_params.append(0.0)  # rot_theta
                            x_params.append(0.0)  # rot_psi
                        else:
                            # Inactive molecule: in bounds, BO will explore
                            x_params.append(0.5)  # x_rel
                            x_params.append(0.5)  # y_rel
                            x_params.append(z_min)  # z_abs: minimum height
                            x_params.append(180.0)  # rot_phi: different orientation
                            x_params.append(180.0)  # rot_theta
                            x_params.append(0.0)  # rot_psi
                    
                    assert len(x_params) == full_dimension, f"x_params length {len(x_params)} != {full_dimension}"
                    x0.append(x_params)
                
                logger.info(f"  (Fallback) Seeding BO with {len(x0)} generic configurations")
            except Exception as e:
                logger.debug(f"Error creating fallback x0: {e}")
                x0 = None
        
        logger.info(f"═════════════════════════════")

        # Run Bayesian Optimization with warm-starting and improved acquisition
        # PHASE 2 IMPROVEMENTS:
        # 1. Use Expected Improvement (EI) acquisition function for principled exploration/exploitation
        # 2. Add kappa parameter for exploration strength tuning
        res = gp_minimize(
            func=self._objective_function_for_bo,
            dimensions=self._bo_search_space,
            n_calls=n_calls,
            n_initial_points=max(5, bo_config.n_initial_points - (len(x0) if x0 else 0)),
            x0=x0,  # Initial parameter points (will be evaluated)
            y0=None,  # Don't use y0 to avoid fake objective values
            acq_func='EI',  # Expected Improvement: balances exploration and exploitation
            kappa=2.576,  # Exploration strength (2.576 ≈ 2σ, increase for more exploration)
            xi=0.1,  # Tie-breaking constant
            random_state=self.full_config.run_settings.random_seed,
            verbose=False,
            n_jobs=self.full_config.run_settings.n_processes
        )

        logger.info(f"═══ BAYESIAN OPTIMIZATION SUMMARY ═══")
        logger.info(f"BO completed {len(res.func_vals)} evaluations")
        logger.info(f"Best BO objective achieved: {-res.fun:.4f}")
        logger.info(f"NOTE: BO objective prioritizes model confidence (low uncertainty)")
        logger.info(f"      Negative values = regions where model is confident + low energy")
        logger.info(f"      Positive values = out-of-distribution or uncertain regions")
        logger.info(f"═════════════════════════════════")
        
        # Generate candidates from the best found parameters (or all evaluated points)
        optimized_candidates = []
        molecule_indices_list = getattr(self, '_bo_molecule_indices_placed', [])

        # Build ONE geometry optimizer for the full-structure relaxation that the
        # per-molecule placement defers (placement uses apply_optimization=False to
        # avoid molecule-molecule collisions). Created once so the MACE model loads
        # a single time and is reused across all reconstructed candidates. This is
        # what makes the scored & written geometries near-DFT minima instead of raw
        # placements.
        _sc = self.full_config.structure
        _recon_relax = getattr(_sc, 'apply_geometry_relaxation', False)
        self._recon_optimizer = None
        if _recon_relax:
            self._recon_optimizer = GeometryOptimizer(
                use_uff=getattr(_sc, 'use_uff_calculator', True),
                fmax_relax=getattr(_sc, 'geometry_relax_fmax', 0.1),
                max_relax_steps=getattr(_sc, 'geometry_relax_max_steps', 50),
                calculator=getattr(_sc, 'relax_calculator', None),
                mace_model=getattr(_sc, 'mace_model', 'small'),
                mace_device=getattr(_sc, 'mace_device', 'cpu'),
                mace_dispersion=getattr(_sc, 'mace_dispersion', True),
            )
            logger.info(f"Full-structure relaxation ENABLED for reconstructed candidates "
                        f"(backend={getattr(_sc, 'relax_calculator', 'uff')}).")
        
        logger.info(f"DEBUG: res.x_iters length = {len(res.x_iters)}, _bo_n_molecules_placed length = {len(self._bo_n_molecules_placed)}")
        logger.info(f"DEBUG: _bo_surface_indices_used length = {len(self._bo_surface_indices_used)}")
        logger.info(f"DEBUG: _bo_n_molecules_placed values = {self._bo_n_molecules_placed}")
        
        for idx, (params, n_molecules_reconstruct, surface_idx) in enumerate(zip(res.x_iters, self._bo_n_molecules_placed, self._bo_surface_indices_used)):
            if n_molecules_reconstruct == 0:
                logger.info(f"BO Reconstruction [{idx}]: Skipping candidate with 0 molecules.")
                continue
            
            # CRITICAL: Reuse the exact same surface that was used during BO evaluation
            if surface_idx >= 0:
                surface = self._bo_surface[surface_idx].copy()
                logger.info(f"BO Reconstruction [{idx}]: Using stored surface [{surface_idx}].")
            else:
                # Fallback if surface wasn't recorded (shouldn't happen with new code)
                surface = random.choice(self._bo_surface).copy()
                logger.warning(f"BO Reconstruction [{idx}]: Surface index was -1 (failed), falling back to random surface.")
            
            logger.info(f"BO Reconstruction [{idx}]: Attempting to reconstruct candidate with {n_molecules_reconstruct} molecules.")
            final_structure = surface.copy()
            valid_structure = True
            
            # Get the actual molecule indices that were placed for this candidate
            placed_mol_indices = molecule_indices_list[idx] if idx < len(molecule_indices_list) else []
            logger.info(f"BO Reconstruction [{idx}]: placed_mol_indices={placed_mol_indices}")
            
            # Use fixed random seed within the loop for reproducibility of BO candidate reconstruction
            temp_random_state = random.getstate()
            random.seed(hash(str(params)) % (2**32 - 1)) # Seed based on parameters for consistent reconstruction
            
            for i in range(n_molecules_reconstruct):
                start_idx = i * 6
                end_idx = start_idx + 6
                mol_params = params[start_idx:end_idx]
                logger.info(f"BO Reconstruction [{idx}][mol {i}]: Placing molecule with params={[f'{p:.4f}' for p in mol_params]}")
                
                # Use the actual molecule index that was placed (if available)
                if i < len(placed_mol_indices):
                    mol_idx = placed_mol_indices[i]
                else:
                    # Fallback to deterministic selection
                    mol_idx = i % len(self._bo_absorbate_conformations)
                
                mol_conformation_dict = self._bo_absorbate_conformations[mol_idx]
                mol_conformation = mol_conformation_dict['molecule']
                
                # During reconstruction, disable geometry optimization of individual molecules
                # (same as BO search phase). This prevents the optimizer from moving one molecule
                # into collision with already-placed molecules. Full optimization happens after all
                # molecules are placed (if needed).
                candidate_mol_structure = self._create_structure_from_params(
                    surface, mol_conformation, *mol_params, apply_optimization=False,
                    anchor_element=mol_conformation_dict.get('anchor_element')
                )

                if candidate_mol_structure is None:
                    valid_structure = False
                    logger.info(f"BO Reconstruction [{idx}][mol {i}]: Placement failed for molecule {i}.")
                    break
                
                mol_atoms = candidate_mol_structure[len(surface):]

                # Check inter-molecule overlap for 2nd+ molecules — only reject GENUINE
                # interpenetration here, not realistic close contacts. At 0.85*VDW the
                # cutoff is ~2.3 A for H...O, which rejects every hydrogen-bonded dimer
                # (H-bonds are ~1.8-2.0 A) — that was killing the candidate yield. The
                # MACE full-structure relaxation below pushes apart anything genuinely
                # too close, so this pre-relaxation gate only needs to catch atoms sitting
                # on top of each other (~0.55*VDW). H-bonds and close packing now pass.
                if i > 0 and len(final_structure) > len(surface):
                    prev_mol_atoms_check = final_structure[len(surface):].copy()
                    prev_mol_atoms_check.set_cell(final_structure.get_cell())
                    prev_mol_atoms_check.set_pbc(final_structure.get_pbc())
                    if is_collision(prev_mol_atoms_check, mol_atoms, overlap_threshold=0.55):
                        logger.debug(
                            f"BO Reconstruction [{idx}][mol {i}]: VDW inter-molecule overlap detected — rejecting candidate"
                        )
                        valid_structure = False
                        break

                logger.info(f"BO Reconstruction [{idx}][mol {i}]: Successfully placed, adding {len(mol_atoms)} atoms.")
                final_structure.extend(mol_atoms)

            if valid_structure:
                 # FULL-STRUCTURE RELAXATION (all molecules now placed). Relax the
                 # adsorbate against the frozen slab with the configured backend
                 # (MACE), so the geometry that gets scored and written to DFT is
                 # near a real minimum — not the raw placement. Surface frozen.
                 if self._recon_optimizer is not None:
                     try:
                         n_surf = len(surface)
                         relaxed = self._recon_optimizer.relax_geometry(
                             final_structure[:n_surf], final_structure[n_surf:]
                         )
                         if relaxed is not None and len(relaxed) == len(final_structure):
                             final_structure = relaxed
                             logger.info(f"BO Reconstruction [{idx}]: full-structure relaxation done "
                                         f"({len(final_structure)-n_surf} adsorbate atoms relaxed).")
                     except Exception as e:
                         logger.warning(f"BO Reconstruction [{idx}]: relaxation failed ({e}); "
                                        f"keeping unrelaxed placement.")

                 # Store the placed molecule indices and their formulas for reference energy calculation
                 placed_molecule_formulas = []
                 for mol_idx in placed_mol_indices:
                     mol_template = self._bo_absorbate_conformations[mol_idx]['molecule']
                     try:
                         mol_formula = elements_to_formula(mol_template.get_chemical_symbols())
                         placed_molecule_formulas.append(mol_formula)
                     except Exception as e:
                         logger.debug(f"BO Reconstruction [{idx}]: Could not extract formula for mol_idx {mol_idx}: {e}")
                         placed_molecule_formulas.append(None)

                 last_conf = self._bo_absorbate_conformations[placed_mol_indices[-1]] if placed_mol_indices else {}
                 _all_confs = [self._bo_absorbate_conformations[i] for i in placed_mol_indices]
                 optimized_candidates.append({
                     'structure': final_structure,
                     'policy': last_conf.get('policy'),
                     'anchor_element': last_conf.get('anchor_element'),
                     'enantiomer': '/'.join(c.get('enantiomer', 'unknown') for c in _all_confs),
                     'protonation': '/'.join(c.get('protonation', 'unknown') for c in _all_confs),
                     'n_molecules': n_molecules_reconstruct,
                     'placed_molecule_indices': placed_mol_indices,
                     'placed_molecule_formulas': placed_molecule_formulas,
                 })
                 logger.info(f"BO Reconstruction [{idx}]: ✓ Successfully reconstructed candidate with {n_molecules_reconstruct} molecules, "
                             f"enantiomer={last_conf.get('enantiomer','?')}, protonation={last_conf.get('protonation','?')}, "
                             f"formulas={placed_molecule_formulas}.")
            else:
                 logger.info(f"BO Reconstruction [{idx}]: ✗ Failed reconstruction (valid_structure=False).")

            random.setstate(temp_random_state) # Restore random state
        
        logger.info(f"Generated {len(optimized_candidates)} candidate structures via Bayesian Optimization.")
        return optimized_candidates

    def _check_training_data_n_molecules_range(self) -> Optional[Tuple[int, int]]:
        """
        Checks the range of n_molecules (fragments per structure) in the training data.
        
        Returns
        -------
        Optional[Tuple[int, int]]
            (min_n_molecules, max_n_molecules) found in training data, or None if unavailable
        """
        try:
            # Try to extract n_molecules from results_for_generation
            if hasattr(self, 'results_for_generation') and self.results_for_generation:
                n_mols = []
                for result in self.results_for_generation:
                    if isinstance(result, dict):
                        # Check various possible keys where n_molecules might be stored
                        n_mol = (result.get('n_fragments') or  # Primary key (set in pipeline.py line 203)
                                result.get('n_molecules') or  # Alternative names
                                result.get('num_molecules') or 
                                result.get('n_adsorbates'))
                        if n_mol is not None:
                            n_mols.append(int(n_mol))
                
                if len(n_mols) > 0:
                    min_n = int(min(n_mols))
                    max_n = int(max(n_mols))
                    logger.info(f"✓ Training data n_molecules range: {min_n} to {max_n} ({len(n_mols)} samples)")
                    return (min_n, max_n)
                else:
                    logger.warning(f"Could not extract n_molecules values from training data ({len(self.results_for_generation)} systems)")
                    return None
            else:
                logger.warning(f"No results_for_generation data available to check n_molecules range")
                return None
        
        except Exception as e:
            logger.warning(f"Error checking training data n_molecules range: {e}")
            return None

    def bayesian_optimize_structures_iterative(self, available_surfaces: List[Atoms], 
                                               absorbate_conformations: List[Dict[str, Any]], 
                                               n_iterations: int = 5) -> Tuple[List[Atoms], Dict[str, Any]]:
        """
        PHASE 3: Iterative Bayesian Optimization with uncertainty-guided discovery.
        
        Runs multiple iterations of BO, each learning from the previous best candidates.
        - Iteration 1: Exploitation (baseline) - find most stable structures
        - Iterations 2-5: Discovery mode - seek stable structures in uncertain regions (novel chemistry)
        
        Parameters
        ----------
        available_surfaces : List[Atoms]
            List of surface structures to place molecules on
        absorbate_conformations : List[Dict[str, Any]]
            List of adsorbate conformations to use
        n_iterations : int
            Number of discovery iterations (default: 5)
        
        Returns
        -------
        Tuple[List[Atoms], Dict[str, Any]]
            (final_candidates, discovery_summary)
        """
        logger.info("=" * 80)
        logger.info("PHASE 3: STARTING ITERATIVE BAYESIAN OPTIMIZATION FOR STRUCTURE DISCOVERY")
        logger.info("=" * 80)
        
        # CRITICAL: Check training data range for n_molecules
        training_n_molecules_range = self._check_training_data_n_molecules_range()
        config_n_min = self.full_config.structure.n_molecules_min
        config_n_max = self.full_config.structure.n_molecules_max
        
        # Validate and warn if generating outside training range
        if training_n_molecules_range:
            train_min, train_max = training_n_molecules_range
            logger.info(f"✓ Training data n_molecules range: {train_min} to {train_max}")
            
            # If training data has ONLY a single n_molecules value, enforce it
            if train_min == train_max:
                logger.warning(f"⚠️  IMPORTANT: Training data contains ONLY n_molecules={train_min}")
                logger.warning(f"   Models are specialized for n_molecules={train_min}")
                logger.warning(f"   Both E_total and E_ads predictions will be unreliable for n≠{train_min}")
                
                if config_n_min != train_min or config_n_max != train_min:
                    logger.error(f"❌ ENFORCING: Setting generation to n_molecules={train_min}")
                    logger.error(f"   Requested n_molecules_min={config_n_min}, n_molecules_max={config_n_max}")
                    logger.error(f"   This will be overridden to match training distribution")
                    # Force config to match training
                    self.full_config.structure.n_molecules_min = train_min
                    self.full_config.structure.n_molecules_max = train_min
                    logger.warning(f"✓ Generation will produce structures with exactly n_molecules={train_min} molecules per cell")
                else:
                    logger.info(f"✓ Generation config already matches training: n_molecules={train_min}")
            
            # General case: training has a range, but request is outside it
            elif config_n_max > train_max or config_n_min < train_min:
                logger.warning(f"⚠️  DISTRIBUTION SHIFT WARNING!")
                logger.warning(f"   Training data: n_molecules = {train_min} to {train_max}")
                logger.warning(f"   Requested generation: n_molecules = {config_n_min} to {config_n_max}")
                
                # If requesting ONLY outside training range: disable
                if config_n_min > train_max or config_n_max < train_min:
                    logger.error(f"❌ GENERATION BLOCKED: Requested range completely outside training range!")
                    logger.error(f"   Training only has n_molecules = {train_min} to {train_max}")
                    logger.error(f"   Cannot reliably generate n_molecules = {config_n_min} to {config_n_max}")
                    raise ValueError(f"Generation range {config_n_min}-{config_n_max} outside training range {train_min}-{train_max}")
                
                # If requesting partially outside: warn and clip
                if config_n_min < train_min or config_n_max > train_max:
                    new_n_min = max(config_n_min, train_min)
                    new_n_max = min(config_n_max, train_max)
                    logger.warning(f"   Clipping to safe range: {new_n_min} to {new_n_max}")
                    logger.warning(f"   ⚠️  Predictions for n outside {train_min}-{train_max} may have HIGH UNCERTAINTY!")
                    # Update config for this run
                    self.full_config.structure.n_molecules_min = new_n_min
                    self.full_config.structure.n_molecules_max = new_n_max
        else:
            logger.warning(f"⚠️  Could not determine training data n_molecules range")
            logger.warning(f"   Proceeding with requested range {config_n_min} to {config_n_max}")
            logger.warning(f"   Predictions may have high uncertainty outside training distribution!")
        
        logger.info(f"Strategy: Iteration 1 = Exploitation (baseline, explore n_molecules)")
        logger.info(f"          Iterations 2-{n_iterations} = Discovery (fix to optimal n_molecules)")
        logger.info("=" * 80)
        
        all_candidates_per_iteration = []  # Store results from all iterations
        self.discovery_progress = []
        optimal_n_molecules = None  # Will be determined after iteration 1
        
        for iteration_num in range(1, n_iterations + 1):
            logger.info("")
            logger.info("╔" + "═" * 78 + "╗")
            
            self.discovery_iteration = iteration_num
            
            # Initialize call counter for exploration mode in iteration 1
            if iteration_num == 1:
                self._bo_call_count = 0
            
            # After iteration 1: determine optimal n_molecules and fix for remaining iterations
            if iteration_num == 2 and optimal_n_molecules is not None:
                logger.info(f"║ ITERATION {iteration_num}/{n_iterations}: DISCOVERY (fixed to optimal n={optimal_n_molecules})")
                logger.info("╚" + "═" * 78 + "╝")
            elif iteration_num == 1:
                logger.info(f"║ ITERATION {iteration_num}/{n_iterations}: EXPLOITATION (exploring n_molecules)")
                logger.info("╚" + "═" * 78 + "╝")
            else:
                logger.info(f"║ ITERATION {iteration_num}/{n_iterations}: DISCOVERY (fixed to optimal n={optimal_n_molecules})")
                logger.info("╚" + "═" * 78 + "╝")
            
            # Run BO for this iteration - this returns candidate dicts
            candidates_raw = self.bayesian_optimize_structures(available_surfaces, absorbate_conformations)
            
            # Predict energies for candidates
            if candidates_raw:
                candidates_with_predictions = self.predict_candidates_stability(candidates_raw)
                
                # Store predictions with structures for analysis
                all_candidates_per_iteration.append(candidates_with_predictions)
                
                # Extract best candidate from this iteration
                if candidates_with_predictions:
                    # Find minimum E_ads (most stable)
                    best_for_iter = None
                    best_e_ads = float('inf')
                    for struct_dict, predictions in candidates_with_predictions:
                        e_ads = predictions.get('adsorption_energy', float('inf'))
                        if e_ads < best_e_ads:
                            best_e_ads = e_ads
                            best_for_iter = (struct_dict, predictions)
                    
                    if best_for_iter:
                        self.discovery_progress.append({
                            'iteration': iteration_num,
                            'best_e_ads': best_e_ads,
                            'best_uncertainty': best_for_iter[1].get('adsorption_energy_uncertainty', 0.0),
                            'n_candidates': len(candidates_with_predictions)
                        })
                        logger.info(f"Iteration {iteration_num} best: E_ads = {best_e_ads:.4f} eV")
                        
                        # ADAPTIVE: After iteration 1, determine optimal n_molecules and fix for remaining iterations
                        if iteration_num == 1:
                            # Analyze n_molecules distribution after first iteration
                            n_mol_stats = {}
                            for struct_dict, predictions in candidates_with_predictions:
                                n_mol = struct_dict.get('n_molecules', 1)
                                e_ads = predictions.get('adsorption_energy', float('inf'))
                                
                                # Only count STABLE candidates (E_ads < 0) for determining optimal count
                                if e_ads < 0:  # STABLE
                                    if n_mol not in n_mol_stats:
                                        n_mol_stats[n_mol] = {'e_ads': [], 'stable_count': 0}
                                    n_mol_stats[n_mol]['e_ads'].append(e_ads)
                                    n_mol_stats[n_mol]['stable_count'] += 1
                            
                            if n_mol_stats:  # Only proceed if we have stable candidates
                                # Find n_molecules with best (lowest) mean E_ads among STABLE ones
                                best_mean_e_ads = float('inf')
                                for n_mol, stats in n_mol_stats.items():
                                    mean_e_ads = np.mean(stats['e_ads'])
                                    stable_pct = (stats['stable_count'] / len(candidates_with_predictions)) * 100
                                    logger.info(f"  n={n_mol}: {stats['stable_count']} stable ({stable_pct:.1f}%), mean E_ads={mean_e_ads:.4f} eV")
                                    
                                    if mean_e_ads < best_mean_e_ads:
                                        best_mean_e_ads = mean_e_ads
                                        optimal_n_molecules = n_mol
                                
                                if optimal_n_molecules:
                                    logger.info(f"⭐ OPTIMAL MOLECULE COUNT SELECTED: n_molecules={optimal_n_molecules}")
                                    logger.info(f"   Mean E_ads for n={optimal_n_molecules}: {best_mean_e_ads:.4f} eV")
                                    logger.info(f"   Iterations 2-{n_iterations} will focus on n={optimal_n_molecules}")
                                    # Fix n_molecules for iterations 2+
                                    self.full_config.structure.n_molecules_min = optimal_n_molecules
                                    self.full_config.structure.n_molecules_max = optimal_n_molecules
                            else:
                                logger.warning(f"⚠️  NO STABLE CANDIDATES found in iteration 1!")
                                logger.warning(f"   All {len(candidates_with_predictions)} candidates are unstable (E_ads >= 0)")
                                logger.warning(f"   Keeping full range {self.full_config.structure.n_molecules_min}-{self.full_config.structure.n_molecules_max} for exploration")

                        
                        # Early stopping: Check if converged (improvement < 0.05 eV for 2 consecutive iterations)
                        if len(self.discovery_progress) >= 3:
                            prev_best = self.discovery_progress[-2]['best_e_ads']
                            curr_best = self.discovery_progress[-1]['best_e_ads']
                            improvement = prev_best - curr_best  # Negative = getting worse
                            if abs(improvement) < 0.05:
                                logger.info(f"⚠️  Convergence detected: |ΔE_ads| = {abs(improvement):.4f} eV < 0.05 eV threshold")
                                logger.info(f"    Discovery has plateaued. Remaining iterations may show diminishing returns.")
            else:
                logger.warning(f"Iteration {iteration_num}: No candidates generated by BO")
        
        # Analyze molecule count across all iterations
        logger.info("")
        logger.info("=" * 80)
        logger.info("PHASE 3: MOLECULE COUNT ANALYSIS")
        logger.info("=" * 80)
        
        mol_count_analysis = self._analyze_molecule_counts(all_candidates_per_iteration)
        
        # Final selection: Take top N candidates overall (best E_ads across all iterations)
        logger.info("")
        logger.info("=" * 80)
        logger.info("PHASE 3: FINAL CANDIDATE SELECTION (Best across all iterations)")
        logger.info("=" * 80)
        
        all_candidates_flat = []
        for candidates_iter in all_candidates_per_iteration:
            all_candidates_flat.extend(candidates_iter)

        # Geometry validation pre-filter: reject candidates with atomic clashes,
        # distorted bonds, or bad Au-S distances BEFORE energy ranking.
        # This ensures the reported "best" structures are physically valid.
        _validator = GeometryValidator()
        try:
            _z_min = self.ml_config.bayesian_optimization.dimensions.z_min
            _z_max = self.ml_config.bayesian_optimization.dimensions.z_max
        except AttributeError:
            _z_min, _z_max = 2.0, 4.0
        try:
            _anchor_el = list({el for ads in self.full_config.ml.adsorbates for el in ads.anchor_element})
        except AttributeError:
            _anchor_el = ['S']

        geom_valid_candidates = []
        n_geom_rejected = 0
        for cand_tuple in all_candidates_flat:
            struct_dict, pred_dict = cand_tuple
            structure = struct_dict.get('structure')
            if structure is not None:
                is_valid, reason = _validator.validate_structure(
                    structure, anchor_element=_anchor_el,
                    z_min=_z_min, z_max=_z_max
                )
                if is_valid:
                    geom_valid_candidates.append(cand_tuple)
                else:
                    n_geom_rejected += 1
                    logger.debug(f"PHASE 3 geometry pre-filter: rejected — {reason}")
            else:
                geom_valid_candidates.append(cand_tuple)

        logger.info(
            f"PHASE 3 geometry pre-filter: {len(geom_valid_candidates)} valid, "
            f"{n_geom_rejected} rejected from {len(all_candidates_flat)} total"
        )
        all_candidates_flat = geom_valid_candidates

        # Sort by E_ads (most negative = best)
        all_candidates_flat.sort(key=lambda x: x[1].get('adsorption_energy', float('inf')))

        # Use config value for number of best candidates to return
        n_best = self.ml_config.n_best_candidates
        final_candidates = all_candidates_flat[:n_best]
        logger.info(f"Selected top {n_best} best candidates from {len(geom_valid_candidates)} geometry-valid")
        
        if final_candidates:
            e_ads_best = final_candidates[0][1].get('adsorption_energy', float('inf'))
            logger.info(f"Final best E_ads across all iterations: {e_ads_best:.4f} eV")
        else:
            e_ads_best = float('inf')
            logger.warning("No candidates generated across all iterations!")
        
        # Create discovery summary
        discovery_summary = {
            'n_iterations': n_iterations,
            'discovery_progress': self.discovery_progress,
            'molecule_count_analysis': mol_count_analysis,
            'total_candidates_evaluated': len(all_candidates_flat),
            'convergence_status': 'plateau' if len(self.discovery_progress) >= 3 else 'running'
        }
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("PHASE 3: DISCOVERY COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total iterations: {n_iterations}")
        logger.info(f"Total candidates evaluated: {len(all_candidates_flat)}")
        if e_ads_best != float('inf'):
            logger.info(f"Final best E_ads: {e_ads_best:.4f} eV")
        else:
            logger.warning("No valid candidates generated")
        if mol_count_analysis:
            logger.info(f"Optimal molecule count: {mol_count_analysis.get('optimal_count', 'N/A')}")
        logger.info("=" * 80)
        
        return final_candidates, discovery_summary

    def _analyze_molecule_counts(self, all_candidates_per_iteration: List[List[Tuple]]) -> Dict[str, Any]:
        """
        Post-processes candidates to analyze which molecule counts are optimal for stability.
        
        Returns analysis showing: for each n_molecules count, what's the average E_ads?
        This helps users understand: "Should I use 1, 2, or 3 molecules per cell?"
        """
        logger.info("Analyzing molecule counts across all iterations...")
        
        mol_count_stats = {}
        
        for iteration_candidates in all_candidates_per_iteration:
            for struct_dict, predictions in iteration_candidates:
                structure = struct_dict['structure']
                n_atoms = len(structure)
                
                # Count molecules roughly (this is approximate - better would use fragmentation)
                # For now, use a heuristic based on structure size
                # More sophisticated: use the graceful_degradation info if stored
                
                # Extract from metadata if available
                n_molecules = struct_dict.get('n_molecules', None)
                
                if n_molecules is None:
                    # Fallback: estimate from structure
                    n_molecules = struct_dict.get('n_molecules_placed', 'unknown')
                
                e_ads = predictions.get('adsorption_energy', float('inf'))
                
                if n_molecules != 'unknown':
                    if n_molecules not in mol_count_stats:
                        mol_count_stats[n_molecules] = []
                    mol_count_stats[n_molecules].append(e_ads)
        
        # Calculate statistics per molecule count
        mol_analysis = {}
        for n_mol in sorted(mol_count_stats.keys()):
            energies = mol_count_stats[n_mol]
            if energies:
                mol_analysis[n_mol] = {
                    'count': len(energies),
                    'mean_e_ads': np.mean(energies),
                    'min_e_ads': min(energies),
                    'max_e_ads': max(energies),
                    'std_e_ads': np.std(energies)
                }
                logger.info(f"  n_molecules={n_mol}: count={len(energies)}, "
                          f"mean E_ads={np.mean(energies):.4f} eV, "
                          f"min={min(energies):.4f} eV, std={np.std(energies):.4f} eV")
        
        # Determine optimal count (highest proportion of stable structures)
        optimal_count = None
        best_stability_ratio = -1
        
        for n_mol, stats in mol_analysis.items():
            stable_count = sum(1 for e in mol_count_stats[n_mol] if e < 0)
            stability_ratio = stable_count / stats['count']
            if stability_ratio > best_stability_ratio:
                best_stability_ratio = stability_ratio
                optimal_count = n_mol
        
        if optimal_count is not None:
            logger.info(f"Optimal molecule count: n={optimal_count} "
                       f"({100*best_stability_ratio:.1f}% stable, mean E_ads={mol_analysis[optimal_count]['mean_e_ads']:.4f} eV)")
        
        return {
            'by_count': mol_analysis,
            'optimal_count': optimal_count,
            'best_stability_ratio': best_stability_ratio
        }



    def generate_candidate_structures(self) -> List[Dict[str, Any]]: # Changed return type to List[Dict[str,Any]]
        """
        Generates new candidate adsorbate-surface structures using random sampling.
        """
        logger.info(f"Using a pool of {len(self.available_surfaces)} unique surface configurations.")
        absorbate_conformations = self.absorbate_builder.generate_conformations(
            int(self.ml_config.n_candidates * 5),
            weights=self.fragment_selection_weights
        )
        
        candidates = []
        max_attempts = self.ml_config.n_candidates * 10 
        attempts_made = 0
        while len(candidates) < self.ml_config.n_candidates and attempts_made < max_attempts:
            attempts_made += 1
            try:
                base_surface = random.choice(self.available_surfaces).copy() 
                
                # get_surface_top_z_coordinate returns a float (z_coord)
                surface_top_z_coord = get_surface_top_z_coordinate(base_surface)
                # get_adsorption_sites_from_surface expects Atoms, so we use _get_surface_top_layer_atoms
                adsorption_sites = self.get_adsorption_sites_from_surface(_get_surface_top_layer_atoms(base_surface, self.full_config.structure))
                
                # C. Place Molecule
                structure_and_info, num_placed = self._create_random_structure(
                    base_surface, 
                    surface_top_z_coord, # Pass z_coord directly
                    adsorption_sites, 
                    absorbate_conformations, # Pass generated conformations
                )
                
                if structure_and_info and num_placed >= self.full_config.structure.n_molecules_min and num_placed <= self.full_config.structure.n_molecules_max:
                    # Store n_molecules info with the candidate
                    structure_and_info['n_molecules'] = num_placed
                    candidates.append(structure_and_info)
                    logger.debug(f"Successfully generated candidate {len(candidates)}/{self.ml_config.n_candidates} (attempt {attempts_made}, n_molecules={num_placed})")
                else:
                    logger.debug(f"Skipping candidate (attempt {attempts_made}): Failed to place target number of molecules. Placed {num_placed}.")
                    
            except Exception as e:
                logger.warning(f"Error generating candidate (attempt {attempts_made}): {e}", exc_info=True)
                continue

        if len(candidates) < self.ml_config.n_candidates:
            logger.warning(f"Could only generate {len(candidates)}/{self.ml_config.n_candidates} valid structures after {attempts_made} attempts.")
        else:
            logger.info(f"Successfully generated {len(candidates)} candidate structures via random sampling.")
        return candidates

    def get_adsorption_sites_from_surface(self, surface: Atoms) -> List[np.ndarray]:
        """
        Identifies potential high-symmetry adsorption sites on a given surface
        using pymatgen's `AdsorbateSiteFinder`.
        """
        pmg_structure = AseAtomsAdaptor.get_structure(surface)
        asf = AdsorbateSiteFinder(pmg_structure)
        ads_sites_dict = asf.find_adsorption_sites()

        # Get top z-coordinate of the surface
        if len(surface) > 0:
            top_z = max(surface.positions[:, 2])
        else:
            top_z = 0

        # Convert pymatgen sites to numpy coords
        adsorption_sites = []
        for site_list in ads_sites_dict.values():
            for site in site_list:
                coords = site.coords if not isinstance(site, np.ndarray) else site
                coords[2] = top_z
                adsorption_sites.append(coords)
        
        return adsorption_sites

    def _create_random_structure(
            self,
            surface: Atoms,
            surface_top_z_coord,
            adsorption_sites: List[np.ndarray],
            absorbate_conformations: List[Dict[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], int]:
        """
        Create a random structure with proper anchoring and balanced fragment replication.
        Iteratively places molecules up to n_molecules_max and saves the last valid structure.
        """
        structure = surface.copy()
        tolerance = self.full_config.analysis.fragmentation.tolerance_bond_cutoff
        max_attempts_per_mol = 20
        surface_top_z: float = float(surface_top_z_coord)

        def try_place_anchor(mol: Atoms, current_structure: Atoms, anchor_elements: List[str]) -> Optional[Atoms]:
            mol_symbols_list = mol.get_chemical_symbols()
            original_mol_positions = mol.positions.copy()
            try:
                potential_anchor_indices = [i for i, el in enumerate(mol_symbols_list) if el in anchor_elements]
                if not potential_anchor_indices:
                    return None
                # Use lowest anchor atom for initial XY alignment
                anchor_idx_xy = potential_anchor_indices[int(np.argmin(mol.positions[np.array(potential_anchor_indices), 2]))]
            except (StopIteration, ValueError):
                return None

            anchor_symbol = mol_symbols_list[anchor_idx_xy]
            sites_to_try = random.sample(adsorption_sites, min(len(adsorption_sites), 5)) if adsorption_sites else \
                           [np.array([random.uniform(0, surface.cell[0,0]), random.uniform(0, surface.cell[1,1]), surface_top_z])]

            surface_top_layer_atoms = _get_surface_top_layer_atoms(surface, self.full_config.structure)

            for site in sites_to_try:
                mol.positions = original_mol_positions.copy()
                translation_xy = site[:2] - mol.positions[anchor_idx_xy, :2]
                mol.translate(np.append(translation_xy, 0.0))

                for _ in range(30):
                    rotated_mol = mol.copy()
                    # Random Euler rotation (Z-Y-Z), matching BO placement convention
                    rotated_mol.rotate(random.uniform(0, 360), 'z', center='COM')
                    rotated_mol.rotate(random.uniform(0, 360), 'y', center='COM')
                    rotated_mol.rotate(random.uniform(0, 360), 'z', center='COM')

                    # Re-identify lowest anchor atom after rotation
                    anchor_z_after = rotated_mol.positions[np.array(potential_anchor_indices), 2]
                    anchor_idx_rot = potential_anchor_indices[int(np.argmin(anchor_z_after))]
                    anchor_min_z = rotated_mol.positions[anchor_idx_rot, 2]

                    # Reject upside-down: non-anchor heavy atoms must not be below anchor
                    non_anch_heavy_z = [rotated_mol.positions[j, 2] for j, sym in enumerate(mol_symbols_list)
                                        if sym not in anchor_elements and sym != 'H']
                    if non_anch_heavy_z and min(non_anch_heavy_z) < anchor_min_z - 0.05:
                        continue

                    if not len(surface_top_layer_atoms):
                        continue
                    distances_to_site = np.linalg.norm(surface_top_layer_atoms.positions[:, :2] - site[:2], axis=1)
                    closest_surf_atom_idx = int(np.argmin(distances_to_site))
                    closest_surf_atom_symbol = surface_top_layer_atoms[closest_surf_atom_idx].symbol
                    closest_surf_atom_z = surface_top_layer_atoms.positions[closest_surf_atom_idx, 2]

                    bond_length = get_covalent_bond_cutoff(anchor_symbol, closest_surf_atom_symbol, tolerance) or 2.0
                    target_anchor_z = closest_surf_atom_z + bond_length
                    z_shift = target_anchor_z - rotated_mol.positions[anchor_idx_rot, 2]
                    rotated_mol.translate([0, 0, z_shift])
                    rotated_mol.wrap()

                    if not self._is_collision(current_structure, rotated_mol):
                        return rotated_mol
            return None

        mols_to_place_pool = [conf for conf in absorbate_conformations if conf['molecule']]
        if not mols_to_place_pool:
            logger.warning("No fragments available to place.")
            return None, 0

        last_successful_structure = None
        last_successful_num_placed = 0
        last_mol_info = None
        placed_molecule_formulas = []
        placed_mol_infos = []
        current_combined_structure = structure.copy()
        
        for i in range(self.full_config.structure.n_molecules_max):
            placed_this_mol = False
            for _ in range(max_attempts_per_mol):
                mol_info = random.choice(mols_to_place_pool)
                original_mol_atoms = mol_info['molecule'].copy()
                policy = mol_info.get('policy', 'any')
                anchor_elements = mol_info.get('anchor_element')

                is_gas_phase = (policy == 'gas_phase') or (policy == 'any' and random.random() < 0.5)

                if not is_gas_phase:
                    # Adsorbed placement
                    if anchor_elements:
                        placed_mol = try_place_anchor(original_mol_atoms, current_combined_structure, anchor_elements)
                        if placed_mol:
                            current_combined_structure.extend(placed_mol)
                            placed_this_mol = True
                            break
                    else: # Adsorbed, but no anchor elements
                        rand_x = random.uniform(0, structure.cell[0, 0])
                        rand_y = random.uniform(0, structure.cell[1, 1])
                        z_gap = random.uniform(self.ml_config.bayesian_optimization.dimensions.z_min, self.ml_config.bayesian_optimization.dimensions.z_max)
                        
                        original_mol_atoms.center()
                        original_mol_atoms.translate([rand_x, rand_y, surface_top_z + z_gap])
                        original_mol_atoms.wrap()
                        
                        if not self._is_collision(current_combined_structure, original_mol_atoms):
                            current_combined_structure.extend(original_mol_atoms)
                            placed_this_mol = True
                            break
                else: # Gas phase placement
                    rand_x = random.uniform(0, structure.cell[0, 0])
                    rand_y = random.uniform(0, structure.cell[1, 1])
                    mol_lowest_z = np.min(original_mol_atoms.positions[:, 2])

                    z_gap = random.uniform(self.ml_config.bayesian_optimization.dimensions.z_min_gas, self.ml_config.bayesian_optimization.dimensions.z_max_gas)
                    
                    target_lowest_z = surface_top_z + z_gap
                    shift_z = target_lowest_z - mol_lowest_z
                    current_com = original_mol_atoms.get_center_of_mass()
                    shift_x = rand_x - current_com[0]
                    shift_y = rand_y - current_com[1]
                    
                    original_mol_atoms.translate([shift_x, shift_y, shift_z])
                    original_mol_atoms.wrap()

                    if not self._is_collision(current_combined_structure, original_mol_atoms):
                        current_combined_structure.extend(original_mol_atoms)
                        placed_this_mol = True
                        break
            
            if placed_this_mol:
                try:
                    mol_formula = elements_to_formula(mol_info['molecule'].get_chemical_symbols())
                    placed_molecule_formulas.append(mol_formula)
                except Exception as e:
                    logger.debug(f"Could not extract formula for placed molecule: {e}")
                    placed_molecule_formulas.append(None)
                placed_mol_infos.append(mol_info)

                if (i + 1) >= self.full_config.structure.n_molecules_min:
                    last_successful_structure = current_combined_structure.copy()
                    last_successful_num_placed = i + 1
                    last_mol_info = mol_info
            else:
                # Only break if we haven't met the minimum requirement yet
                if (i + 1) < self.full_config.structure.n_molecules_min:
                    break
                # If minimum is met, we can return the current structure

        if last_successful_structure:
            mol_formula = elements_to_formula(last_mol_info['molecule'].get_chemical_symbols())

            _infos = placed_mol_infos[:last_successful_num_placed]
            return {
                'structure': last_successful_structure,
                'policy': last_mol_info['policy'],
                'anchor_element': last_mol_info['anchor_element'],
                'molecule_formula': mol_formula,
                'enantiomer': '/'.join(m.get('enantiomer', 'unknown') for m in _infos),
                'protonation': '/'.join(m.get('protonation', 'unknown') for m in _infos),
                'placed_molecule_formulas': placed_molecule_formulas[:last_successful_num_placed],
            }, last_successful_num_placed

        return None, 0

    def predict_candidates_stability(self, candidates: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Atoms], Dict[str, float]]]:
        """
        Predicts the total and adsorption energies for a list of generated
        candidate structures using the pre-trained machine learning models.

        Parameters
        ----------
        candidates : List[Atoms]
            A list of ASE Atoms objects, where each object represents a
            generated candidate adsorbate-surface structure.

        Raises
        ------
        ValueError
            If predictor models (`predictor_total`, `predictor_ads`) or
            feature extraction parameters (`master_elements`, `master_pair_keys`,
            `feature_scaler`) are not initialized in the `MLGenerator`.

        Returns
        -------
        List[Tuple[Dict[str, Atoms], Dict[str, float]]]
            A list of tuples, where each tuple contains:
            - A dictionary `{"structure": Atoms}` for the candidate structure.
            - A dictionary of predicted properties:
              `{"total_energy": float, "total_energy_uncertainty": float,
               "adsorption_energy": float, "adsorption_energy_uncertainty": float}`.
            Returns an empty list if no features can be extracted from candidates.
        """
        if self.predictor_total is None or self.predictor_ads is None:
            raise ValueError("Predictor models not initialized in MLGenerator.")
        if self.master_elements is None or self.master_pair_keys is None or self.feature_scaler is None:
            raise ValueError("Feature extraction parameters (master_elements, master_pair_keys, feature_scaler) not initialized in MLGenerator.")

        raw_feature_vectors = []
        valid_candidates_structures_info = [] # Store candidate info (structure, com, dipole)
        
        for i, cand_data in enumerate(candidates):
            system_name = f"generated_candidate_{i}" # Generate a dummy name
            cand_structure = cand_data['structure']
            anchor_elements_for_mol = cand_data.get('anchor_element', None) # Get anchor_element from dict

            # Call the standalone feature extraction function
            X_new_scaled_from_extractor, processed_structure, _, centers_of_mass, dipole_moments_vec = extract_structural_features_from_MLgenerated_structure(
                {"structure": cand_structure, "name": system_name}, # Pass dictionary with structure and name
                self.ml_config, self.full_config, # Changed system_config to full_config
                self.master_elements, self.master_pair_keys, self.feature_scaler,
                anchor_elements_for_mol=anchor_elements_for_mol # Pass anchor elements
            )
            if X_new_scaled_from_extractor is not None:
                # Apply PCA if a model is present
                if self.pca_model:
                    X_new_scaled_final = self.pca_model.transform(X_new_scaled_from_extractor)
                elif self.selector:
                    X_new_scaled_final = self.selector.transform(X_new_scaled_from_extractor)
                else:
                    X_new_scaled_final = X_new_scaled_from_extractor
                
                raw_feature_vectors.append(X_new_scaled_final[0]) # extract the single row
                # Store the structure and its associated info, including n_molecules and molecule formulas
                valid_candidates_structures_info.append({
                    "structure": cand_structure,
                    "centers_of_mass": centers_of_mass,
                    "dipole_moment_vectors": dipole_moments_vec,
                    "n_molecules": cand_data.get('n_molecules', 1),
                    "molecule_formula": cand_data.get('molecule_formula', None),
                    "placed_molecule_formulas": cand_data.get('placed_molecule_formulas', None),
                    "enantiomer": cand_data.get('enantiomer', 'unknown'),
                    "protonation": cand_data.get('protonation', 'unknown'),
                })

        if not raw_feature_vectors:
            logger.error("No features extracted from generated candidates for prediction.")
            return []

        X_new_scaled_batch = np.array(raw_feature_vectors)

        # 1. Predict total energy and adsorption energy
        # Handle both single predictions (scalar) and batch (array)
        total_preds_raw, total_unc_raw = self.predictor_total.predict_ensemble(X_new_scaled_batch, return_uncertainty=True)
        ads_preds_raw, ads_unc_raw = self.predictor_ads.predict_ensemble(X_new_scaled_batch, return_uncertainty=True)
        
        # Ensure they're always arrays
        if np.isscalar(total_preds_raw):
            total_preds = np.array([total_preds_raw])
            total_unc = np.array([total_unc_raw])
            ads_preds = np.array([ads_preds_raw])
            ads_unc = np.array([ads_unc_raw])
        else:
            total_preds = total_preds_raw
            total_unc = total_unc_raw
            ads_preds = ads_preds_raw
            ads_unc = ads_unc_raw
        
        # OPTION 1 FIX: Hybrid approach for best of both worlds
        # ────────────────────────────────────────────────────
        # For E_ads VALUE: Calculate from E_total (thermodynamic consistency)
        # For E_ads UNCERTAINTY: Use E_ads model uncertainty (much more reliable!)
        #
        # Why this works:
        # - E_ads value from E_total ensures: ΔE_total = ΔE_ads (physics-based)
        # - E_ads uncertainty from E_ads model: trained for relative energies (better!)
        # - E_total uncertainty too high (0.69 eV) because absolute energies are hard
        # - E_ads uncertainty much lower (0.24 eV) because differences are easier
        #
        # KEY FIX: Use molecule-specific reference energies
        # - Surface reference: fixed (same for all)
        # - Per-molecule reference: use actual molecule formula, multiply by n_molecules
        # - Formula: E_ads = E_total - E_surface_ref - (n_molecules × E_mol_ref[formula])
        
        candidate_predictions = []
        
        # 2. Pair structures with their predictions
        for i, structure_data in enumerate(valid_candidates_structures_info):
            # Get n_molecules and placed molecule formulas for this candidate
            n_molecules = structure_data.get("n_molecules", 1)
            placed_molecule_formulas = structure_data.get("placed_molecule_formulas", None)
            molecule_formula = structure_data.get("molecule_formula", None)
            
            # Calculate combined reference energy
            # If we have placed_molecule_formulas, sum up actual formulas for each molecule
            # Otherwise, fall back to old behavior (n * same formula)
            if placed_molecule_formulas and len(placed_molecule_formulas) == n_molecules:
                # Sum reference energy for each placed molecule individually
                combined_ref = self.reference_surface_energy
                for mol_formula in placed_molecule_formulas:
                    if mol_formula and mol_formula in self.reference_adsorbate_energies:
                        combined_ref += self.reference_adsorbate_energies[mol_formula]
                    else:
                        # Fallback to average if formula not found
                        if self.reference_adsorbate_energies:
                            combined_ref += np.mean(list(self.reference_adsorbate_energies.values()))
            else:
                # Fallback: assume all molecules are the same type
                if molecule_formula and molecule_formula in self.reference_adsorbate_energies:
                    mol_ref_energy = self.reference_adsorbate_energies[molecule_formula]
                else:
                    # Fallback to average if formula not found
                    if self.reference_adsorbate_energies:
                        mol_ref_energy = np.mean(list(self.reference_adsorbate_energies.values()))
                    else:
                        mol_ref_energy = 0.0
                combined_ref = self.reference_surface_energy + (n_molecules * mol_ref_energy)
            
            # Calculate E_ads from E_total predictions (for consistency)
            ads_preds_calc_value = total_preds[i] - combined_ref
            
            # DEBUG logging for energy calculations
            formula_str = str(placed_molecule_formulas) if placed_molecule_formulas else molecule_formula
            logger.debug(f"Candidate {i}: n_mol={n_molecules}, formulas={formula_str}, "
                        f"combined_ref={combined_ref:.4f}, E_total={total_preds[i]:.4f}, E_ads={ads_preds_calc_value:.4f}")
            
            candidate_predictions.append(
                (structure_data, # This now contains structure, com, dipole
                 {
                    'total_energy': float(total_preds[i]),
                    'total_energy_uncertainty': float(total_unc[i]),
                    'adsorption_energy': float(ads_preds_calc_value),  # VALUE from E_total (consistent!)
                    'adsorption_energy_uncertainty': float(ads_unc[i]),
                })
            )
            
        return candidate_predictions

    def select_best_candidates(self, candidates_with_predictions: List[Tuple[Dict[str, Atoms], Dict[str, float]]]) -> List[Tuple[Dict[str, Atoms], Dict[str, float]]]:
        """
        Selects a specified number of the "best" candidate structures based on
        their predicted adsorption energies and a stability threshold.
        If no candidates meet the stability threshold, a fallback mechanism
        selects the lowest energy candidates available.

        Parameters
        ----------
        candidates_with_predictions : List[Tuple[Dict[str, Atoms], Dict[str, float]]]
            A list of tuples, where each tuple contains a candidate structure
            and its predicted properties (as returned by `predict_candidates_stability`).

        Returns
        -------
        List[Tuple[Dict[str, Atoms], Dict[str, float]]]
            A list of selected candidate structures along with their predictions.
            The list is sorted by adsorption energy (most stable first).
            Returns an empty list if no candidates are available.
        """
        logger.info("Selecting best candidates based on stability predictions...")
        
        threshold = self.ml_config.stability_threshold
        n_best = self.ml_config.n_best_candidates
        
        # Use uncertainty-aware scoring if available
        use_uncertainty = all(
            'adsorption_energy_uncertainty' in pred
            for _, pred in candidates_with_predictions
        )

        # Selection score (LOWER = better), consistent with the CORRECTED BO
        # exploitation objective: reward stability (2.0*E_ads), penalise the
        # now-OOD-aware uncertainty (0.5*sigma), and strongly penalise
        # predictions that extrapolate beyond the training adsorption-energy
        # range — the regime where the DFT validation found 5-11 eV errors and
        # 6/10 "stable" predictions were actually unbound. This replaces the old
        # `uncertainty - E_ads/5.0` ranking, which the author had already flagged
        # as wrong (it prioritised confidence over stability and selected
        # "confident" candidates at +1.4 eV).
        def _selection_score(pred):
            ads = pred['adsorption_energy']
            unc = pred.get('adsorption_energy_uncertainty', 0.0)
            penalty = 0.0
            pa = getattr(self, 'predictor_ads', None)
            if pa is not None and getattr(pa, 'y_train_min', None) is not None:
                span = pa.y_train_max - pa.y_train_min
                if ads < pa.y_train_min - 0.1 * span or ads > pa.y_train_max + 0.1 * span:
                    penalty = 5.0
            return 2.0 * ads + 0.5 * unc + penalty

        # 1. Identify "Stable" candidates (below threshold)
        stable_candidates = [
            (structure_dict, predictions) for structure_dict, predictions in candidates_with_predictions
            if predictions['adsorption_energy'] < threshold
        ]

        final_selection = []

        # 2. Logic Branch: Success vs Fallback
        if stable_candidates:
            # --- SUCCESS CASE ---
            logger.info(f"Found {len(stable_candidates)} candidates below stability threshold ({threshold} eV).")
            
            # Sort by BO objective (same metric used during optimization)
            # This ensures consistency: BO sought these regions, so prioritize them
            if use_uncertainty:
                logger.info("Scoring with uncertainty quantification (ensemble + OOD)...")
                stable_candidates.sort(key=lambda x: _selection_score(x[1]))
                logger.info("Candidates ranked by corrected objective: 2.0*E_ads + 0.5*sigma + extrapolation_penalty")
            else:
                # Sort by adsorption energy only (lowest/most negative is best)
                logger.info("Scoring by predicted energy only (no uncertainty available)")
                stable_candidates.sort(key=lambda x: x[1]['adsorption_energy'])
            
            # Take top N
            final_selection = stable_candidates[:n_best]
            
        else:
            # --- FALLBACK CASE (No stable systems) ---
            logger.warning("=" * 70)
            logger.warning(f"⚠️  NO candidates found below stability threshold ({threshold} eV)!")
            logger.warning("")
            logger.warning("IMPORTANT: This is NOT necessarily a bug.")
            logger.warning("")
            logger.warning("Generated structures are variations around training data.")
            logger.warning("If training data has low stability, generated will too.")
            logger.warning("")
            logger.warning(f"Selecting the top {n_best} lowest energy structures available.")
            logger.warning("Quality is assessed by prediction UNCERTAINTY (confidence):")
            logger.warning("  - Low uncertainty (< 0.2 eV): Model is confident (good)")
            logger.warning("  - High uncertainty (> 0.3 eV): Model is unsure (unreliable)")
            logger.warning("=" * 70)

            # Sort by BO objective (same metric used during optimization)
            # This ensures consistency: BO sought these regions, so prioritize them
            if use_uncertainty:
                logger.info("Fallback scoring with uncertainty quantification (ensemble + OOD)...")
                all_sorted = sorted(
                    candidates_with_predictions,
                    key=lambda x: _selection_score(x[1])
                )
            else:
                all_sorted = sorted(candidates_with_predictions, key=lambda x: x[1]['adsorption_energy'])
            
            # Take top N from the full list
            final_selection = all_sorted[:n_best]

        # 3. Log details of the best selection
        if final_selection:
            # Find actual min/max E_ads (best = lowest = most stable)
            ads_energies = [pred[1]['adsorption_energy'] for pred in final_selection]
            min_e = min(ads_energies)
            max_e = max(ads_energies)
            
            logger.info("")
            logger.info("=" * 70)
            logger.info(f"FINAL CANDIDATES SELECTED: {len(final_selection)}")
            logger.info("=" * 70)
            logger.info(f"Predicted Adsorption Energy Range: {min_e:.3f} to {max_e:.3f} eV")
            logger.info("")
            logger.info("What this means:")
            logger.info(f"  - BEST (lowest E_ads): {min_e:.3f} eV")
            if min_e < 0:
                logger.info("    ✓ Predicted STABLE (negative, favorable bonding)")
            elif min_e < 0.5:
                logger.info("    ~ Predicted marginally UNSTABLE (weak bonding)")
            else:
                logger.info("    ✗ Predicted UNSTABLE (positive, repulsive)")
            logger.info("")
            
            # Log uncertainty if available
            if use_uncertainty:
                uncertainties = [pred['adsorption_energy_uncertainty'] for _, pred in final_selection]
                mean_unc = np.mean(uncertainties)
                std_unc = np.std(uncertainties)
                logger.info(f"Prediction Uncertainties: {mean_unc:.4f} ± {std_unc:.4f} eV")
                logger.info("")
                if mean_unc < 0.2:
                    logger.info("  ✓ LOW uncertainty: Model is CONFIDENT about these predictions")
                elif mean_unc < 0.3:
                    logger.info("  ~ MODERATE uncertainty: Predictions are reasonable but not guaranteed")
                else:
                    logger.info("  ✗ HIGH uncertainty: Predictions are unreliable (out-of-distribution)")
            
            logger.info("")
            logger.info("Next steps:")
            logger.info("  1. Review POSCAR files in generated_structures/")
            logger.info("  2. Check candidates_summary.csv for all predicted values")
            logger.info("  3. Run DFT calculations to validate ML predictions")
            logger.info("=" * 70)
        else:
            logger.critical("No candidates available to select from.")

        return final_selection

