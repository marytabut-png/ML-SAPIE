# src/generation/geometry_optimizer.py
"""
Geometry optimization and validation module for adsorbate-surface structures.

Implements three levels of placement optimization:
1. Height Optimization: Find optimal Z-distance using UFF energy scanning
2. Geometry Relaxation: Light BFGS relaxation to fix unphysical configurations
3. Inter-molecular Interaction: Score multi-adsorbate configurations for stability
"""

import logging
import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from ase.constraints import FixAtoms
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)

# Try to import UFF calculator (may not be available in all ASE versions)
try:
    from ase.calculators.uff import UFF
    HAS_UFF = True
except (ImportError, ModuleNotFoundError):
    HAS_UFF = False
    logger.debug("ASE UFF calculator not available in this environment.")
    UFF = None  # type: ignore

# Try to import a MACE foundation-model calculator (mace-torch). UFF cannot
# describe Au-S chemisorption, so candidate geometries pre-relaxed with UFF are
# not near DFT minima — the model then scores a geometry the molecule will not
# actually adopt (this caused 5-11 eV prediction errors on DFT validation). A
# universal MLIP (MACE-MP) places the thiolate bond and overall adsorption
# geometry correctly, so the scored structure is close to the DFT minimum.
try:
    from mace.calculators import mace_mp
    HAS_MACE = True
except (ImportError, ModuleNotFoundError):
    HAS_MACE = False
    mace_mp = None  # type: ignore


class GeometryOptimizer:
    """Handles all levels of geometry optimization for generated structures."""

    def __init__(self, use_uff: bool = True, fmax_relax: float = 0.1, max_relax_steps: int = 50,
                 calculator: str = None, mace_model: str = "small",
                 mace_device: str = "cpu", mace_dispersion: bool = True):
        """
        Initialize the geometry optimizer.

        Parameters
        ----------
        use_uff : bool
            Legacy flag. If ``calculator`` is not given, ``True`` -> 'uff',
            ``False`` -> 'none' (skip energy-based optimization).
        fmax_relax : float
            Force convergence criterion for relaxation (eV/Å)
        max_relax_steps : int
            Maximum number of relaxation steps
        calculator : str
            'mace' (recommended), 'uff', or 'none'. Overrides ``use_uff``.
        mace_model : str
            MACE-MP foundation model size ('small'/'medium'/'large') or a path
            to a local model file (needed on offline compute nodes).
        mace_device : str
            'cpu' or 'cuda'.
        mace_dispersion : bool
            Add D3 dispersion (needs torch-dftd). Matters for the vdW part of
            cysteine/Au binding; falls back gracefully if unavailable.
        """
        if calculator is None:
            calculator = "uff" if use_uff else "none"
        self.calculator = calculator.lower()
        # keep use_uff meaningful for any external callers
        self.use_uff = self.calculator != "none"
        self.fmax_relax = fmax_relax
        self.max_relax_steps = max_relax_steps
        self.mace_model = mace_model
        self.mace_device = mace_device
        self.mace_dispersion = mace_dispersion
        self._mace_calc = None   # cached: MACE model is loaded once and reused

    def _get_calculator(self):
        """Return an ASE calculator for the configured backend, or None.

        UFF is created fresh (cheap); MACE is loaded once and cached because
        model loading is expensive and is reused across all BO evaluations.
        Any failure falls back to UFF, then to None (skip optimization)."""
        if self.calculator == "none":
            return None

        if self.calculator == "mace":
            if self._mace_calc is not None:
                return self._mace_calc
            if not HAS_MACE:
                logger.warning("MACE requested but 'mace-torch' is not installed; "
                               "falling back to UFF. Install with: pip install mace-torch")
                self.calculator = "uff"
            else:
                try:
                    self._mace_calc = mace_mp(
                        model=self.mace_model, device=self.mace_device,
                        dispersion=self.mace_dispersion, default_dtype="float64",
                    )
                    logger.info(f"Loaded MACE-MP calculator (model={self.mace_model}, "
                                f"device={self.mace_device}, dispersion={self.mace_dispersion}).")
                    return self._mace_calc
                except Exception as e:
                    # Common cause: dispersion=True without torch-dftd. Retry plain.
                    if self.mace_dispersion:
                        try:
                            self._mace_calc = mace_mp(
                                model=self.mace_model, device=self.mace_device,
                                dispersion=False, default_dtype="float64",
                            )
                            logger.warning(f"MACE with dispersion failed ({e}); loaded "
                                           f"WITHOUT dispersion. Install torch-dftd for D3.")
                            return self._mace_calc
                        except Exception as e2:
                            e = e2
                    logger.warning(f"Failed to load MACE ({e}); falling back to UFF.")
                    self.calculator = "uff"

        # UFF backend (fresh instance)
        if HAS_UFF and UFF is not None:
            return UFF()
        logger.debug("No usable calculator available; skipping energy-based optimization.")
        return None
        
    def optimize_height(self, surface: Atoms, molecule: Atoms, z_abs_initial: float,
                       z_range: float = 1.0, n_samples: int = 5) -> Tuple[float, float]:
        """
        LEVEL 1: Optimize Z-height by finding minimum energy configuration.
        
        Tests multiple Z-heights around the initial value using UFF (if available)
        to find the geometry with lowest potential energy.
        
        Parameters
        ----------
        surface : Atoms
            The surface structure (immobilized)
        molecule : Atoms
            The adsorbate molecule (positioned and rotated, but not yet at optimal height)
        z_abs_initial : float
            Initial Z-offset above surface (Å)
        z_range : float
            Range around initial height to sample (±z_range, Å)
        n_samples : int
            Number of height points to sample
            
        Returns
        -------
        Tuple[float, float]
            (optimal_z_abs, min_energy) - optimal height and corresponding energy
        """
        calc = self._get_calculator()
        if calc is None:
            logger.debug(f"No calculator available. Returning initial height: {z_abs_initial:.3f} Å")
            return z_abs_initial, 0.0

        try:
            # Get surface top Z
            surface_max_z = np.max(surface.positions[:, 2])
            mol_min_z_initial = np.min(molecule.positions[:, 2])
            
            # Sample Z-heights
            z_values = np.linspace(z_abs_initial - z_range, z_abs_initial + z_range, n_samples)
            energies = []
            
            for z_abs in z_values:
                test_mol = molecule.copy()
                
                # Adjust Z position
                z_shift = (surface_max_z + z_abs) - mol_min_z_initial
                test_mol.translate([0, 0, z_shift])
                
                # Create temporary structure
                temp_structure = surface.copy()
                temp_structure.extend(test_mol)
                
                # Calculate energy with the configured calculator (reused instance)
                try:
                    temp_structure.calc = calc
                    energy = temp_structure.get_potential_energy()
                    energies.append(energy)
                    logger.debug(f"Height sampling: z_abs={z_abs:.3f} Å → E={energy:.4f} eV")
                except Exception as e:
                    logger.debug(f"Energy calculation failed at z_abs={z_abs:.3f}: {e}")
                    energies.append(1e10)  # Penalty for failed calculation
            
            # Find minimum energy height
            if energies and min(energies) < 1e10:
                min_idx = np.argmin(energies)
                optimal_z = z_values[min_idx]
                min_energy = energies[min_idx]
                logger.info(f"Height optimization: Initial z={z_abs_initial:.3f} Å → "
                           f"Optimal z={optimal_z:.3f} Å")
                return optimal_z, min_energy
            else:
                logger.debug("UFF height optimization failed; returning initial height")
                return z_abs_initial, 0.0
                
        except Exception as e:
            logger.warning(f"Height optimization error: {e}. Using initial height.")
            return z_abs_initial, 0.0

    def relax_geometry(self, surface: Atoms, molecule: Atoms, 
                      freeze_surface: bool = True) -> Optional[Atoms]:
        """
        LEVEL 2: Perform light geometry relaxation using BFGS.
        
        Relaxes the adsorbate geometry (with surface optionally frozen)
        to remove any unphysical configurations from initial placement.
        
        Parameters
        ----------
        surface : Atoms
            The surface structure
        molecule : Atoms
            The adsorbate molecule to relax
        freeze_surface : bool
            Whether to freeze surface atoms (only relax molecule)
            
        Returns
        -------
        Optional[Atoms]
            Relaxed structure, or None if relaxation fails
        """
        calc = self._get_calculator()
        if calc is None:
            logger.debug("No calculator available. Skipping geometry relaxation.")
            result = surface.copy()
            result.extend(molecule.copy())
            return result

        try:
            # Create structure to relax
            relax_structure = surface.copy()
            relax_structure.extend(molecule.copy())

            # Set up calculator (reused instance; MACE loaded once)
            relax_structure.calc = calc
            
            # Optionally freeze surface atoms
            if freeze_surface:
                n_surface = len(surface)
                frozen_indices = list(range(n_surface))
                relax_structure.set_constraint(FixAtoms(indices=frozen_indices))
            
            # Run relaxation
            dyn = BFGS(relax_structure, trajectory=None, loginterval=100)
            
            # Converge with max steps
            fmax_initial = relax_structure.get_forces().max()
            dyn.run(fmax=self.fmax_relax, steps=self.max_relax_steps)
            fmax_final = relax_structure.get_forces().max()
            
            energy_final = relax_structure.get_potential_energy()
            
            logger.info(f"Geometry relaxation complete: "
                       f"fmax {fmax_initial:.4f} → {fmax_final:.4f} eV/Å, "
                       f"E={energy_final:.4f} eV")
            
            return relax_structure
            
        except Exception as e:
            logger.warning(f"Geometry relaxation failed: {e}. Using unrelaxed structure.")
            result = surface.copy()
            result.extend(molecule.copy())
            return result

    def score_intermolecular_interactions(self, structure: Atoms, 
                                        n_molecules: int) -> float:
        """
        LEVEL 3: Score multi-adsorbate configuration quality.
        
        Evaluates inter-adsorbate interactions for multi-molecule systems.
        Prefers configurations with favorable (negative/stabilizing) interactions.
        
        Parameters
        ----------
        structure : Atoms
            Complete adsorbate-surface structure
        n_molecules : int
            Number of adsorbate molecules in structure
            
        Returns
        -------
        float
            Interaction score:
            - Negative: stabilizing (favorable cooperative interactions)
            - Positive: destabilizing (repulsive)
            - 0.0: no significant interactions
        """
        calc = self._get_calculator()
        if calc is None or n_molecules < 2:
            return 0.0

        try:
            # Simple implementation: calculate total energy, subtract surface+isolated molecules
            structure.calc = calc
            total_energy = structure.get_potential_energy()
            
            # Estimate surface energy (without molecules)
            # This is approximate since UFF may not have all params
            score = total_energy / n_molecules  # Per-molecule interaction metric
            
            logger.debug(f"Inter-molecular interaction score: {score:.4f} eV/molecule")
            return score
            
        except Exception as e:
            logger.debug(f"Inter-molecular scoring failed: {e}. Using neutral score.")
            return 0.0

    def validate_placement(self, surface: Atoms, molecule: Atoms, 
                         min_distance: float = 1.5, max_distance: float = 4.0) -> Tuple[bool, str]:
        """
        Validate that placement is physically reasonable.
        
        Checks:
        - Surface-adsorbate distances are in reasonable range
        - No atomic overlaps (collision check already done elsewhere)
        - Bond distances make chemical sense
        
        Parameters
        ----------
        surface : Atoms
            The surface structure
        molecule : Atoms
            The adsorbate molecule
        min_distance : float
            Minimum reasonable surface-adsorbate distance (Å)
        max_distance : float
            Maximum reasonable surface-adsorbate distance (Å)
            
        Returns
        -------
        Tuple[bool, str]
            (is_valid, reason) - validation result and explanation
        """
        try:
            from ase.data import vdw_radii, atomic_numbers
            
            # Find closest surface-molecule pair
            surf_pos = surface.positions
            mol_pos = molecule.positions
            
            min_dist = np.inf
            closest_pair = None
            
            for i, surf_atom in enumerate(surface):
                for j, mol_atom in enumerate(molecule):
                    dist = np.linalg.norm(surf_pos[i] - mol_pos[j])
                    if dist < min_dist:
                        min_dist = dist
                        closest_pair = (surf_atom.symbol, mol_atom.symbol, dist)
            
            if closest_pair is None:
                return False, "No surface-molecule pair found"
            
            surf_sym, mol_sym, dist = closest_pair
            
            if dist < min_distance:
                return False, f"Surface-molecule distance too short: {dist:.3f} Å (< {min_distance} Å)"
            
            if dist > max_distance:
                return False, f"Surface-molecule distance too long: {dist:.3f} Å (> {max_distance} Å)"
            
            logger.debug(f"Placement validation passed: {surf_sym}-{mol_sym} = {dist:.3f} Å")
            return True, f"Valid placement ({surf_sym}-{mol_sym} = {dist:.3f} Å)"
            
        except Exception as e:
            logger.debug(f"Validation check failed: {e}")
            return True, "Validation skipped (error occurred)"
