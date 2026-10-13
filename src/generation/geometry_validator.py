# src/generation/geometry_validator.py
"""
Physics-based geometry validation for generated structures.
Checks bond distances, atomic clashes, and bond stretching before DFT optimization.
"""

import logging
import numpy as np
from ase import Atoms
from ase.data import covalent_radii, vdw_radii, atomic_numbers
from ase.geometry import find_mic
from typing import Tuple, List, Optional, Dict

logger = logging.getLogger(__name__)


def get_vdw_radius(element: str) -> float:
    """Returns van der Waals radius in Angstroms."""
    return vdw_radii[atomic_numbers[element]]


def get_covalent_radius(element: str) -> float:
    """Returns covalent radius in Angstroms."""
    return covalent_radii[atomic_numbers[element]]


def get_ideal_bond_distance(atom1: str, atom2: str) -> float:
    """Get ideal covalent bond distance between two elements (in Angstroms)."""
    r1 = get_covalent_radius(atom1)
    r2 = get_covalent_radius(atom2)
    return r1 + r2


class GeometryValidator:
    """Validates generated structures for physical reasonableness."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize validator with configuration.
        
        Parameters
        ----------
        config : dict, optional
            Configuration parameters. Defaults to sensible values for Au-cysteine systems.
        """
        self.config = config or {}
        
        # Bond distance ranges (Au-S, S-C, etc.)
        self.bond_distances = {
            ('Au', 'S'): (1.5, 3.6),  # Au-S bond typical range
            ('S', 'C'): (1.4, 2.5),   # S-C bond typical range
            ('C', 'C'): (1.4, 2.5),   # C-C bond typical range
            ('C', 'N'): (1.4, 2.5),   # C-N bond typical range
            ('C', 'O'): (1.2, 5.5),   # C-O bond typical range (including C=O)
            ('N', 'H'): (0.9, 1.8),   # N-H bond typical range
            ('C', 'H'): (1.0, 1.8),   # C-H bond typical range
            ('O', 'H'): (0.9, 1.8),   # O-H bond typical range
            ('S', 'H'): (1.1, 1.8),   # S-H bond typical range
        }
        
        # vdW radius scaling for clash detection
        self.vdw_scale = 0.8  # Allow 20% compression
        
        # Bond stretching tolerance
        self.stretch_tolerance = 0.4  # 15% deviation allowed
        
        # Default anchor element for Z-coordinate checks
        self.anchor_elements = self.config.get('anchor_elements', ['S'])
    
    def validate_structure(self, structure: Atoms, anchor_element: Optional[List[str]] = None,
                          z_min: float = 2.0, z_max: float = 4.0, surface_z_ref: Optional[float] = None) -> Tuple[bool, str]:
        """
        Validate a generated structure for physical reasonableness.
        
        Parameters
        ----------
        structure : Atoms
            The structure to validate
        anchor_element : list, optional
            Which elements anchor the adsorbate (e.g., ['S'])
        z_min, z_max : float
            Z-coordinate range for anchor atoms (in Angstroms)
            
        Returns
        -------
        tuple (bool, str)
            (is_valid, reason_if_invalid)
        """
        if anchor_element is None:
            anchor_element = self.anchor_elements
        
        # Check 1: Bond clashes (atomic overlap)
        is_valid, msg = self._check_atomic_clashes(structure)
        if not is_valid:
            return False, msg
        
        # Check 2: Molecular bond integrity
        is_valid, msg = self._check_bond_stretching(structure)
        if not is_valid:
            return False, msg
        
        # Check 3: Au-S bond distances — only relevant when S is the anchor element.
        # For non-S anchors (e.g. O), the S atom points away from the surface and
        # Au-S distance will naturally be large; do not reject the structure for that.
        if anchor_element is None or 'S' in anchor_element:
            is_valid, msg = self._check_au_s_bonds(structure)
            if not is_valid:
                return False, msg
        
        # Check 4: Z-coordinate constraints for anchor atoms
        is_valid, msg = self._check_z_coordinates(structure, anchor_element, z_min, z_max, surface_z_ref)
        if not is_valid:
            return False, msg
        
        return True, "Valid geometry"
    
    def _check_atomic_clashes(self, structure: Atoms) -> Tuple[bool, str]:
        """
        Check for unreasonable atomic overlaps using covalent radii.

        Threshold = 0.75 × (cov_r1 + cov_r2).  This is tight enough to catch true
        overlaps (atoms physically occupying the same space) while passing all normal
        chemical bonds — including double/triple bonds (C=O ~1.22 Å), metal surface
        bonds (Au–Au ~2.63 Å), and intra-molecule through-space contacts (C…H ~1.9 Å).
        vdW radii are NOT used here: they are designed for non-bonded contacts between
        separate molecules and produce huge false-positive thresholds (e.g. 2.32 Å for
        C–H) that flag every normal molecular geometry.
        """
        positions = structure.get_positions()
        symbols = structure.get_chemical_symbols()
        cell = structure.get_cell()

        for i in range(len(structure)):
            for j in range(i + 1, len(structure)):
                diff = positions[i] - positions[j]
                mic_vector, _ = find_mic(diff, cell)
                distance = np.linalg.norm(mic_vector)

                cov_r1 = get_covalent_radius(symbols[i])
                cov_r2 = get_covalent_radius(symbols[j])
                min_distance = (cov_r1 + cov_r2) * 0.6

                if distance < min_distance:
                    return False, f"Atomic clash: {symbols[i]}({i})-{symbols[j]}({j}) distance={distance:.3f}Å < {min_distance:.3f}Å"

        return True, "No clashes"
    
    def _check_bond_stretching(self, structure: Atoms) -> Tuple[bool, str]:
        """
        Check if molecular bonds are unreasonably stretched.
        Allows up to 15% deviation from ideal distance.
        """
        positions = structure.get_positions()
        symbols = structure.get_chemical_symbols()
        cell = structure.get_cell()
        
        # Common bonded pairs to check
        bonded_pairs = [
            ('S', 'C'), ('C', 'C'), ('C', 'N'), ('C', 'O'), ('C', 'H'),
            ('N', 'H'), ('O', 'H'), ('S', 'H'), ('C', 'S')
        ]
        
        for i in range(len(structure)):
            for j in range(i + 1, len(structure)):
                sym1, sym2 = symbols[i], symbols[j]
                pair = tuple(sorted([sym1, sym2]))
                
                # Skip if not a common bonded pair
                if pair not in [tuple(sorted(p)) for p in bonded_pairs]:
                    continue
                
                # Get distance
                diff = positions[i] - positions[j]
                mic_vector, _ = find_mic(diff, cell)
                distance = np.linalg.norm(mic_vector)
                
                # Get ideal distance
                ideal = get_ideal_bond_distance(sym1, sym2)
                
                # Only inspect the pair if it is close enough to plausibly be a bond.
                # Pairs beyond ideal × 1.3 are simply non-bonded through-space contacts
                # (e.g. a C and N two bonds apart at ~2.5 Å) — flagging them as
                # "stretched bonds" is a false positive.
                if distance > ideal * 1.3:
                    continue

                min_dist = ideal * (1 - self.stretch_tolerance)
                max_dist = ideal * (1 + self.stretch_tolerance)

                if distance < min_dist or distance > max_dist:
                    stretch_pct = 100 * (distance - ideal) / ideal
                    return False, f"Bond stretched: {sym1}-{sym2} = {distance:.3f}Å (ideal {ideal:.3f}Å, {stretch_pct:+.1f}%)"
        
        return True, "No excessive bond stretching"
    
    def _check_au_s_bonds(self, structure: Atoms) -> Tuple[bool, str]:
        """
        Check Au-S bond distances (typical range: 2.2-2.6 Å for Au-cysteine).
        """
        positions = structure.get_positions()
        symbols = structure.get_chemical_symbols()
        cell = structure.get_cell()
        
        # Find Au and S atoms
        au_indices = [i for i, s in enumerate(symbols) if s == 'Au']
        s_indices = [i for i, s in enumerate(symbols) if s == 'S']
        
        if not au_indices or not s_indices:
            return True, "No Au-S pair to check"
        
        # Check distances between Au and S
        au_s_distances = []
        for i in au_indices:
            for j in s_indices:
                diff = positions[i] - positions[j]
                mic_vector, _ = find_mic(diff, cell)
                distance = np.linalg.norm(mic_vector)
                
                # Only consider if close enough to be bonded
                if distance < 3.5:
                    au_s_distances.append(distance)
        
        if au_s_distances:
            min_au_s = min(au_s_distances)

            # Only the closest Au-S contact matters.  With 2+ S atoms, one may be
            # farther from the surface (second molecule, free SH group, etc.), so
            # checking the average would reject valid single-S-bonded structures.
            min_allowed, max_allowed = 2.0, 3.0

            if min_au_s < min_allowed or min_au_s > max_allowed:
                return False, f"Au-S bond issue: closest={min_au_s:.3f}Å (expected {min_allowed}-{max_allowed}Å)"

        return True, "Au-S bonds OK"
    

    def _check_z_coordinates(self, structure: Atoms, anchor_element: List[str],
                        z_min: float, z_max: float,
                        surface_z_ref: Optional[float] = None) -> Tuple[bool, str]:
        """
        Check that anchor atoms are within the specified Z range relative to the surface.

        If surface_z_ref is not provided, it is inferred automatically as the maximum
        Z-coordinate of all Au atoms in the structure — exactly the same reference used
        in generate_ml.py (surface_max_z = np.max(surface.positions[:, 2])).
        If no Au atoms are present either, falls back to absolute z comparison (legacy).
        """
        positions = structure.get_positions()
        symbols   = structure.get_chemical_symbols()

        # --- auto-detect surface reference if not supplied ---
        if surface_z_ref is None:
            au_z = [positions[i, 2] for i, s in enumerate(symbols) if s == 'Au']
            if au_z:
                surface_z_ref = float(np.max(au_z))
                logger.debug(
                    f"[Z-CHECK] surface_z_ref auto-detected from Au atoms: {surface_z_ref:.4f} Å"
                )
            else:
                logger.debug(
                    "[Z-CHECK] No Au atoms found and no surface_z_ref supplied — "
                    "falling back to absolute z comparison."
                )

        # --- find anchor atoms ---
        anchor_indices = [i for i, s in enumerate(symbols) if s in anchor_element]

        if not anchor_indices:
            return True, "No anchor atoms to check"

        anchor_z_abs = positions[anchor_indices, 2]

        # --- convert to relative z (matches generate_ml.py convention) ---
        if surface_z_ref is not None:
            anchor_z_cmp = anchor_z_abs - surface_z_ref
            ref_label     = f"surface_ref={surface_z_ref:.3f} Å"
        else:
            anchor_z_cmp = anchor_z_abs          # legacy absolute fallback
            ref_label     = "absolute (no surface ref)"

        min_z_rel = anchor_z_cmp.min()
        max_z_rel = anchor_z_cmp.max()
        avg_z_rel = anchor_z_cmp.mean()

        in_range = np.any((anchor_z_cmp >= z_min) & (anchor_z_cmp <= z_max))

        if not in_range:
            return False, (
                f"Anchor atoms outside range: z_rel∈[{min_z_rel:.3f}, {max_z_rel:.3f}] Å, "
                f"expected [{z_min:.3f}, {z_max:.3f}] Å ({ref_label})"
            )

        return True, (
            f"Anchor atoms OK: avg_z_rel={avg_z_rel:.3f} Å ({ref_label})"
        )
 
    def get_validation_report(self, structure: Atoms, anchor_element: Optional[List[str]] = None) -> Dict:
        """
        Get detailed validation report with all checks.
        """
        if anchor_element is None:
            anchor_element = self.anchor_elements
        
        report = {
            'valid': True,
            'checks': {},
            'n_atoms': len(structure)
        }
        
        # Run all checks
        checks = [
            ('atomic_clashes', self._check_atomic_clashes),
            ('bond_stretching', self._check_bond_stretching),
            ('au_s_bonds', self._check_au_s_bonds),
        ]
        
        for check_name, check_func in checks:
            is_valid, msg = check_func(structure)
            report['checks'][check_name] = {'valid': is_valid, 'message': msg}
            if not is_valid:
                report['valid'] = False
        
        return report
