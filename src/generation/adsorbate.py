# ml_sapie/src/generation/adsorbate.py

import logging
import random
import numpy as np
from ase import Atoms, Atom
from typing import List, Dict, Any, Tuple, Optional, Union
from ..config import MLAdsorbateConfig
from ..analysis.chemistry import elements_to_formula # Import elements_to_formula for canonical formula representation

logger = logging.getLogger(__name__)


class AbsorbateBuilder:
    def __init__(self, ml_adsorbates_configs: List[MLAdsorbateConfig], fragment_molecules: List[Union[Atoms, Dict[str, Any]]]):
        self.adsorbates_with_policies: List[Dict[str, Any]] = []
        
        # Build a temporary library of fragment molecules for matching
        # Supports both old format (List[Atoms]) and new format (List[Dict with metadata])
        fragment_library = {}
        for mol in fragment_molecules:
            if isinstance(mol, dict):
                # New format: dict with 'molecule', 'formula', 'enantiomer', 'protonation', etc.
                formula = mol.get('formula')
                if formula not in fragment_library:
                    fragment_library[formula] = []
                # Store a clean, PBC-free copy centered at the origin so that
                # create_structure_from_params can apply rigid placements without
                # any residual absolute-coordinate offsets from the training slab.
                atoms_obj = mol.get('molecule')
                if atoms_obj is not None:
                    atoms_obj = self._prepare_fragment(atoms_obj)
                fragment_library[formula].append({**mol, 'molecule': atoms_obj})
            else:
                # Old format: just an Atoms object
                formula = elements_to_formula(mol.get_chemical_symbols())
                if formula not in fragment_library:
                    fragment_library[formula] = []
                fragment_library[formula].append({
                    'molecule': self._prepare_fragment(mol),
                    'formula': formula,
                    'enantiomer': 'unknown',
                    'protonation': 'unknown',
                    'hash_3d': None
                })
            
        for config_ml in ml_adsorbates_configs:
            # Support one config entry targeting multiple formulas.
            # Each formula can still get a distinct policy/anchor by defining separate entries in YAML.
            for mol_name in config_ml.anchor_molecule:
                mol_list = fragment_library.get(mol_name)
                
                if mol_list is None or len(mol_list) == 0:
                    logger.warning(
                        f"Molecule '{mol_name}' from ML config not found in collected fragments. "
                        "Skipping this formula."
                    )
                    continue
                
                # Add all variants (different enantiomers/protonation states) of this formula
                for mol_dict in mol_list:
                    self.adsorbates_with_policies.append({
                        "molecule": mol_dict['molecule'],
                        "formula": mol_dict.get('formula'),
                        "enantiomer": mol_dict.get('enantiomer', 'unknown'),
                        "protonation": mol_dict.get('protonation', 'unknown'),
                        "hash_3d": mol_dict.get('hash_3d'),
                        "mean_ads_energy": mol_dict.get('mean_ads_energy'),
                        "policy": config_ml.placement_policy,
                        "anchor_element": config_ml.anchor_element
                    })
        
        if not self.adsorbates_with_policies:
            raise ValueError("AbsorbateBuilder initialized with no valid adsorbate molecules after matching ML config.")

    def _prepare_fragment(self, mol: Union[Atoms, List[Tuple[str, np.ndarray]]]) -> Atoms:
        """Return a clean, PBC-free copy of the fragment centered at the origin.

        The Bayesian Optimisation is responsible for all placement (x, y, z) and
        orientation (rot_phi, rot_theta, rot_psi) via create_structure_from_params.
        Applying additional random rotations/translations here only distorts the
        internal geometry when the molecule has large absolute coordinates coming
        from the training slab, so we deliberately do nothing beyond centering.
        """
        if isinstance(mol, list):
            symbols = [s for s, p in mol]
            positions = [p for s, p in mol]
            atoms = Atoms(symbols=symbols, positions=positions)
        else:
            atoms = mol.copy()

        atoms.set_pbc(False)
        atoms.set_cell([0, 0, 0])
        atoms.center()
        return atoms

    def generate_conformations(self, n_confs: int, weights: Optional[List[float]] = None) -> List[Dict[str, Any]]:
        """
        Generates new molecular conformations by applying random transformations
        to a base set of molecular fragments.

        Parameters
        ----------
        n_confs : int
            Number of conformations to generate.
        weights : list of float, optional
            Selection probabilities for each entry in adsorbates_with_policies.
            If provided, fragments with higher weight (e.g. lower training E_ads)
            are drawn more often.

        Returns a list of dictionaries with molecule, policy, anchor_element,
        and fragment metadata (enantiomer, protonation, formula, hash_3d).
        """
        if not self.adsorbates_with_policies:
            return []

        conformations = []
        chosen_ads_info = random.choices(self.adsorbates_with_policies, weights=weights, k=n_confs)

        for ads_info in chosen_ads_info:
            original_mol = ads_info['molecule']
            # Use the database fragment as-is (already centered + PBC-free from __init__).
            # BO placement parameters handle all position/orientation via
            # create_structure_from_params — no pre-transformation needed.
            conformations.append({
                'molecule': original_mol.copy(),
                'policy': ads_info['policy'],
                'anchor_element': ads_info['anchor_element'],
                'enantiomer': ads_info.get('enantiomer', 'unknown'),
                'protonation': ads_info.get('protonation', 'unknown'),
                'formula': ads_info.get('formula'),
                'hash_3d': ads_info.get('hash_3d'),
            })

        return conformations
