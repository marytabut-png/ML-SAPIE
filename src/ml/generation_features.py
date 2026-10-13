from typing import Dict, Any # Added for type hinting
import logging
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic # Needed for get_covalent_bond_cutoff

from ..analysis.chemistry import (
    elements_to_formula,
    get_covalent_bond_cutoff,
    fragment_molecules,
    adjust_fragment_coordinates,
    calculate_adsorption_energy,
    calculate_center_of_mass,
    calculate_inter_fragment_distances,
)
from ..analysis.descriptors import (
    classify_adsorption_sites,
    calculate_pair_distribution,
    calculate_packing_density,
    calculate_tilt_angles,
    calculate_dipole_moment,
)
from ..analysis.constants import ATOMIC_COVALENT_RADIUS, DEFAULT_ATOMIC_CHARGES # Keep ATOMIC_COVALENT_RADIUS for get_covalent_bond_cutoff
from dscribe.descriptors import SOAP

logger = logging.getLogger(__name__)

_new_system_counter = 0

def get_new_system_name():
    """Generates a unique name for a new system."""
    global _new_system_counter
    _new_system_counter += 1
    return f"new_system_{_new_system_counter}"

def calculate_soap_features(structure, adsorbate_atom_indices, species, soap_config):
    """
    Calculates SOAP features for the adsorbate atoms in a structure.
    """
    if not adsorbate_atom_indices:
        return np.array([])

    soap = SOAP(
        species=species,
        periodic=True,  # FIXED: Must match training (slabs are periodic with PBC)
        r_cut=soap_config.r_cut,
        n_max=soap_config.n_max,
        l_max=soap_config.l_max,
        average="outer",
        sparse=False
    )
    
    soap_features = soap.create(structure, centers=adsorbate_atom_indices)
    return soap_features.flatten()

def extract_structural_features_from_MLgenerated_structure(
    candidate_data: Dict[str, Any], ml_config_dict, system_config_dict, master_elements, master_pair_keys, feature_scaler=None, anchor_elements_for_mol=None
):
    """
    Compute features for ML prediction from newly generated structures only.
    Returns a feature VECTOR (list) strictly matching the training data structure.
    """
    # No need to instantiate MolecularAnalyzer, use standalone functions directly

    # Corrected access to config parameters
    surface_atom_types = system_config_dict.physics.surface_atom_types
    ad_atom_type = system_config_dict.physics.ad_atoms
    if not system_config_dict.physics.ad_atoms:
        ad_atom_type = None
    
    tolerance_bond_cutoff = system_config_dict.analysis.fragmentation.tolerance_bond_cutoff
    soap_config = system_config_dict.analysis.soap

    structure = None
    if "structure" in candidate_data and candidate_data["structure"] is not None:
        structure = candidate_data["structure"]
    elif "contcar_path" in candidate_data and candidate_data["contcar_path"] is not None:
        from ..io.vasp import read_contcar # Local import to avoid circular dependency
        structure = read_contcar(candidate_data['contcar_path'], candidate_data['name'])
    
    if not structure:
        logger.warning(f"Could not get structure for system {candidate_data.get('name', 'unknown')}, skipping feature extraction.")
        return None, None, None, [], []

    system_name = candidate_data['name']

    # Initialize placeholders
    adjusted_positions_per_fragment = []
    dipole_moments_vec = []
    dipole_magnitudes = []
    centers_of_mass = []
    tilt_angle = []
    distance_centers_of_mass = {"n_fragments": 0, "centers_of_mass": [], "distance_matrix": []}
    packing_density = 0.0
    
    # 1. Fragment molecules - using standalone function
    fragments = fragment_molecules( # Call directly
        structure, 
        tolerance_bond_cutoff, 
        surface_atom_types=surface_atom_types, 
        ad_atom_type=ad_atom_type
    )

    # 2. Detect ad_atom feature - using standalone function
    has_ad_atom = 0
    if ad_atom_type and ad_atom_type not in surface_atom_types:
        ad_indices = [a.index for a in structure if a.symbol == ad_atom_type]
        if ad_indices:
            for surf_type in surface_atom_types:
                surf_indices = [a.index for a in structure if a.symbol == surf_type]
                if not surf_indices:
                    continue
                cutoff = get_covalent_bond_cutoff(
                    ad_atom_type, surf_type, tolerance_bond_cutoff
                )
                if cutoff is not None:
                    dists = structure.get_distances(ad_indices, surf_indices, mic=True)
                    if np.min(dists) <= cutoff:
                        has_ad_atom = 1
                        break # Found bond
    
    # 3. Adjust coordinates & Calculate physical properties - using standalone functions
    if fragments:
        adjusted_positions_per_fragment = adjust_fragment_coordinates(structure, fragments) # Call directly
        dipole_moments_vec, dipole_magnitudes = calculate_dipole_moment(adjusted_positions_per_fragment, DEFAULT_ATOMIC_CHARGES) # Call directly
        centers_of_mass = calculate_center_of_mass(adjusted_positions_per_fragment, system_name) # Call directly
        distance_centers_of_mass = calculate_inter_fragment_distances(centers_of_mass, structure.get_cell()) # Call directly
        packing_density = calculate_packing_density(structure, adjusted_positions_per_fragment) # Call directly
        
        tilt_angle = calculate_tilt_angles( # Call directly
            adjusted_fragments=adjusted_positions_per_fragment, 
            anchor_elements=anchor_elements_for_mol # Use new argument
        )
    else:
        logger.warning(f"No fragments found for system {system_name}, skipping coordinate adjustment.")
        return None, None, None, [], []

    # 4. Adsorption analysis - using standalone function
    ads_site = classify_adsorption_sites(
        structure, 
        surface_atom_types=surface_atom_types, 
        adsorbate_atom_type=None, 
        tolerance=tolerance_bond_cutoff
    )

    # 5. Pair distribution function - using standalone function
    pair_dist_function = calculate_pair_distribution(
        structure,
        r_max=system_config_dict.analysis.pair_distribution_function.r_max,
        bin_size=system_config_dict.analysis.pair_distribution_function.bin_size
    ) # Call directly

    # =========================================================================
    # BUILD THE FEATURE VECTOR
    # This must exactly match the order in extract_features from ml/features.py
    # =========================================================================
    vector = []

    # --- A. Basic Structure ---
    vector.append(len(structure)) # n_atoms

    # Element Counts (Must use the Master List from training)
    current_symbols = structure.get_chemical_symbols()
    if master_elements:
        for el in master_elements:
            vector.append(current_symbols.count(el))
    else:
        logger.warning("Master element list not found. Feature vector might be incorrect shape.")
        unique_els = sorted(list(set(current_symbols)))
        for el in unique_els:
            vector.append(current_symbols.count(el))

    vector.append(structure.get_cell().volume) # volume

    # --- C. Ad-Atom Feature ---
    vector.append(has_ad_atom)

    # --- D. Packing & Tilt ---
    vector.append(packing_density)
    vector.append(np.mean(tilt_angle) if tilt_angle else 0.0)
    vector.append(np.std(tilt_angle) if len(tilt_angle) > 1 else 0.0)

    # --- E. Pair Distribution Function (Must use Master Keys) ---
    if master_pair_keys:
        for pair_key in master_pair_keys:
            data = pair_dist_function.get(pair_key, {})
            vector.extend([
                data.get("peak_pos", 0.0),
                data.get("coord_number", 0.0),
                data.get("peak_height", 0.0),
            ])
    
    # --- F. Dipole Moments ---
    if dipole_moments_vec:
        dm = np.array(dipole_moments_vec)
        mean_dm = np.mean(dm, axis=0)
        std_dm = np.std(dm, axis=0)
        norm = np.linalg.norm(mean_dm)
        vector.extend([*mean_dm, *std_dm, norm])
    else:
        vector.extend([0.0] * 7) 

    vector.append(np.mean(dipole_magnitudes) if dipole_magnitudes else 0.0)
    vector.append(np.std(dipole_magnitudes) if len(dipole_magnitudes) > 1 else 0.0)

    # --- G. Adsorption Sites ---
    vector.extend([
        ads_site.get("n_atop", 0),
        ads_site.get("n_bridge", 0),
        ads_site.get("n_hollow", 0),
        ads_site.get("n_other", 0)
    ])

    # --- H. Center of Mass Distances ---
    dm_matrix = distance_centers_of_mass.get("distance_matrix", [])
    flat_dists = []
    if isinstance(dm_matrix, list):
         for i in range(len(dm_matrix)):
             for j in range(i + 1, len(dm_matrix[i])):
                 try: flat_dists.append(float(dm_matrix[i][j]))
                 except: continue
    
    if flat_dists:
        vector.extend([
            np.mean(flat_dists), 
            np.min(flat_dists), 
            np.max(flat_dists), 
            np.std(flat_dists)
        ])
    else:
        vector.extend([0.0, 0.0, 0.0, 0.0])

    # SOAP features
    atoms_to_exclude = set(surface_atom_types)
    if ad_atom_type:
        atoms_to_exclude.add(ad_atom_type)
    adsorbate_indices = [i for i, sym in enumerate(structure.get_chemical_symbols()) if sym not in atoms_to_exclude]
    soap_features = calculate_soap_features(structure, adsorbate_indices, master_elements, soap_config)
    vector.extend(soap_features)
    
    # Convert to NumPy array for ML processing
    X_new = np.array([vector]) # Reshape for single sample

    # Apply the Training Scaler
    if feature_scaler:
        if X_new.shape[1] != feature_scaler.n_features_in_:
            logger.error(f"Feature mismatch for generated structure: expected {feature_scaler.n_features_in_} features, but got {X_new.shape[1]}.")
            return None, None, None
        try:
            X_new_scaled = feature_scaler.transform(X_new)
        except ValueError as e:
            logger.error(f"Scaling mismatch for generated structure features: {e}. Check feature extraction logic.")
            return None, None, None
    else:
        logger.warning("No feature scaler provided for generated structure features. Using unscaled features for prediction.")
        X_new_scaled = X_new
    
    return X_new_scaled, structure, system_name, centers_of_mass, dipole_moments_vec