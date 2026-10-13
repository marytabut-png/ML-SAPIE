import logging
import numpy as np
import random
from sklearn.preprocessing import StandardScaler
from itertools import combinations_with_replacement
from sklearn.metrics.pairwise import pairwise_distances
from pathlib import Path # Added for Path type hint
from typing import Dict, Any, List, Optional, Tuple # Added for type hinting
from ase import Atoms # Added for type hinting
from ..config import Config, SoapConfig, MLConfig # Import Pydantic config models
from .similarity_tools import similarity_matrix_chunked # Import the moved function
from dscribe.descriptors import SOAP

logger = logging.getLogger(__name__) # Add this line

def calculate_soap_features(structure: Atoms, adsorbate_atom_indices: List[int], soap_descriptor: SOAP) -> np.ndarray:
    """
    Calculates Smooth Overlap of Atomic Positions (SOAP) features for specified
    adsorbate atoms within a given structure using a pre-initialized SOAP object.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object.
    adsorbate_atom_indices : List[int]
        Indices of adsorbate atoms.
    soap_descriptor : SOAP
        A pre-initialized dscribe SOAP descriptor object.

    Returns
    -------
    np.ndarray
        A 1D NumPy array containing the averaged SOAP feature vector.
    """
    if not adsorbate_atom_indices:
        return np.zeros(soap_descriptor.get_number_of_features())

    # Calculate SOAP. species and periodic are already set in soap_descriptor
    soap_features = soap_descriptor.create(structure, centers=adsorbate_atom_indices)
    
    # average="outer" was set in descriptor, so it returns (1, n_features) or (n_features,)
    return soap_features.flatten()

from ..io.vasp import read_contcar

def extract_features(results: List[Dict[str, Any]], config: Config) -> Tuple[Optional[np.ndarray], Optional[List[str]], Optional[StandardScaler], Optional[List[str]], Optional[List[str]]]:
    """
    Extracts a comprehensive set of feature vectors from processed VASP system results.
    """
    # 1. Collect all structures and master elements once
    structures = {}
    all_elements = set()
    all_pair_keys = set()
    
    logger.info(f"Gathering element and structure information from {len(results)} systems...")
    for result in results:
        name = result["name"]
        all_pair_keys.update(result.get("pair_dist_function", {}).keys())
        
        # Use structure from pickle if available, otherwise read from disk
        structure = result.get("structure_atoms")
        if not structure:
            structure = read_contcar(result["contcar_path"], name)

        if structure:
            structures[name] = structure
            all_elements.update(structure.get_chemical_symbols())
    
    master_pair_keys = sorted(all_pair_keys)
    master_elements = sorted(all_elements)
    logger.info(f"Unique elements found in dataset: {master_elements}")

    # 2. Initialize SOAP descriptor ONCE
    soap_config = config.analysis.soap
    soap_descriptor = SOAP(
        species=master_elements,
        periodic=True, # Slabs are periodic
        r_cut=soap_config.r_cut,
        n_max=soap_config.n_max,
        l_max=soap_config.l_max,
        average="outer",
        sparse=False
    )
    n_soap_features = soap_descriptor.get_number_of_features()
    logger.info(f"SOAP descriptor initialized with {n_soap_features} features (n_max={soap_config.n_max}, l_max={soap_config.l_max}, n_species={len(master_elements)})")

    feature_vectors = []
    system_names = []
    
    # 3. Process each system
    for result in results:
        try:
            name = result["name"]
            structure = structures.get(name)
            if not structure:
                continue

            adsorption_site = result.get("adsorption_site", {})
            pair_dist_function = result.get("pair_dist_function", {})
            tilt_angle = result.get("tilt_angle", [])
            dipole_moment_vector = result.get("dipole_moment_vector", [])
            dipole_magnitudes = result.get("dipole_magnitudes", [])
            distance_matrix = result.get("distance_centers_of_mass", [])
            distances = []

            if isinstance(distance_matrix, list):
                for i in range(len(distance_matrix)):
                    for j in range(i + 1, len(distance_matrix[i])):
                        try:
                            distances.append(float(distance_matrix[i][j]))
                        except (IndexError, TypeError, ValueError):
                            continue

            # Element counts
            chemical_symbols = structure.get_chemical_symbols()
            element_counts = [chemical_symbols.count(el) for el in master_elements]

            # PDF features
            pdf_features = []
            for pair_key in master_pair_keys:
                data = pair_dist_function.get(pair_key, {})
                pdf_features.extend([
                    data.get("peak_pos", 0.0),
                    data.get("coord_number", 0.0),
                    data.get("peak_height", 0.0),
                ])

            # COM distance stats
            if distances:
                mean_com_distance = float(np.mean(distances))
                min_com_distance = float(np.min(distances))
                max_com_distance = float(np.max(distances))
                std_com_distance = float(np.std(distances)) if len(distances) > 1 else 0.0
            else:
                mean_com_distance = min_com_distance = max_com_distance = std_com_distance = 0.0

            # Dipole stats
            if dipole_moment_vector:
                dipole_moment_vector = np.array(dipole_moment_vector)
                mean_dipole_coords = np.mean(dipole_moment_vector, axis=0)
                mean_dipole_x, mean_dipole_y, mean_dipole_z = mean_dipole_coords
                std_dipole_components = np.std(dipole_moment_vector, axis=0)
                std_dipole_x, std_dipole_y, std_dipole_z = std_dipole_components
                mean_dipole_norm = np.linalg.norm(mean_dipole_coords)
            else:
                mean_dipole_x = mean_dipole_y = mean_dipole_z = 0.0
                std_dipole_x = std_dipole_y = std_dipole_z = 0.0
                mean_dipole_norm = 0.0
            
            # 4. SOAP features (Recalculated consistently)
            surface_and_adatom_types = set(config.physics.surface_atom_types)
            surface_and_adatom_types.add(config.physics.ad_atoms)
            adsorbate_indices = [i for i, sym in enumerate(chemical_symbols) if sym not in surface_and_adatom_types]
            
            soap_features = calculate_soap_features(structure, adsorbate_indices, soap_descriptor)
            
            # 5. Build final vector
            vector = [
                len(structure),
                *element_counts,
                structure.get_cell().volume,
                result.get("has_ad_atom", 0), 
                result.get("packing_density", 0.0),
                np.mean(tilt_angle) if tilt_angle else 0.0,
                np.std(tilt_angle) if len(tilt_angle) > 1 else 0.0,
                *pdf_features,
                mean_dipole_x, mean_dipole_y, mean_dipole_z,
                std_dipole_x, std_dipole_y, std_dipole_z,
                mean_dipole_norm,
                np.mean(dipole_magnitudes) if dipole_magnitudes else 0.0,
                np.std(dipole_magnitudes) if len(dipole_magnitudes) > 1 else 0.0,
                adsorption_site.get("n_atop", 0),
                adsorption_site.get("n_bridge", 0),
                adsorption_site.get("n_hollow", 0),
                adsorption_site.get("n_other", 0),
                mean_com_distance, min_com_distance, max_com_distance, std_com_distance,
                *soap_features,
            ]

            feature_vectors.append(vector)
            system_names.append(name)
        except Exception as e:
            logger.warning(f"Skipping system {result.get('name', 'unknown')} due to error: {e}")

    if not feature_vectors:
        logger.error("No valid feature vectors extracted")
        return None, None, None, None, None

    feature_vectors = np.array(feature_vectors)
    scaler = StandardScaler()
    scaler.fit(feature_vectors)

    # 6. Construct feature names
    feature_names = ["n_atoms"]
    feature_names.extend([f"count_{el}" for el in master_elements])
    feature_names.extend(["volume", "has_ad_atom", "packing_density", "mean_tilt_angle", "std_tilt_angle"])
    
    for pair_key in master_pair_keys:
        feature_names.extend([f"{pair_key}_peak_pos", f"{pair_key}_coord_number", f"{pair_key}_peak_height"])

    feature_names.extend([
        "mean_dipole_x", "mean_dipole_y", "mean_dipole_z",
        "std_dipole_x", "std_dipole_y", "std_dipole_z",
        "mean_dipole_norm", "mean_dipole_magnitude", "std_dipole_magnitude",
        "n_atop", "n_bridge", "n_hollow", "n_other",
        "mean_com_distance", "min_com_distance", "max_com_distance", "std_com_distance"
    ])
    
    # Generate descriptive SOAP feature names
    # DScribe ordering: pairs of species (Z1 <= Z2), then n1, n2, then l
    # Correct logic for dscribe 2.x:
    # - Homonuclear (s1==s2): n1 <= n2 symmetry applies.
    # - Heteronuclear (s1!=s2): No n symmetry (n1, n2 distinct).
    
    from ase.data import atomic_numbers
    species_sorted_by_Z = sorted(master_elements, key=lambda x: atomic_numbers[x])
    
    soap_labels = []
    n_max = soap_config.n_max
    l_max = soap_config.l_max
    
    for i, s1 in enumerate(species_sorted_by_Z):
        for j, s2 in enumerate(species_sorted_by_Z):
            if j < i: continue # Enforce Z1 <= Z2
            
            for n1 in range(n_max):
                for n2 in range(n_max):
                    # For homonuclear pairs, enforce symmetry n1 <= n2
                    if s1 == s2 and n2 < n1:
                        continue
                    
                    for l in range(l_max + 1):
                        label = f"soap_{s1}_{s2}_n{n1}_n{n2}_l{l}"
                        soap_labels.append(label)
                        
    # Validation: label count must match descriptor size or SHAP names become meaningless
    if len(soap_labels) != n_soap_features:
        raise RuntimeError(
            f"SOAP label count mismatch: generated {len(soap_labels)} labels but descriptor "
            f"has {n_soap_features} features. Check n_max={n_max}, l_max={l_max}, "
            f"species={list(species_sorted_by_Z)}. SHAP analysis would be chemically "
            f"meaningless with mismatched labels."
        )
    feature_names.extend(soap_labels)
    logger.info("Successfully generated descriptive SOAP labels.")
    
    # Log detailed feature statistics
    logger.info("\n" + "=" * 70)
    logger.info("FEATURE ENGINEERING SUMMARY")
    logger.info("=" * 70)
    
    # Count feature types
    n_element_features = len(master_elements)
    n_pdf_features = len(master_pair_keys) * 3
    n_dipole_features = 9  # mean/std for x,y,z, norm, magnitude
    n_site_features = 4    # n_atop, n_bridge, n_hollow, n_other
    n_com_features = 4     # mean, min, max, std com distance
    n_soap_features_actual = n_soap_features
    
    logger.info(f"\n📊 FEATURE BREAKDOWN:")
    logger.info(f"  • Element composition features:  {n_element_features:4d} features")
    logger.info(f"  • PDF (Pair Distribution):       {n_pdf_features:4d} features ({len(master_pair_keys)} pair types × 3)")
    logger.info(f"  • Dipole moment statistics:      {n_dipole_features:4d} features")
    logger.info(f"  • Adsorption site counts:        {n_site_features:4d} features")
    logger.info(f"  • Center-of-mass distances:      {n_com_features:4d} features")
    logger.info(f"  • SOAP descriptors:              {n_soap_features_actual:4d} features")
    logger.info(f"  " + "-" * 50)
    logger.info(f"  TOTAL FEATURES:                  {feature_vectors.shape[1]:4d} features")
    logger.info(f"\n  Systems processed:               {len(system_names):4d} systems")
    logger.info(f"  Feature matrix shape:            {feature_vectors.shape}")
    logger.info("=" * 70 + "\n")
        
    logger.info(f"Extracted {feature_vectors.shape[1]} total features from {len(system_names)} systems")

    return feature_vectors, feature_names, scaler, master_elements, master_pair_keys

def analyze_system_similarity(results: List[Dict[str, Any]], feature_vectors_scaled: np.ndarray, feature_names: List[str], ml_config: MLConfig, output_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Analyzes systems based on their feature vector similarity and classifies them
    into categories like "most similar", "most different", and "middle similarity"
    systems. Generates data for similarity heatmaps and summary reports.

    Parameters
    ----------
    results : List[Dict[str, Any]]
        A list of dictionaries, where each dictionary contains the processed
        data for a VASP system.
    feature_vectors_scaled : np.ndarray
        A NumPy array of the scaled feature vectors for all systems.
    feature_names : List[str]
        A list of strings, where each string is the name of a corresponding feature.
    ml_config : Dict[str, Any]
        A dictionary containing machine learning-specific configuration,
        including similarity metric and candidate selection parameters.
    output_dir : Path
        The main output directory for saving classification results and plots.

    Returns
    -------
    Optional[Dict[str, Any]]
        A dictionary containing:
        - "classifications": Detailed classification results with scores.
        - "summary_data": Overall statistics and summaries.
        - "similarity_matrix_data": Data for plotting similarity heatmaps.
        Returns None if no valid feature vectors or systems are available for analysis.
    """
    logger.info("Performing system similarity analysis and classification...")

    # Filter out results that didn't have valid adsorption energies to prevent errors
    # during sorting/selection in classification, as these are critical for 'interesting' systems.
    valid_results = [res for res in results if 'adsorption_energies' in res and res['adsorption_energies']]
    
    # Re-extract system_names and adsorption_energies only from valid_results
    system_names = [res['name'] for res in valid_results]
    adsorption_energies = [res['adsorption_energies'] for res in valid_results]
    n_systems = len(system_names)

    if not feature_vectors_scaled.size or n_systems == 0:
        logger.error("No valid feature vectors or systems for similarity analysis.")
        return None

    # Compute similarity matrix
    chunk_size = ml_config.similarity.chunk_size
    metric = ml_config.similarity.metric
    
    similarity_matrix = similarity_matrix_chunked(
        feature_vectors_scaled, 
        chunk_size=chunk_size, 
        metric=metric
    )

    # --- Global Similarity/Dissimilarity Scores (Average Similarity) ---
    similarity_matrix_no_self = similarity_matrix.copy()
    np.fill_diagonal(similarity_matrix_no_self, np.nan) # Exclude self-similarity for averaging

    # Avoid np.nanmean on all NaNs if n_systems is 1
    if n_systems <= 1:
        avg_similarities_per_system = np.array([np.nan])
    else:
        avg_similarities_per_system = np.nanmean(similarity_matrix_no_self, axis=1)

    # --- Identify Most Different and Most Similar (Pairwise) ---
    # For each system, find its min/max similarity to any OTHER system and the partner
    
    most_different_list = [] 
    most_similar_list = []   

    for i in range(n_systems):
        current_system_name = system_names[i]
        current_adsorption_energy = adsorption_energies[i]
        
        similarities_to_others = similarity_matrix_no_self[i, :] # Get similarities of system i to all others
        
        # Filter out NaN (self-similarity placeholder)
        valid_similarities_indices = np.where(~np.isnan(similarities_to_others))[0]

        if len(valid_similarities_indices) > 0:
            # Most Different: Find the minimum similarity to any other system
            min_sim_value = np.min(similarities_to_others[valid_similarities_indices])
            min_sim_partner_idx = valid_similarities_indices[np.argmin(similarities_to_others[valid_similarities_indices])]
            
            most_different_list.append({
                "system_name": current_system_name,
                "similarity_score": min_sim_value, # This is the min pairwise similarity
                "partner_system": system_names[min_sim_partner_idx],
                "adsorption_energy": current_adsorption_energy
            })

            # Most Similar: Find the maximum similarity to any other system
            max_sim_value = np.max(similarities_to_others[valid_similarities_indices])
            max_sim_partner_idx = valid_similarities_indices[np.argmax(similarities_to_others[valid_similarities_indices])]
            
            most_similar_list.append({
                "system_name": current_system_name,
                "similarity_score": max_sim_value, # This is the max pairwise similarity
                "partner_system": system_names[max_sim_partner_idx],
                "adsorption_energy": current_adsorption_energy
            })
        else:
            logger.warning(f"System {current_system_name} has no valid similarities to other systems (likely n_systems <= 1). Skipping for most_different/most_similar classification.")
    
    
    # --- "Middle Similarity" Systems (based on average similarity) ---
    overall_mean_avg_similarity = np.mean(avg_similarities_per_system)
    
    # Calculate difference from overall mean for all systems
    middle_similarity_temp_list = []
    for i in range(n_systems):
        middle_similarity_temp_list.append({
            "system_name": system_names[i],
            "similarity_score": avg_similarities_per_system[i], # This is the average similarity
            "adsorption_energy": adsorption_energies[i],
            "diff_from_mean": np.abs(avg_similarities_per_system[i] - overall_mean_avg_similarity)
        })
    
    pool_percentage = ml_config.similarity.pool_percentage
    pool_size = int((pool_percentage / 100) * n_systems)
    
    middle_similarity_pool = sorted(middle_similarity_temp_list, key=lambda x: x['diff_from_mean'])[:pool_size]
    most_different_pool = sorted(most_different_list, key=lambda x: x['similarity_score'])[:pool_size]
    most_similar_pool = sorted(most_similar_list, key=lambda x: x['similarity_score'], reverse=True)[:pool_size]

    selection_percentage_from_pool = ml_config.similarity.selection_percentage_from_pool
    
    num_to_select_from_middle_pool = int((selection_percentage_from_pool / 100) * len(middle_similarity_pool))
    middle_similarity_list_sorted = random.sample(middle_similarity_pool, min(num_to_select_from_middle_pool, len(middle_similarity_pool)))
    
    num_to_select_from_different_pool = int((selection_percentage_from_pool / 100) * len(most_different_pool))
    most_different_list_sorted = random.sample(most_different_pool, min(num_to_select_from_different_pool, len(most_different_pool)))

    num_to_select_from_similar_pool = int((selection_percentage_from_pool / 100) * len(most_similar_pool))
    most_similar_list_sorted = random.sample(most_similar_pool, min(num_to_select_from_similar_pool, len(most_similar_pool)))

    classifications_with_scores = {
        'most_similar': most_similar_list_sorted,
        'most_different': most_different_list_sorted,
        'middle_similarity': middle_similarity_list_sorted,
    }
    
    # Also prepare overall similarity matrix data for plotting
    similarity_data_for_plotting = {
        "matrix": similarity_matrix,
        "names": system_names
    }

    # Prepare data for summary file
    overall_similarity_stats = {
        "min": np.min(avg_similarities_per_system),
        "max": np.max(avg_similarities_per_system),
        "mean": np.mean(avg_similarities_per_system),
        "median": np.median(avg_similarities_per_system),
        "std": np.std(avg_similarities_per_system)
    }

    # Prepare energy stats for summary
    # Ensure this is robust against empty lists if all systems were skipped
    total_energies_all = [res['total_energies'][0][0] for res in results if res.get('total_energies')]
    adsorption_energies_all = [res['adsorption_energies'][0][0] for res in results if res.get('adsorption_energies')]
    
    energy_stats = {}
    if total_energies_all:
        energy_stats["total_energy_min"] = np.min(total_energies_all)
        energy_stats["total_energy_max"] = np.max(total_energies_all)
        energy_stats["total_energy_mean"] = np.mean(total_energies_all)
    if adsorption_energies_all:
        energy_stats["adsorption_energy_min"] = np.min(adsorption_energies_all)
        energy_stats["adsorption_energy_max"] = np.max(adsorption_energies_all)
        energy_stats["adsorption_energy_mean"] = np.mean(adsorption_energies_all)

    classifications_summary = {
        "n_systems": n_systems,
        "classifications_with_scores": classifications_with_scores,
        "overall_similarity_stats": overall_similarity_stats,
        "energy_stats": energy_stats
    }

    logger.info("System similarity analysis and classification complete.")
    return {
        "classifications": classifications_with_scores,
        "summary_data": classifications_summary,
        "similarity_matrix_data": similarity_data_for_plotting
    }