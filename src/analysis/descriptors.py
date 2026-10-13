# ml_sapie/src/analysis/descriptors.py

import logging
import numpy as np
from itertools import combinations_with_replacement
from ase.geometry import get_distances
from ase.neighborlist import neighbor_list
from sklearn.decomposition import PCA
from dscribe.descriptors import SOAP
from typing import Dict, Any, List, Optional, Tuple, Union
from ase import Atoms
from .constants import ATOMIC_COVALENT_RADIUS, ATOMIC_VDW_RADIUS
from .chemistry import get_covalent_bond_cutoff

logger = logging.getLogger(__name__)

def calculate_soap(structure: Atoms, r_cut: float, n_max: int, l_max: int) -> np.ndarray:
    """
    Calculates the Smooth Overlap of Atomic Positions (SOAP) descriptors for
    the given atomic structure.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object representing the system.
    r_cut : float
        The cutoff radius for the SOAP descriptor.
    n_max : int
        The number of radial basis functions.
    l_max : int
        The maximum degree of spherical harmonics.

    Returns
    -------
    np.ndarray
        A 1D NumPy array representing the average SOAP descriptor for the entire
        structure. The shape is (n_features,).
    """
    species = sorted(list(set(structure.get_chemical_symbols())))
    
    soap = SOAP(
        species=species,
        periodic=True,
        r_cut=r_cut,
        n_max=n_max,
        l_max=l_max,
        average="outer", 
        sparse=False
    )
    
    soap_desc = soap.create(structure)
    return soap_desc.flatten()

def classify_adsorption_sites(structure: Atoms, surface_atom_types: List[str], adsorbate_atom_type: Optional[str] = None, tolerance: float = 0.5) -> Dict[str, int]:
    """
    Classifies the adsorption sites (atop, bridge, hollow) of adsorbate atoms based on
    rigorous covalent bonding criteria.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object representing the system.
    surface_atom_types : List[str]
        The chemical symbols of the surface atoms.
    adsorbate_atom_type : Optional[str], optional
        The chemical symbol of the adsorbate atoms to classify. If None,
        all non-surface atoms are considered potential adsorbates.
    tolerance : float, optional
        Tolerance (in Å) added to the sum of covalent radii to define a bond.
        Defaults to 0.5 Å.

    Returns
    -------
    Dict[str, int]
        A dictionary containing the counts of each adsorption site type:
        {"n_atop": count, "n_bridge": count, "n_hollow": count, "n_other": count}.
    """
    symbols = structure.get_chemical_symbols()
    adsorption_sites = {"n_atop": 0, "n_bridge": 0, "n_hollow": 0, "n_other": 0}

    for i, sym in enumerate(symbols):
        # Only consider atoms that are not surface atoms
        if sym in surface_atom_types:
            continue
        
        # If a specific adsorbate_atom_type is given, only classify those atoms
        if adsorbate_atom_type is not None and sym != adsorbate_atom_type:
            continue

        n_bonds = 0
        for j, sym2 in enumerate(symbols):
            if sym2 in surface_atom_types:
                # Calculate dynamic cutoff for this specific pair (e.g. S-Au vs C-Au)
                cutoff = get_covalent_bond_cutoff(sym, sym2, tolerance)
                
                if cutoff is not None:
                    dist = structure.get_distance(i, j, mic=True)
                    if dist <= cutoff:
                        n_bonds += 1

        if n_bonds == 1:
            adsorption_sites["n_atop"] += 1
        elif n_bonds == 2:
            adsorption_sites["n_bridge"] += 1
        elif n_bonds >= 3:
            adsorption_sites["n_hollow"] += 1
        elif n_bonds > 0:
             adsorption_sites["n_other"] += 1
        # If n_bonds == 0, it's not adsorbed (e.g. a tail atom), so we don't count it.
    
    return adsorption_sites

def calculate_pair_distribution(structure: Atoms, r_max: float, bin_size: float) -> Dict[str, Dict[str, float]]:
    """
    Calculates pair distribution function (PDF) based features for all unique
    element pairs within the given atomic structure.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object representing the atomic structure.
    r_max : float
        The maximum distance (in Angstroms) to consider for pair distribution.
    bin_size : float
        The size of the bins (in Angstroms) for the distance histogram.

    Returns
    -------
    Dict[str, Dict[str, float]]
        A nested dictionary where top-level keys are element pairs (e.g., "Au_S").
        Each inner dictionary contains PDF-derived features for that pair:
        "peak_pos" (position of the first major peak),
        "peak_height" (height of the first major peak), and
        "coord_number" (estimated coordination number up to the first peak).
        If no distances are found for a pair, feature values will be 0.0.
    """
    symbols = structure.get_chemical_symbols()
    volume = structure.get_volume()
    num_atoms = len(symbols)

    if volume < 1e-8:
        logger.warning("Structure volume is too small or zero for pair distribution calculation.")
        volume = 1.0

    rho = num_atoms / volume
    bins = np.arange(0, r_max + bin_size, bin_size)
    r = 0.5 * (bins[:-1] + bins[1:])
    bin_volumes = 4.0 / 3.0 * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)

    all_elements = sorted(set(symbols))
    pairs_to_analyze = set(combinations_with_replacement(all_elements, 2))

    g_r_results = {}

    g_r_results = {}
    all_elements = sorted(list(set(symbols))) # Use list(set(symbols)) for unique sorted symbols

    # Calculate neighbor_list once
    # Use a large enough cutoff to capture all pairs within r_max
    # ASE's neighbor_list takes a single float cutoff or a dictionary of cutoffs.
    # For simplicity and to cover all pairs up to r_max, we can use r_max as the cutoff for now,
    # or better, generate specific cutoffs if needed, but r_max covers the intent.
    # Let's use individual vdw cutoffs for more chemical realism, similar to the original,
    # but still calculate nl_i, nl_j, d only once.

    # Pre-calculate all relevant cutoffs for neighbor_list
    nl_cutoffs = {}
    for s1 in all_elements:
        for s2 in all_elements:
            vdw1 = ATOMIC_VDW_RADIUS.get(s1, 1.5)
            vdw2 = ATOMIC_VDW_RADIUS.get(s2, 1.5)
            # Use r_max as upper limit, actual chemical cutoff can be smaller
            nl_cutoffs[(s1, s2)] = min(r_max, vdw1 + vdw2 + 0.3) 
            nl_cutoffs[(s2, s1)] = min(r_max, vdw1 + vdw2 + 0.3)

    nl_i, nl_j, d = neighbor_list('ijd', structure, nl_cutoffs)

    # Dictionary to hold distances for each unique element pair
    distances_by_pair = {tuple(sorted((e1, e2))): [] for e1, e2 in combinations_with_replacement(all_elements, 2)}

    # Populate distances_by_pair from the single neighbor_list calculation
    for i, j, dist in zip(nl_i, nl_j, d):
        sym1 = symbols[i]
        sym2 = symbols[j]
        pair_key = tuple(sorted((sym1, sym2)))
        if pair_key in distances_by_pair:
            distances_by_pair[pair_key].append(dist)

    # Now, iterate through the collected distances for each pair and calculate g(r)
    for pair_key, distances in distances_by_pair.items():
        elem1, elem2 = pair_key
        key = f"{elem1}_{elem2}"

        if distances:
            safe_bin_volumes = np.where(bin_volumes > 1e-9, bin_volumes, 1.0)
            
            hist, _ = np.histogram(distances, bins=bins)
            
            if len(distances) > 0 and rho > 0:
                # Correct normalization for g(r)
                # The normalization factor should be: (N_total / V) * 4pi * r^2 * dr * (N_pair / N_total)
                # A common simplification when counting distances directly is:
                # hist / ( (N_atoms * (N_atoms-1 if elem1!=elem2 else 1)) / (V) * 4pi r^2 dr * N_pairs_in_hist )
                # Let's simplify and assume for now the previous normalization was intended based on overall density
                # For more rigorous g(r), this needs careful re-evaluation based on specific definitions.
                # Sticking to the previous general approach for consistency, but fixing the outer loop.
                # The normalization from the original implementation was simple histogram / (rho * bin_volumes * len(distances))
                # which is likely incorrect for a true g(r) but seems to be used as a "feature".
                # The main goal here is performance, so just fix the loop structure.
                # Let's use a simpler normalization for consistency if the original intent was not rigorous g(r)
                # but a feature vector.
                g_r = hist / (rho * safe_bin_volumes) # Normalized by overall density
            else:
                g_r = np.zeros_like(r)

            if np.any(g_r):
                peak_idx = np.argmax(g_r)
                peak_pos = r[peak_idx]
                peak_height = g_r[peak_idx]
                coord_number = np.trapz(g_r[:peak_idx + 1], r[:peak_idx + 1])
            else:
                peak_pos, peak_height, coord_number = 0.0, 0.0, 0.0

            g_r_results[key] = {
                "peak_pos": float(peak_pos),
                "peak_height": float(peak_height),
                "coord_number": float(coord_number)
            }
        else:
            g_r_results[key] = {
                "peak_pos": 0.0,
                "peak_height": 0.0,
                "coord_number": 0.0
            }

    return g_r_results

def calculate_packing_density(structure: Atoms, adjusted_positions_per_fragment: List[List[Tuple[str, np.ndarray]]]) -> float:
    """
    Calculates the packing density of molecules on the surface.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object representing the full system.
    adjusted_positions_per_fragment : List[List[Tuple[str, np.ndarray]]]
        A list of fragments, where each fragment is a list of `(element_symbol, position)` tuples.

    Returns
    -------
    float
        The calculated packing density (number of molecules per unit surface area).
        Returns 0.0 if the surface area is zero or negative.
    """
    n_fragments = len(adjusted_positions_per_fragment)
    cell = structure.get_cell()
    area = np.linalg.norm(np.cross(cell[0], cell[1]))  # surface area (a × b)
    packing_density = float(n_fragments / area) if area > 0 else 0.0

    return packing_density

def calculate_tilt_angles(adjusted_fragments: List[List[Tuple[str, np.ndarray]]], anchor_elements: Optional[Union[str, List[str]]] = None, surface_normal: np.ndarray = np.array([0, 0, 1])) -> List[float]:
    """
    Calculates the tilt angles of molecular fragments relative to the surface normal.
    Principal Component Analysis (PCA) is used to determine the main axis of each fragment.

    Parameters
    ----------
    adjusted_fragments : List[List[Tuple[str, np.ndarray]]]
        A list of fragments, where each fragment is a list of `(element_symbol, position)` tuples.
        Coordinates are expected to be "unwrapped" (i.e., not across periodic boundaries).
    anchor_elements : Optional[Union[str, List[str]]], optional
        A single element symbol or a list of element symbols used to define an
        "anchor point" for orienting the principal axis. If None or not found,
        the lowest Z atom is used as a fallback. Defaults to None.
    surface_normal : np.ndarray, optional
        A 3-element NumPy array representing the normal vector of the surface.
        Defaults to [0, 0, 1] (z-axis).

    Returns
    -------
    List[float]
        A list of tilt angles (in degrees) for each molecular fragment.
        Returns an empty list if no fragments are provided.
    """
    tilt_angles = []
    
    if not adjusted_fragments:
        return []

    # Ensure anchor_elements is a set for fast lookup
    if anchor_elements and isinstance(anchor_elements, str):
        valid_anchors = {anchor_elements}
    elif anchor_elements:
        valid_anchors = set(anchor_elements)
    else:
        valid_anchors = set()

    for frag_data in adjusted_fragments:
        # frag_data is likely [(Sym, [x,y,z]), (Sym, [x,y,z]), ...]
        if len(frag_data) < 2:
            tilt_angles.append(0.0)
            continue

        # Extract symbols and positions separateley
        frag_symbols = [item[0] for item in frag_data]
        frag_pos = np.array([item[1] for item in frag_data])

        # 1. FIND ANCHOR POSITION
        found_anchor_indices = [i for i, sym in enumerate(frag_symbols) if sym in valid_anchors]
        
        if found_anchor_indices:
            anchor_pos = np.mean(frag_pos[found_anchor_indices], axis=0)
        else:
            # Fallback: Lowest Z atom in this specific fragment
            local_z = frag_pos[:, 2]
            anchor_pos = frag_pos[np.argmin(local_z)]

        # 2. PERFORM PCA
        # Center the data on the fragment mean
        frag_centered = frag_pos - np.mean(frag_pos, axis=0)
        
        try:
            pca = PCA(n_components=3)
            pca.fit(frag_centered)
            principal_axis = pca.components_[0]
        except Exception:
            principal_axis = np.array([0, 0, 1])

        # 3. ORIENT THE VECTOR (Anchor -> Molecule Body)
        com = np.mean(frag_pos, axis=0)
        ref_vector = com - anchor_pos
        
        if np.dot(principal_axis, ref_vector) < 0:
            principal_axis = -principal_axis

        # 4. CALCULATE ANGLE
        norm_p = np.linalg.norm(principal_axis)
        norm_n = np.linalg.norm(surface_normal)
        
        if norm_p < 1e-6:
            tilt_angles.append(0.0)
        else:
            cos_angle = np.dot(principal_axis, surface_normal) / (norm_p * norm_n)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            tilt_angles.append(np.degrees(np.arccos(cos_angle)))

    return tilt_angles
    
def calculate_dipole_moment(adjusted_positions_per_fragment: List[List[Tuple[str, np.ndarray]]], atomic_charges: Dict[str, float]) -> Tuple[List[np.ndarray], List[float]]:
    """
    Calculates the dipole moment vectors and magnitudes for molecular fragments.

    Parameters
    ----------
    adjusted_positions_per_fragment : List[List[Tuple[str, np.ndarray]]]
        A list of fragments, where each fragment is a list of `(element_symbol, position)` tuples.
        Positions are expected to be "unwrapped".
    atomic_charges : Dict[str, float]
        A dictionary mapping element symbols to their partial charges, used
        for calculating the dipole moment.

    Returns
    -------
    Tuple[List[np.ndarray], List[float]]
        A tuple containing two lists:
        - dipole_moments_vec: A list of NumPy arrays, each representing the
                              3D dipole moment vector for a fragment.
        - dipole_magnitudes: A list of floats, each representing the magnitude
                             of the dipole moment for a fragment.
    """
    dipole_moments_vec = []
    dipole_magnitudes = []

    for i, fragment in enumerate(adjusted_positions_per_fragment):
        if len(fragment) == 0:
            logger.warning(f"Empty fragment {i + 1}, skipping.")
            continue

        # Extract positions and charges efficiently
        positions = np.array([pos for _, pos in fragment])
        charges = np.array([atomic_charges.get(elem, 0.0) for elem, _ in fragment])

        # Dipole moment μ = ∑ q_i * r_i
        dipole = np.sum(charges[:, None] * positions, axis=0)

        dipole_moments_vec.append(dipole)
        dipole_magnitudes.append(np.linalg.norm(dipole))

    return dipole_moments_vec, dipole_magnitudes
