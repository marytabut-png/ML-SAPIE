# ml_sapie/src/analysis/chemistry.py

import hashlib
import logging
import numpy as np
from collections import Counter
from ase.geometry import find_mic
from ase.data import atomic_numbers, atomic_masses, covalent_radii
from typing import List, Dict, Any, Optional, Tuple, Union # Added for type hinting
from ase import Atoms # Added for type hinting

# New imports for the added functions
from ase.neighborlist import neighbor_list

from .constants import ATOMIC_COVALENT_RADIUS, DEFAULT_ATOMIC_CHARGES # DEFAULT_ATOMIC_CHARGES is needed for dipole moment calculation

logger = logging.getLogger(__name__)

def same_formula(mol_formula: Counter, ref_formula: Counter) -> bool:
    """
    Compares two molecular formulas (represented as Counter objects) to check
    if they are chemically equivalent (i.e., contain the same elements in
    the same quantities).

    Parameters
    ----------
    mol_formula : Counter
        A Counter object representing the molecular formula of the first molecule.
    ref_formula : Counter
        A Counter object representing the molecular formula of the second (reference) molecule.

    Returns
    -------
    bool
        True if the formulas are equivalent, False otherwise.
    """
    return Counter(mol_formula) == Counter(ref_formula)

def get_covalent_bond_cutoff(elem1: str, elem2: str, tolerance_bond_cutoff: float) -> Optional[float]:
    """
    Calculate the covalent bond cutoff between two elements.

    Parameters
    ----------
    elem1 : str
        Symbol of the first element.
    elem2 : str
        Symbol of the second element.
    tolerance_bond_cutoff : float
        Tolerance to add to the sum of covalent radii.

    Returns
    -------
    float or None
        The covalent bond cutoff, or None if radii are not found.
    """
    r1 = ATOMIC_COVALENT_RADIUS.get(elem1)
    r2 = ATOMIC_COVALENT_RADIUS.get(elem2)
    if r1 is None or r2 is None:
        return None
    return r1 + r2 + tolerance_bond_cutoff

def fragment_molecules(structure: Atoms, tolerance_bond_cutoff: float, surface_atom_types: List[str], ad_atom_type: Optional[str] = None) -> List[List[int]]:
    """
    Fragments an ASE structure into individual molecules, distinguishing them
    from the surface and any ad-atoms directly bonded to the surface.

    Parameters
    ----------
    structure : Atoms
        The ASE Atoms object representing the full system (surface + adsorbate(s)).
    tolerance_bond_cutoff : float
        A tolerance value (in Angstroms) added to the sum of covalent radii
        to determine bond cutoffs.
    surface_atom_types : List[str]
        The chemical symbols of the main surface atoms (e.g., ['Au'] or ['Ti', 'O']).
    ad_atom_type : Optional[str], optional
        The chemical symbol of an ad-atom type (e.g., 'Ag') that, if
        covalently bonded to the surface, should be considered part of
        the surface rather than a separate fragment. Defaults to None.

    Returns
    -------
    List[List[int]]
        A list of lists, where each inner list contains the atom indices
        belonging to a single molecular fragment. Returns an empty list
        if no fragments are found.
    """
    atom_symbols = structure.get_chemical_symbols()
    
    # 1. Identify all atoms that are part of the surface
    bulk_indices = [i for i, s in enumerate(atom_symbols) if s in surface_atom_types]

    # 2. Determine which atoms are "Non-Surface" (Candidates for fragments)
    indices_to_fragment = []

    for i, symbol in enumerate(atom_symbols):
        # A. Is it part of the bulk surface? -> Skip
        if symbol in surface_atom_types:
            continue
        
        # B. Is it an Ad-Atom Type? -> Check connectivity to Bulk
        if ad_atom_type and symbol == ad_atom_type:
            is_bonded_to_surface = False
            for surf_type in surface_atom_types:
                # Get indices for this specific surface type
                surf_type_indices = [idx for idx in bulk_indices if atom_symbols[idx] == surf_type]
                if not surf_type_indices:
                    continue

                cutoff = get_covalent_bond_cutoff(symbol, surf_type, tolerance_bond_cutoff)
                
                if cutoff is not None:
                    distances = structure.get_distances(i, surf_type_indices, mic=True)
                    if np.min(distances) <= cutoff:
                        is_bonded_to_surface = True
                        break  # Found a bond, no need to check other surface types
            
            if is_bonded_to_surface:
                # It is bonded to the surface -> Treat as part of surface -> Skip
                continue
        
        # C. If we reached here, it's likely part of the molecule -> Keep
        indices_to_fragment.append(i)

    if not indices_to_fragment:
        # It's not an error to have no fragments, just a warning.
        # logger.warning(f"In structure {structure.get_chemical_formula()}, no valid molecule atoms found (Surface: {surface_atom_types}, Ad-Atom: {ad_atom_type}).")
        return []

    # 3. Build Connectivity Matrix ONLY for the filtered indices
    cutoffs = { (s1,s2): get_covalent_bond_cutoff(s1,s2,tolerance_bond_cutoff) for s1 in set(atom_symbols) for s2 in set(atom_symbols) if get_covalent_bond_cutoff(s1,s2,tolerance_bond_cutoff) is not None }
    nl_i, nl_j = neighbor_list('ij', structure, cutoffs)
    
    num_atoms = len(indices_to_fragment)
    idx_map = {original_idx: i for i, original_idx in enumerate(indices_to_fragment)}
    connectivity_matrix = np.zeros((num_atoms, num_atoms), dtype=bool)
    
    for i, j in zip(nl_i, nl_j):
        if i in idx_map and j in idx_map:
            mapped_i, mapped_j = idx_map[i], idx_map[j]
            connectivity_matrix[mapped_i, mapped_j] = True
    
    # 4. Cluster into Fragments
    fragments = []
    unvisited_atoms = set(range(num_atoms))
    
    while unvisited_atoms:
        stack = [unvisited_atoms.pop()]
        fragment = []

        while stack:
            idx = stack.pop()
            if idx not in fragment:
                fragment.append(idx)

            neighbors = np.where(connectivity_matrix[idx])[0]
            for n in neighbors:
                if n in unvisited_atoms:
                    stack.append(n)
                    unvisited_atoms.remove(n)
        
        original_indices_in_fragment = [indices_to_fragment[i] for i in fragment]
        fragments.append(original_indices_in_fragment)

    if not fragments:
        logger.warning(f"Fragmentation failed for {structure.get_chemical_formula()}. No fragments were assembled.")

    return fragments

def adjust_fragment_coordinates(structure: Atoms, fragments: List[List[int]]) -> List[List[Tuple[str, np.ndarray]]]:
    """
    Adjusts coordinates of fragments so that each is positioned relative to its first atom
    using the minimum image convention (MIC).

    Parameters:
        structure (Atoms): ASE Atoms object with periodic boundary conditions.
        fragments (List[List[int]]):
            List of fragments, where each fragment is a list of atom indices.

    Returns:
        List of fragments, each as a list of (element_symbol, adjusted_position) tuples.
    """
    adjusted_positions_per_fragment = []
    cell = structure.get_cell()
    symbols = structure.get_chemical_symbols()
    positions = structure.get_positions()

    for fragment_indices in fragments:
        if not fragment_indices:
            continue

        ref_pos = positions[fragment_indices[0]]
        fragment_data = []

        for idx in fragment_indices:
            raw_pos = positions[idx]
            diff_vector, _ = find_mic(raw_pos - ref_pos, cell)
            adjusted_pos = ref_pos + diff_vector
            symbol = symbols[idx]
            fragment_data.append((symbol, adjusted_pos))

        adjusted_positions_per_fragment.append(fragment_data)

    return adjusted_positions_per_fragment


def calculate_adsorption_energy(
    system_name: str,
    total_energies_list: List[Tuple[float, str]],
    fragment_structures: List[List[Tuple[str, np.ndarray]]],
    surface_gas_phase_energy: float,
    reference_gas_phase_energies: Dict[str, float],
    reactive_states: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """
    Calculates the adsorption energy of a system based on its total energy,
    the energy of the clean surface, and the gas-phase energies of its fragments.

    Parameters
    ----------
    system_name : str
        The name of the system being analyzed.
    total_energies_list : List[Tuple[float, str]]
        A list containing the total DFT energy of the full system, typically
        as a tuple `(energy_value, system_name)`.
    fragment_structures : List[List[Tuple[str, np.ndarray]]]
        A list of fragments, where each fragment is a list of `(element_symbol, position)` tuples.
    surface_gas_phase_energy : float
        The calculated total energy of the clean surface in its gas phase.
    reference_gas_phase_energies : Dict[str, float]
        A dictionary mapping molecular formulas (e.g., "CH4") to their
        calculated gas-phase energies (in eV).

    Returns
    -------
    Optional[float]
        The calculated adsorption energy in eV, or None if any fragment's
        gas-phase reference energy is not found in `reference_gas_phase_energies`.
    """
    if not total_energies_list:
        logger.warning("No total energy provided.")
        return None

    adsorption_energies = []
    total_energy_val = total_energies_list[0][0]

    # Step 1: Get surface reference energy
    surface_energy = surface_gas_phase_energy

    # Step 2: Check all fragments are known (see input)
    reference_energy = 0.0
    reactive_correction = 0.0
    reactive_cfg = reactive_states or {}
    reactive_enabled = bool(reactive_cfg.get("enabled", False))
    mu_map = reactive_cfg.get("reservoir_chemical_potentials", {}) or {}
    state_map = reactive_cfg.get("state_stoichiometries", {}) or {}
    default_nu = reactive_cfg.get("default_state_stoichiometry", {}) or {}

    for frag in fragment_structures:
        elements = sorted([e for e, _ in frag])
        key = elements_to_formula(elements)  # E.g., "C3H7NO2S"
        if key in reference_gas_phase_energies:
            reference_energy += reference_gas_phase_energies[key]
            if reactive_enabled:
                nu_map = state_map.get(key, default_nu)
                for species, nu in nu_map.items():
                    if species not in mu_map:
                        logger.warning(
                            f"Reactive states enabled but missing chemical potential for '{species}' "
                            f"(formula {key}, system {system_name}). Skipping adsorption energy."
                        )
                        return None
                    reactive_correction += float(nu) * float(mu_map[species])
        else:
            logger.warning(f"Fragment with formula '{key}' in system {system_name} has no reference gas-phase energy. Skipping adsorption energy calculation for this system.")
            return None

    # Step 3: Compute adsorption energy
    adsorption_energy = (total_energy_val - surface_energy - reference_energy + reactive_correction)
    logger.debug("System {}: Total energy = {:.3f} eV, Adsorption energy = {:.3f} eV".format(
        system_name, total_energy_val, adsorption_energy))
    
    return adsorption_energy

def elements_to_formula(elements: List[str]) -> str:
    """
    Generates a chemical formula string from a list of element symbols.
    The formula is ordered by C, then H, then other elements alphabetically.

    Parameters
    ----------
    elements : List[str]
        A list of chemical element symbols (e.g., ["C", "C", "H", "O"]).

    Returns
    -------
    str
        The formatted chemical formula string (e.g., "C2HO").
    """
    counts = Counter(elements)
    # Sort by element symbol alphabetically, or by convention (C, H, then others)
    order = ['C', 'H'] + sorted(e for e in counts if e not in ('C', 'H'))
    formula = ''
    for elem in order:
        if elem in counts:
            count = counts[elem]
            formula += elem + (str(count) if count > 1 else '')
    return formula
    
def calculate_center_of_mass(adjusted_positions_per_fragment: List[List[Tuple[str, np.ndarray]]], system_name: str = "default") -> List[np.ndarray]:
    """
    Calculate the center of mass (COM) for each fragment.

    Parameters:
        adjusted_positions_per_fragment (list[list[tuple[str, np.ndarray]]]):
            List of fragments, each a list of (element_symbol, position) tuples.
        system_name (str): Optional system label (for logging).

    Returns:
        list[np.ndarray]: List of COM coordinates for each fragment.
    """
    centers_of_mass = []

    for fragment in adjusted_positions_per_fragment:
        positions_in_fragment = []
        masses_in_fragment = []

        for element_symbol, pos in fragment:
            try:
                atom_mass = atomic_masses[atomic_numbers[element_symbol]]
                positions_in_fragment.append(np.array(pos))
                masses_in_fragment.append(atom_mass)
            except KeyError:
                logger.warning("Could not find mass for element {}. Skipping for COM.".format(element_symbol))
                continue

        if not positions_in_fragment:
            continue

        positions_in_fragment = np.array(positions_in_fragment)
        masses_in_fragment = np.array(masses_in_fragment)

        total_mass = np.sum(masses_in_fragment)
        if total_mass > 1e-9:
            center_of_mass = np.sum(positions_in_fragment * masses_in_fragment[:, np.newaxis], axis=0) / total_mass
            centers_of_mass.append(center_of_mass)
        else:
            logger.warning("Fragment has zero or negligible total mass, skipping COM calculation.")

    return centers_of_mass

def calculate_inter_fragment_distances(centers_of_mass: List[np.ndarray], cell: Any, replication: int = 6) -> Dict[str, Any]:
    """
    Calculate inter-fragment distances.

    Parameters
    ----------
    centers_of_mass : list
        List of COM coordinates for each fragment.
    cell : 3x3 array
        The unit cell of the system.
    replication : int, optional
        Number of periodic images to consider in each direction, by default 6

    Returns
    -------
    dict
        A dictionary containing the number of fragments, the centers of mass, and the distance matrix.
    """
    num_centers = len(centers_of_mass)
    com_array = np.array(centers_of_mass)

    distance_matrix = np.zeros((num_centers, num_centers))

    for i in range(num_centers):
        for j in range(i + 1, num_centers):
            diff_vector = com_array[j] - com_array[i]
            # Use find_mic to get the shortest periodic image distance
            mic_diff_vector, _ = find_mic(diff_vector, cell)
            distance = np.linalg.norm(mic_diff_vector)
            
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance  # symmetric

    return {
        "n_fragments": num_centers,
        "centers_of_mass": com_array.tolist(),
        "distance_matrix": distance_matrix.tolist()
    }

def compute_3d_structure_hash(atoms: Atoms) -> str:
    """
    Hash a molecule based on its 3D distance matrix + element symbols.
    Treats enantiomers as distinct (unlike formula-only hashes).
    Uses SHA-256 for deterministic results across Python sessions.
    """
    try:
        positions = atoms.get_positions()
        distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
        distances_rounded = np.round(distances, decimals=2)
        formula = atoms.get_chemical_formula()
        symbols_str = ",".join(atoms.get_chemical_symbols())
        header = (formula + "|" + symbols_str).encode()
        return hashlib.sha256(header + distances_rounded.tobytes()).hexdigest()
    except Exception:
        return hashlib.sha256(atoms.get_chemical_formula().encode()).hexdigest()
