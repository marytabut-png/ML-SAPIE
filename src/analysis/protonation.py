import logging
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from typing import Dict, List

logger = logging.getLogger(__name__)


def detect_protonation_state(fragment: Atoms) -> str:
    """
    Determine protonation state by analyzing hydrogen count on heteroatoms.
    
    Identifies chemical groups like COOH, COO-, NH3+, NH2, etc. by counting
    hydrogens bonded to key heteroatoms (C, N, O, S).
    
    Returns strings like:
    - 'COOH.NH3+' : carboxylic acid + ammonium
    - 'COO-.NH3+' : carboxylate + ammonium
    - 'COO-.NH2' : carboxylate + amine
    - 'COOH.NH2' : carboxylic acid + amine
    
    Parameters
    ----------
    fragment : Atoms
        ASE Atoms object representing the molecule/fragment
    
    Returns
    -------
    str
        Protonation state identifier (e.g., 'COOH.NH3+') or 'unknown'
    """
    try:
        symbols = fragment.get_chemical_symbols()
        
        # Build neighbor list to find bonds
        nl_i, nl_j = _build_neighbor_list(fragment)
        
        # Count hydrogens bonded to each atom
        h_count = {i: 0 for i in range(len(fragment))}
        for i, j in zip(nl_i, nl_j):
            if symbols[i] == 'H':
                h_count[j] += 1
            elif symbols[j] == 'H':
                h_count[i] += 1
        
        groups = []
        
        # Detect carboxylic/carboxylate groups (C bonded to O).
        # A carboxyl C has TWO O neighbors: carbonyl C=O (no H) and hydroxyl C-OH (1H).
        # We must check ALL O neighbors before deciding — stopping at the first O is wrong
        # because the carbonyl O (no H) is often encountered first, making COOH look like COO-.
        carboxylic_detected = False
        for i, symbol in enumerate(symbols):
            if symbol == 'C' and not carboxylic_detected:
                neighbors = _get_neighbors(i, nl_i, nl_j)
                o_neighbors = [j for j in neighbors if symbols[j] == 'O']
                if o_neighbors:
                    # COOH if ANY oxygen neighbor carries an H; COO- only if none do
                    has_h_on_o = any(h_count.get(j, 0) > 0 for j in o_neighbors)
                    groups.append('COOH' if has_h_on_o else 'COO-')
                    carboxylic_detected = True
        
        # Detect amino/ammonium groups (N)
        for i, symbol in enumerate(symbols):
            if symbol == 'N':
                h_on_n = h_count.get(i, 0)
                if h_on_n >= 3:
                    groups.append('NH3+')  # 3 H = ammonium
                elif h_on_n == 2:
                    groups.append('NH2')   # 2 H = primary amine
                elif h_on_n == 1:
                    groups.append('NH')    # 1 H = secondary amine
                else:
                    groups.append('N')     # 0 H = tertiary amine
        
        # Detect thiol/thiolate groups (S bonded to H)
        for i, symbol in enumerate(symbols):
            if symbol == 'S':
                h_on_s = h_count.get(i, 0)
                if h_on_s > 0:
                    groups.append('SH')    # Thiol
                else:
                    groups.append('S-')    # Thiolate
        
        # Combine groups into single string
        if groups:
            protonation_state = '.'.join(sorted(set(groups)))
        else:
            protonation_state = 'unknown'
        
        return protonation_state
        
    except Exception as e:
        logger.debug(f"Error detecting protonation state: {e}")
        return 'unknown'


def _build_neighbor_list(atoms: Atoms, cutoff: float = 1.7):
    """
    Build neighbor list from ASE Atoms object.
    
    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    cutoff : float
        Distance cutoff for bonds in Angstroms
    
    Returns
    -------
    tuple
        (nl_i, nl_j) indices of bonded atom pairs
    """
    try:
        # Fragment molecules are isolated (no cell/PBC), so pass the cutoff as a plain
        # float.  ASE neighbor_list does NOT accept {'default': x} — that silently
        # returns no pairs and breaks bond detection.
        nl_i, nl_j = neighbor_list('ij', atoms, cutoff)
        return nl_i, nl_j

    except Exception as e:
        logger.debug(f"Error building neighbor list: {e}")
        return np.array([], dtype=int), np.array([], dtype=int)


def _get_neighbors(atom_idx: int, nl_i: np.ndarray, nl_j: np.ndarray) -> List[int]:
    """
    Get all neighbors of an atom from neighbor list.
    
    Parameters
    ----------
    atom_idx : int
        Index of the atom
    nl_i, nl_j : np.ndarray
        Neighbor list from neighbor_list()
    
    Returns
    -------
    list
        Indices of neighboring atoms
    """
    neighbors = []
    for i, j in zip(nl_i, nl_j):
        if i == atom_idx:
            neighbors.append(j)
        elif j == atom_idx:
            neighbors.append(i)
    return neighbors
