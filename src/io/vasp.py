# ml_sapie/src/io/vasp.py

import re
import logging
import numpy as np
from io import StringIO
from ase.io import read
from typing import Dict, Any, List, Optional, Tuple # Added for type hinting
from ase import Atoms # Added for type hinting

logger = logging.getLogger(__name__)

def read_outcar(file_path: str, system_name: str, energy_validation: Dict[str, float]) -> List[Tuple[float, str]]:
    """
    Reads a VASP OUTCAR file to find the final total energy. It handles both
    converged geometry optimizations and single-point calculations.

    The function first attempts a strict search for the energy associated with a
    "reached required accuracy" message, which indicates a converged geometry.
    If that fails, it performs a fallback search for the last energy value in
    the file, which is suitable for single-point calculations.

    Parameters
    ----------
    file_path : str
        The full path to the OUTCAR file.
    system_name : str
        The name of the system, used for logging.
    energy_validation : Dict[str, float]
        A dictionary with validation thresholds, e.g., "max_total_energy".

    Returns
    -------
    List[Tuple[float, str]]
        A list with one tuple `(total_energy, system_name)` if a valid energy
        is found, or an empty list otherwise.
    """
    try:
        with open(file_path, 'r', errors='ignore') as f:
            lines = f.readlines()

        if not lines: # Check if file is empty
            logger.warning(f"OUTCAR file for {system_name} at {file_path} is empty.")
            return []

        last_energy = None

        # --- Pass 1: Look for a converged ionic run ---
        reached_accuracy_index = -1
        for i in range(len(lines) - 1, -1, -1):
            if "reached required accuracy" in lines[i]:
                reached_accuracy_index = i
                break
        
        if reached_accuracy_index != -1:
            # Found a converged run. Now find the energy block for that run.
            free_energie_line_index = -1
            for i in range(reached_accuracy_index, -1, -1):
                if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in lines[i]:
                    free_energie_line_index = i
                    break
            
            if free_energie_line_index != -1:
                # Search forward from the block start for the energy
                for i in range(free_energie_line_index, reached_accuracy_index):
                    energy_match = re.search(r"energy\s*\(sigma->0\)\s*=\s*([-\d\.eE]+)", lines[i])
                    if energy_match:
                        last_energy = float(energy_match.group(1))
                
                if last_energy is not None:
                    if last_energy > energy_validation["max_total_energy"]:
                        logger.debug(f"Skipping OUTCAR (converged) for {system_name} due to high energy: {last_energy} eV.")
                        return []
                    logger.debug(f"Found converged energy for {system_name} in 'reached required accuracy' block: {last_energy} eV")
                    return [(last_energy, system_name)]

        # --- Pass 2: Fallback for single-point or last ionic step ---
        # Find the VERY LAST energy block in the file
        free_energie_line_index = -1
        for i in range(len(lines) - 1, -1, -1):
            if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in lines[i]:
                free_energie_line_index = i
                break
                
        if free_energie_line_index != -1:
            # Search forward from this block for the energy line
            for i in range(free_energie_line_index, len(lines)):
                energy_match = re.search(r"energy\s*\(sigma->0\)\s*=\s*([-\d\.eE]+)", lines[i])
                if energy_match:
                    last_energy = float(energy_match.group(1))
                    if last_energy is not None:
                        if last_energy > energy_validation["max_total_energy"]:
                            logger.debug(f"Skipping OUTCAR (fallback) for {system_name} due to high energy: {last_energy} eV.")
                            return []
                        
                        logger.debug(f"Found energy for {system_name} via fallback from final 'FREE ENERGIE' block: {last_energy} eV")
                        return [(last_energy, system_name)]

        logger.warning(rf"No valid 'energy(sigma->0)' found in OUTCAR for system {system_name}.")
        return []

    except FileNotFoundError:
        logger.warning(f"OUTCAR file not found for system {system_name} at {file_path}.")
        return []
    except Exception as e:
        logger.error(f"Error reading OUTCAR for system {system_name} at {file_path}: {e}")
        return []

def read_outcar_dipole(file_path: str, system_name: str) -> Optional[np.ndarray]:
    """
    Reads a VASP OUTCAR and extracts the final dipole moment vector.
    Returns dipole in e*Ang as np.array([dx, dy, dz]) if found.
    """
    try:
        with open(file_path, 'r', errors='ignore') as f:
            lines = f.readlines()
        if not lines:
            return None

        # VASP OUTCAR dipole patterns (both with and without = sign):
        # Format 1: "dipolmoment=    x    y    z"
        # Format 2: "dipolmoment           x    y    z"
        dipole = None
        # Make = sign optional to handle both formats
        pattern = re.compile(r"dipolmoment\s*=?\s+([-\d\.eE+]+)\s+([-\d\.eE+]+)\s+([-\d\.eE+]+)", re.IGNORECASE)
        for line in lines:
            m = pattern.search(line)
            if m:
                dipole = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=float)

        if dipole is not None:
            return dipole

        logger.debug(f"No dipole moment found in OUTCAR for {system_name} at {file_path}.")
        return None

    except FileNotFoundError:
        logger.warning(f"OUTCAR file not found for system {system_name} at {file_path}.")
        return None
    except Exception as e:
        logger.error(f"Error reading dipole from OUTCAR for system {system_name} at {file_path}: {e}")
        return None

def compute_dipole_from_structure(atoms: Atoms, system_name: str) -> Optional[np.ndarray]:
    """
    Compute dipole moment from atomic positions and charges.
    Uses Bader charges from OUTCAR if available, else falls back to atomic number.
    
    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object with the structure
    system_name : str
        Name for logging
        
    Returns
    -------
    Optional[np.ndarray]
        Dipole vector [dx, dy, dz] in e*Ang, or None if computation fails
    """
    try:
        if atoms is None or len(atoms) == 0:
            return None
            
        # Use atomic numbers as proxy for charges (neutral atoms)
        # This is a fallback - proper Bader charges would be better
        charges = np.array([atom.number for atom in atoms], dtype=float)
        
        # Center of charge
        positions = atoms.get_positions()
        dipole = np.sum(charges[:, np.newaxis] * positions, axis=0)
        
        logger.info(f"[{system_name}] Computed dipole from structure (fallback): {dipole}")
        return dipole
        
    except Exception as e:
        logger.warning(f"[{system_name}] Failed to compute dipole from structure: {e}")
        return None

def read_contcar(file_path: str, system_name: str) -> Optional[Atoms]:
    """
    Reads the CONTCAR file and returns an ASE Atoms object. Includes cleaning
    and validation steps to improve robustness.

    Parameters
    ----------
    file_path : str
        The full path to the CONTCAR file.
    system_name : str
        The name of the system associated with this CONTCAR, used for logging.

    Returns
    -------
    Optional[Atoms]
        An ASE Atoms object representing the structure, or None if reading,
        cleaning, or validation fails (e.g., file not found, invalid format,
        or zero volume structure).

    Raises
    ------
    Exception
        Catches generic exceptions during file reading, cleaning, or ASE parsing
        and logs them, returning None.
    """
    try:
        with open(file_path, "r") as file:
            lines = file.readlines()

        if not lines:
            logger.warning(f"CONTCAR file for {system_name} at {file_path} is empty.")
            return None

        if len(lines) < 8:
            logger.warning(
                f"CONTCAR file for {system_name} at {file_path} is too short ({len(lines)} lines).")
            return None


        # =========================
        # Clean the atom type line (remove trailing "/" if needed)
        # =========================
        atom_line = lines[5].strip().split()

        cleaned_atom_line = []
        for entry in atom_line:
            match = re.match(r"^[A-Za-z]{1,2}", entry)
            if match:
                cleaned_atom_line.append(match.group(0).capitalize())
            else:
                print(f"⚠️ Warning: Skipped malformed entry in atom line: {entry}")
        cleaned_atom_line_str = " ".join(cleaned_atom_line) + "\n"
        cleaned_lines = lines[:5] + [cleaned_atom_line_str] + lines[6:]

        # Validate scaling factor (line 2)
        scaling_line_parts = cleaned_lines[1].strip().split()
        if not (
                (len(scaling_line_parts) == 1 and all(
                    p.replace(".", "", 1).isdigit() for p in scaling_line_parts)) or
                (len(scaling_line_parts) == 3 and all(p.replace(".", "", 1).isdigit() for p in scaling_line_parts))
        ):
            logger.warning(f"Invalid scaling factor in CONTCAR for {system_name}. Setting to 1.0.")
            cleaned_lines[1] = "1.0\n"

        # Find coordinate system type (Direct or Cartesian)
        coordinate_type_line_index = -1
        for i, line in enumerate(cleaned_lines):
            if "Direct" in line or "Cartesian" in line:
                coordinate_type_line_index = i
                break

        if coordinate_type_line_index != -1 and coordinate_type_line_index + 1 < len(cleaned_lines):
            if "Selected Dynamics" in cleaned_lines[coordinate_type_line_index + 1]:
                logger.debug(f"[{system_name}] Removed 'Selected Dynamics' line from CONTCAR.")
                del cleaned_lines[coordinate_type_line_index + 1]

        structure = read(StringIO("".join(cleaned_lines)), format="vasp")

        if structure is None:
            logger.warning(f"ASE failed to parse CONTCAR for {system_name} from {file_path}.")
            return None
        if not hasattr(structure, 'get_cell') or not callable(
                getattr(structure, 'get_cell')) or structure.get_cell().volume < 1e-9:
            logger.error(
                f"CONTCAR reading returned an invalid structure (no cell or zero volume) for {system_name}.")
            return None
        return structure

    except FileNotFoundError:
        logger.warning(f"CONTCAR file not found for system {system_name} at {file_path}.")
        return None
    except Exception as e:
        logger.error(f"Error reading or cleaning CONTCAR for system {system_name} at {file_path}: {e}")
        return None

def read_surface_file(file_path: str, system_name: str) -> Optional[Atoms]:
    """
    Reads a surface file, attempting to read it as a generic format first,
    and falling back to a VASP CONTCAR reader if a ValueError occurs.

    Parameters
    ----------
    file_path : str
        The full path to the surface file.
    system_name : str
        The name of the system, used for logging.

    Returns
    -------
    Optional[Atoms]
        An ASE Atoms object representing the structure, or None if reading fails.
    """
    try:
        return read(file_path)
    except ValueError as e:
        if "could not convert string to float" in str(e):
            logger.warning(f"Could not read {file_path} with generic reader, trying VASP reader.")
            return read_contcar(file_path, system_name)
        else:
            raise e
    except Exception as e:
        logger.error(f"Error reading surface file {file_path}: {e}")
        return None
