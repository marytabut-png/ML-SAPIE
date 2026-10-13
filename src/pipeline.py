import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional # Added for type hinting
from ase import Atoms # Added for type hinting

from .config import Config # Corrected Config import

from .io.vasp import read_outcar, read_contcar, read_outcar_dipole, compute_dipole_from_structure
from .analysis.chemistry import (
    fragment_molecules,
    calculate_adsorption_energy,
    calculate_center_of_mass,
    calculate_inter_fragment_distances,
    adjust_fragment_coordinates,
    get_covalent_bond_cutoff,
    elements_to_formula # Added import
)
from .analysis.descriptors import (
    classify_adsorption_sites,
    calculate_pair_distribution,
    calculate_packing_density,
    calculate_tilt_angles,
)
from .plotting.plots import plot_fragments_with_com_and_dipoles
from .analysis.constants import ATOMIC_COVALENT_RADIUS

logger = logging.getLogger(__name__)

def process_system_for_features(system_config: Dict[str, Any], covalent_radius_dict: Dict[str, float], replication: int, output_dir: Path, full_config: Config) -> Optional[Dict[str, Any]]:
    """
    Processes a single VASP system to extract a comprehensive set of chemical
    and physical features, performing energy validation along the way.
    """
    # Ensure logging is set up in worker process (for multiprocessing)
    log_file = output_dir / "ml-sapie-output.log"
    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, mode='a')
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)

    try:
        path = system_config["directory"]
        system_name = system_config["name"]
        
        # Read files
        total_energies = read_outcar(path / "OUTCAR", system_name, system_config["energy_validation"])
        structure = read_contcar(path / "CONTCAR", system_name)

        if structure is None:
            logger.warning(f"[{system_name}] Failed to read structure, skipping.")
            return None

        if not total_energies:
            logger.warning(f"[{system_name}] No valid total energies, skipping.")
            return None

        formula = structure.get_chemical_formula()
        volume = structure.get_volume()

        structure_info = {
            'n_atoms': len(structure),
            'volume': volume,
            'cell': structure.get_cell().tolist(),
        }

        # Detect ad-atom feature
        has_ad_atom = 0
        ad_atom_element = system_config["ad_atom_element"]
        surface_atom_types = system_config["surface_atom_types"]
        tolerance_bond_cutoff = system_config["tolerance_bond_cutoff"]

        ads_site = {}
        pair_dist_function = {}

        if ad_atom_element and surface_atom_types and ad_atom_element not in surface_atom_types:
            ad_indices = [a.index for a in structure if a.symbol == ad_atom_element]
            if ad_indices:
                for surf_type in surface_atom_types:
                    surf_indices = [a.index for a in structure if a.symbol == surf_type]
                    if not surf_indices:
                        continue
                    
                    cutoff = get_covalent_bond_cutoff(ad_atom_element, surf_type, tolerance_bond_cutoff)
                    if cutoff is not None:
                        dists = structure.get_distances(ad_indices, surf_indices, mic=True)
                        if np.min(dists) <= cutoff:
                            has_ad_atom = 1
                            break
        
        # Fragment molecules
        fragments = fragment_molecules(structure, tolerance_bond_cutoff, surface_atom_types, ad_atom_element)
        
        adjusted_positions_per_fragment = []
        dipole_moments_vec = []
        dipole_magnitudes = []
        centers_of_mass = []
        distance_centers_of_mass = {"n_fragments": 0, "centers_of_mass": [], "distance_matrix": []}
        packing_density = 0.0
        tilt_angles = []
        adsorption_energies = None
        
        if fragments:
            adjusted_positions_per_fragment = adjust_fragment_coordinates(structure, fragments)
            
            # Log fragment information
            frag_formulas = [elements_to_formula([atom[0] for atom in frag]) for frag in adjusted_positions_per_fragment]
            logger.info(f"[{system_name}] Fragments detected ({len(fragments)}): {', '.join(frag_formulas)}")

            # Strict mode: dipole moment must come from VASP OUTCAR.
            # If missing, try computing from structure as fallback.
            outcar_dipole = read_outcar_dipole(path / "OUTCAR", system_name)
            if outcar_dipole is not None:
                dipole_moments_vec = [outcar_dipole.tolist()]
                dipole_magnitudes = [float(np.linalg.norm(outcar_dipole))]
                logger.info(f"[{system_name}] Dipole from VASP OUTCAR: {dipole_magnitudes[0]:.4f} e*Ang")
            else:
                # Fallback: compute from structure
                computed_dipole = compute_dipole_from_structure(structure, system_name)
                if computed_dipole is not None:
                    dipole_moments_vec = [computed_dipole.tolist()]
                    dipole_magnitudes = [float(np.linalg.norm(computed_dipole))]
                    logger.warning(
                        f"[{system_name}] OUTCAR dipole missing (LDIPOL/IDIPOL/DIPOL likely absent). "
                        f"Using computed dipole from structure: {dipole_magnitudes[0]:.4f} e*Ang (fallback mode)"
                    )
                else:
                    logger.warning(
                        f"[{system_name}] Missing dipole moment in OUTCAR and failed to compute from structure. "
                        "Skipping system."
                    )
                    return None
            centers_of_mass = calculate_center_of_mass(adjusted_positions_per_fragment, system_name)
            distance_centers_of_mass = calculate_inter_fragment_distances(centers_of_mass, structure.get_cell(), replication)
            packing_density = calculate_packing_density(structure, adjusted_positions_per_fragment)
            tilt_angles = calculate_tilt_angles(adjusted_fragments=adjusted_positions_per_fragment)
            
            # Adsorption energy
            adsorption_energies = calculate_adsorption_energy(
                system_name,
                total_energies,
                adjusted_positions_per_fragment,
                system_config["surface_gas_phase_energy"],
                system_config["reference_gas_phase_energies"],
                system_config.get("reactive_states"),
            )

            if adsorption_energies is not None and adsorption_energies > system_config["energy_validation"]["max_adsorption_energy"]:
                logger.warning(f"[{system_name}] Skipped: Adsorption energy ({adsorption_energies:.3f} eV) exceeds upper limit ({system_config['energy_validation']['max_adsorption_energy']} eV).")
                return None

            if adsorption_energies is not None and adsorption_energies < system_config["energy_validation"]["min_adsorption_energy"]:
                logger.warning(f"[{system_name}] Skipped: Adsorption energy ({adsorption_energies:.3f} eV) below lower limit ({system_config['energy_validation']['min_adsorption_energy']} eV).")
                return None
            
            if adsorption_energies is None:
                logger.warning(f"[{system_name}] Skipped: Adsorption energy could not be calculated.")
                return None
        else:
            logger.warning(f"[{system_name}] No fragments found, skipping system.")
            return None

        # Descriptors
        # Pass adsorbate_atom_type=None so it classifies ALL non-surface atoms (e.g. S, O, N, C)
        # that are within cutoff distance of the surface.
        ads_site = classify_adsorption_sites(structure, surface_atom_types=surface_atom_types, 
                                             adsorbate_atom_type=None, tolerance=tolerance_bond_cutoff)
        logger.info(f"[{system_name}] Adsorption sites: Atop={ads_site['n_atop']}, Bridge={ads_site['n_bridge']}, Hollow={ads_site['n_hollow']}, Other={ads_site['n_other']}")

        r_max = full_config.analysis.pair_distribution_function.r_max
        bin_size = full_config.analysis.pair_distribution_function.bin_size
        pair_dist_function = calculate_pair_distribution(structure, r_max=r_max, bin_size=bin_size)

        avg_tilt = np.mean(tilt_angles) if tilt_angles else 0.0
        logger.info(f"[{system_name}] Results: Total Energy={total_energies[0][0]:.3f} eV, Ads Energy={adsorption_energies:.3f} eV, Avg Tilt={avg_tilt:.1f}°, Packing={packing_density:.4f} mol/Å²")

        features = {
            'name': system_name,
            'structure_atoms': structure,
            'structure_info': structure_info,
            'total_energies': total_energies,
            'adsorption_energies': [(adsorption_energies, system_name)] if adsorption_energies is not None else [],
            'contcar_path': path / "CONTCAR",
            'has_ad_atom': has_ad_atom,
            'mol_fragments': adjusted_positions_per_fragment,
            'adsorption_site': ads_site,
            'pair_dist_function': pair_dist_function,
            'packing_density': packing_density,
            'tilt_angle': tilt_angles,
            'dipole_moment_vector': dipole_moments_vec,
            'dipole_magnitudes': dipole_magnitudes,
            'n_fragments': distance_centers_of_mass["n_fragments"],
            'centers_of_mass': distance_centers_of_mass["centers_of_mass"],
            'distance_centers_of_mass': distance_centers_of_mass["distance_matrix"]
        }
        
        return features

    except Exception as e:
        logger.error(f"Error processing system {system_config['name']}: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None
