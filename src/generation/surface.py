# ml_sapie/src/generation/surface.py

import logging
from ase.build import surface
from ase.constraints import FixAtoms
from ase import Atom, Atoms  # Import Atom and Atoms
import numpy as np
from typing import List, Union # Add Union for return type hinting
from pymatgen.io.ase import AseAtomsAdaptor # To convert between ASE Atoms and pymatgen Structure
from pymatgen.core.structure import Structure # For pymatgen Structure object

from pymatgen.core.surface import SlabGenerator # The core class for generating slabs

from ..config import StructureConfig, PhysicsConfig # Changed MLConfig to StructureConfig

logger = logging.getLogger(__name__)

def create_surface(structure_config: StructureConfig, physics_config: PhysicsConfig, bulk_atoms: Atoms = None) -> Union[Atoms, List[Atoms]]:
    """
    Creates surface slab(s) using a unified and robust workflow.

    This professional-grade workflow follows these steps:
    1.  Determines the bulk structure (uses provided or builds a new one).
    2.  Always uses the Pymatgen SlabGenerator to create all possible, symmetrically
        distinct slabs for the given Miller indices. This is robust for all material
        types, including multi-element oxides.
    3.  For each generated slab, it performs a standard orientation to align the
        slab's lattice vectors with Cartesian axes for clarity and predictability.
    4.  Applies the supercell scaling (`surface_size`).
    5.  Standardizes the slab by adding vacuum and applying constraints.
    """
    from ase.build import bulk

    miller_indices = structure_config.surface_miller_index
    size = structure_config.surface_size

    # --- 1. Establish the Bulk Structure ---
    if bulk_atoms is None or structure_config.always_reconstruct_surface:
        logger.info("Building bulk structure from configuration.")
        element = physics_config.surface_atom_types[0]
        crystal_structure = structure_config.crystal_structure
        lattice_parameter = structure_config.lattice_parameter

        if lattice_parameter is None:
            from ase.data import covalent_radii, atomic_numbers
            lattice_parameter = 2 * covalent_radii[atomic_numbers[element]] * 1.5
            logger.info(f"Lattice parameter not provided, estimated to be {lattice_parameter:.2f} Å.")

        bulk_atoms = bulk(element, crystal_structure, a=lattice_parameter)
    else:
        logger.info("Using provided bulk structure.")

    # --- 2. Unified Slab Generation with Pymatgen ---
    logger.info(f"Generating slabs for Miller indices {miller_indices} using Pymatgen.")

    # Convert ASE Atoms to pymatgen Structure
    try:
        pmg_bulk = AseAtomsAdaptor.get_structure(bulk_atoms)
    except Exception as e:
        logger.error(f"Error converting ASE bulk to Pymatgen structure: {e}", exc_info=True)
        return []

    # Instantiate the SlabGenerator
    # Best practice: Start from a conventional cell for clarity. primitive_slab_cell

    try:
        # Calculate target thickness if specific number of layers is requested
        target_min_size = structure_config.min_slab_thickness
        if structure_config.surface_layers:
            # Calculate d_hkl (interplanar spacing)
            d_hkl = pmg_bulk.lattice.get_distance_and_image(miller_indices, (0,0,0))[0]
            # Note: pymatgen structure lattice logic might be different.
            # Let's use simpler logic:
            # d_hkl = a / sqrt(h^2 + k^2 + l^2) for cubic.
            # But simpler: pmg_bulk.lattice.d_hkl(miller_indices) if available.
            # Let's try to get it from the slab generator on a dummy run or calculate it.

            # Actually, standard SlabGenerator behavior is: min_slab_size is in Angstroms.
            # We can calculate the spacing d_hkl using the lattice.
            # For a general lattice, d_hkl is 1 / |g_hkl| where g_hkl is the reciprocal lattice vector.
            # In pymatgen:
            recip_lattice = pmg_bulk.lattice.reciprocal_lattice
            # vector g = h*b1 + k*b2 + l*b3
            g_vec = recip_lattice.get_cartesian_coords(miller_indices)
            g_len = np.linalg.norm(g_vec)
            # Pymatgen's reciprocal_lattice includes the 2*pi factor.
            # d_hkl = 2*pi / |g|
            d_hkl = 2 * np.pi / g_len

            # Target thickness = (N_layers - 1) * spacing + atomic_diameter?
            # Usually min_slab_size corresponds to the distance between top and bottom planes.
            # So (N-1) * d_hkl is the distance center-to-center of top/bottom layers.
            # To be safe, let's ask for (N - 0.5) * d_hkl.
            target_min_size = (structure_config.surface_layers - 0.5) * d_hkl
            logger.info(f"Calculated target slab thickness for {structure_config.surface_layers} layers: {target_min_size:.2f} Å (d_hkl={d_hkl:.2f} Å)")

        sg = SlabGenerator(
            pmg_bulk,
            miller_indices,
            min_slab_size=target_min_size,
            min_vacuum_size=structure_config.min_vacuum_thickness_for_slab_gen,
            primitive=structure_config.primitive_slab_cell,
            center_slab=True # Ensures slab is centered in the c-direction
        )
    except Exception as e:
        logger.error(f"Error initializing SlabGenerator: {e}", exc_info=True)
        return []

    # Generate all symmetrically distinct slabs
    unique_slabs_pmg = sg.get_slabs(symmetrize=structure_config.symmetrize_slabs_in_gen)

    if not unique_slabs_pmg:
        logger.error("Pymatgen's SlabGenerator did not generate any slabs. Please check your bulk structure and Miller indices.")
        return []

    if structure_config.max_slabs_to_generate is not None and len(unique_slabs_pmg) > structure_config.max_slabs_to_generate:
        logger.warning(f"Generated {len(unique_slabs_pmg)} slabs, but max_slabs_to_generate is set to {structure_config.max_slabs_to_generate}. Truncating list.")
        unique_slabs_pmg = unique_slabs_pmg[:structure_config.max_slabs_to_generate]

    logger.info(f"Identified {len(unique_slabs_pmg)} distinct termination(s).")

    final_ase_slabs = []
    for i, pmg_slab in enumerate(unique_slabs_pmg):
        # --- 3. Standardize Orientation using the superior method from the reference code ---
        # This creates a slab with a c-lattice vector orthogonal to a and b.
        orthogonal_slab = pmg_slab.get_orthogonal_c_slab()

        # Convert the standardized pymatgen Slab back to an ASE Atoms object
        ase_slab = AseAtomsAdaptor.get_atoms(orthogonal_slab)

        # --- 4. Apply Supercell Scaling ---
        if size and (size[0] > 1 or size[1] > 1):
            logger.info(f"Repeating slab of termination {i+1} to size {size}.")
            ase_slab = ase_slab.repeat((size[0], size[1], 1))

        # --- 5. Standardize Vacuum and Constraints ---
        standardized_slab = standardize_surface(ase_slab, structure_config)

        # Add a unique identifier for output folder names
        if not hasattr(standardized_slab, 'info'):
            standardized_slab.info = {}
        termination_id = f"{miller_indices[0]}{miller_indices[1]}{miller_indices[2]}_Term{i+1}"
        standardized_slab.info['termination_id'] = termination_id
        logger.info(f"Processed and standardized slab: {termination_id}")

        final_ase_slabs.append(standardized_slab)

    # If only one slab was generated, return it directly as per original behavior
    if len(final_ase_slabs) == 1:
        return final_ase_slabs[0]

    return final_ase_slabs


def _apply_constraints(structure: Atoms, structure_config: StructureConfig):
    """Applies constraints to the bottom layers of a slab."""
    if not structure_config.surface_layers_fixed or structure_config.surface_layers_fixed <= 0:
        return

    z_coords = structure.positions[:, 2]
    # Identify unique z-coordinates (layers) with tolerance
    # Use 1 decimal place (0.1 A) to handle relaxed/buckled slabs where atoms in the same layer
    # might differ slightly in Z. 3 decimal places is too strict for relaxed structures.
    unique_z_coords = sorted(np.unique(np.round(z_coords, 1)))
    total_layers = len(unique_z_coords)

    requested_fixed = structure_config.surface_layers_fixed

    # Robustness check: Ensure we don't fix the entire slab
    if requested_fixed >= total_layers:
        # Clamp to total - 1 to keep at least the top surface layer free
        actual_fixed = max(0, total_layers - 1)
        logger.warning(
            f"Requested {requested_fixed} fixed layers, but slab only has {total_layers} layers. "
            f"Adjusting to fix bottom {actual_fixed} layers to ensure surface relaxation."
        )
    else:
        actual_fixed = requested_fixed

    if actual_fixed > 0:
        cutoff_z = unique_z_coords[actual_fixed - 1]
        # Fix atoms at or below the cutoff height
        mask = z_coords <= cutoff_z + 1e-3
        constraint = FixAtoms(mask=mask)
        structure.set_constraint(constraint)
        logger.debug(f"Fixed bottom {actual_fixed} layers (z <= {cutoff_z:.2f}).")
    else:
        logger.warning("No layers were fixed (slab too thin or adjustment resulted in 0 fixed layers).")


from typing import List, Union, Optional # Add Optional

# ... (imports)

def standardize_surface(surface: Atoms, structure_config: StructureConfig) -> Optional[Atoms]: # Updated return type
    """
    Standardizes a surface by placing it at the bottom of the cell,
    adding vacuum, and applying constraints.
    """
    if not surface or len(surface) == 0:
        return None

    cell_z = surface.get_cell()[2, 2]

    # Wrap all atoms into [0, cell_z) to neutralise any out-of-cell positions
    # that may arise after pymatgen's get_orthogonal_c_slab() / center_slab=True.
    positions = surface.get_positions().copy()
    positions[:, 2] = positions[:, 2] % cell_z
    surface.set_positions(positions)

    # Find the largest z-gap: that gap is the vacuum layer.
    # When center_slab=True a layer may wrap to z≈0 while the rest sit near
    # the top of the cell, making the vacuum appear *inside* the slab if we
    # naively translate by -min_z.
    z_unique = np.sort(np.unique(np.round(surface.get_positions()[:, 2], 1)))
    gaps = np.diff(z_unique)
    wrap_gap = float(z_unique[0] + cell_z - z_unique[-1])
    all_gaps = np.append(gaps, wrap_gap)
    largest_gap_idx = int(np.argmax(all_gaps))

    if largest_gap_idx < len(z_unique) - 1:
        # Vacuum is somewhere in the middle/lower cell: shift so the true slab
        # bottom (layer just after the gap) lands at z=0.
        true_bottom_z = float(z_unique[largest_gap_idx + 1])
        positions = surface.get_positions().copy()
        positions[:, 2] = (positions[:, 2] - true_bottom_z) % cell_z
        surface.set_positions(positions)

    # Align the bottom of the slab to exactly z=0
    min_z = np.min(surface.get_positions()[:, 2])
    surface.translate([0, 0, -min_z])

    # Add vacuum
    slab_height = np.max(surface.get_positions()[:, 2])
    new_cell = surface.get_cell().copy()
    new_cell[2, 2] = slab_height + structure_config.vacuum
    surface.set_cell(new_cell, scale_atoms=False)

    surface.pbc = (True, True, True) # Ensure PBC for the simulation cell

    _apply_constraints(surface, structure_config)

    return surface

def extract_clean_surface(structure: Atoms, structure_config: StructureConfig, physics_config: PhysicsConfig) -> Optional[Atoms]:  # Updated return type
    """
    Extracts the 'Clean Surface' (Bulk + Valid Ad-atoms) from a loaded system.
    Also aligns it to (0,0,0) to ensure consistent generation.
    """
    surface_types = physics_config.surface_atom_types
    indices_to_keep = [atom.index for atom in structure if atom.symbol in surface_types]

    if not indices_to_keep:
        return None

    clean_surface = structure[indices_to_keep]
    return standardize_surface(clean_surface, structure_config)

def _get_surface_top_layer_atoms(surface: Atoms, structure_config: StructureConfig) -> Atoms:
    """
    Returns the top layer of a surface as an Atoms object.
    """
    if not surface:
        return Atoms()
    z_positions = surface.get_positions()[:, 2]
    if not len(z_positions):
        return Atoms()
    max_z = np.max(z_positions)
    threshold = structure_config.surface_top_layer_threshold # Use configurable threshold
    top_layer_indices = [i for i, z in enumerate(z_positions) if (max_z - z) < threshold]
    return surface[top_layer_indices]

def get_surface_top_z_coordinate(surface: Atoms) -> float:
    """
    Returns the z-coordinate of the top layer of a surface.
    """
    if not surface:
        return 0.0
    z_positions = surface.get_positions()[:, 2]
    return np.max(z_positions) if len(z_positions) > 0 else 0.0
