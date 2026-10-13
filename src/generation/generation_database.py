import logging
import random
import numpy as np
from pathlib import Path
from itertools import combinations
from ase.io import read
from ..io.vasp import read_surface_file
from ase import Atoms, Atom
from tqdm import tqdm

from ..config import Config, StructureConfig, DatabaseGeneratorConfig, PhysicsConfig
from ..io.writers import write_poscar
from ..analysis.chemistry import get_covalent_bond_cutoff
from .surface import create_surface, standardize_surface, _get_surface_top_layer_atoms, get_surface_top_z_coordinate

logger = logging.getLogger(__name__)

# --- Helper functions (copied from structure.py for now, consider a common utils) ---
def _get_vdw_radius(element: str) -> float:
    """Returns van der Waals radius in angstroms for a given element symbol."""
    from ase.data import vdw_radii, atomic_numbers
    return vdw_radii[atomic_numbers[element]]

def is_collision(current_structure: Atoms, mol_atoms: Atoms, overlap_threshold: float) -> bool:
    """
    Checks for atomic collisions between a newly placed molecule and an
    existing structure, considering periodic boundary conditions.
    """
    if not current_structure or len(current_structure) == 0: # No existing atoms to collide with
        return False

    cell = current_structure.get_cell()
    
    mol_pos = mol_atoms.get_positions()
    mol_syms = mol_atoms.get_chemical_symbols()
    other_pos = current_structure.get_positions()
    other_syms = current_structure.get_chemical_symbols()

    for i, sym1 in enumerate(mol_syms):
        r1 = _get_vdw_radius(sym1)
        for j, sym2 in enumerate(other_syms):
            r2 = _get_vdw_radius(sym2)
            
            min_allowed_dist = (r1 + r2) * overlap_threshold
            
            diff_vector = mol_pos[i] - other_pos[j]
            # find_mic is not directly imported, need to check if it's used with ASE
            # Assuming find_mic is a method of Atom or part of ase.geometry, need to re-import if necessary.
            # From original structure.py, it was: from ase.geometry import find_mic
            from ase.geometry import find_mic
            mic_vector, _ = find_mic(diff_vector, cell)

            if np.linalg.norm(mic_vector) < min_allowed_dist:
                return True
    return False
# --- End of Helper functions ---


def is_slab_auto(atoms: Atoms, tolerance: float = 5.0) -> bool:
    """
    Detects if a structure is a slab by checking for a vacuum gap.
    """
    if not any(atoms.pbc):
        return True
    if not atoms.pbc[2]:
        return True
        
    cell_height = atoms.get_cell()[2, 2]
    if cell_height == 0:
        return False
        
    z_coords = atoms.get_positions()[:, 2]
    if len(z_coords) < 2:
        return True
        
    atomic_thickness = np.max(z_coords) - np.min(z_coords)
    
    return cell_height > atomic_thickness + tolerance

class DatabaseGenerator:
    def __init__(self, structure_config: StructureConfig, database_config: DatabaseGeneratorConfig, physics_config: PhysicsConfig, full_config: Config):
        self.structure_config = structure_config
        self.database_config = database_config
        self.physics_config = physics_config
        self.full_config = full_config
        self._anchor_map = self._build_anchor_map()

    def _build_anchor_map(self) -> dict[str, list[str]]:
        """Build formula -> allowed anchor elements map from config."""
        anchor_map: dict[str, list[str]] = {}
        rules = self.database_config.anchor_rules or []
        for rule in rules:
            for formula in rule.anchor_molecule:
                if rule.anchor_element:
                    anchor_map[formula] = list(rule.anchor_element)
        return anchor_map

    def _sort_sites_by_priority(self, mol: Atoms, site_indices: list[int], mode: str) -> list[int]:
        """Sort reactive sites by mode-specific priority (lower = higher) then by atom index."""
        cfg = self.physics_config.reactive_states
        priority_map = cfg.protonation_site_priority if mode == 'protonation' else cfg.deprotonation_site_priority
        priority_map = priority_map or {}
        default_priority = 999
        return sorted(site_indices, key=lambda idx: (priority_map.get(mol[idx].symbol, default_priority), idx))

    def _find_bound_hydrogens(self, mol: Atoms, site_idx: int) -> list[int]:
        """Find hydrogens bound to a candidate reactive site using a covalent cutoff."""
        site_symbol = mol[site_idx].symbol
        site_pos = mol.positions[site_idx]
        h_cutoff = get_covalent_bond_cutoff(site_symbol, "H", self.full_config.analysis.fragmentation.tolerance_bond_cutoff)
        if h_cutoff is None:
            h_cutoff = 1.3
        bound = []
        for i, atom in enumerate(mol):
            if atom.symbol != "H" or i == site_idx:
                continue
            if np.linalg.norm(mol.positions[i] - site_pos) <= h_cutoff:
                bound.append(i)
        return bound

    def _add_proton_to_site(self, mol: Atoms, site_idx: int) -> Atoms:
        cfg = self.physics_config.reactive_states
        bond_len = cfg.proton_bond_length
        site_pos = mol.positions[site_idx]
        com = mol.get_center_of_mass()
        direction = site_pos - com
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            direction = np.array([0.0, 0.0, 1.0])
        else:
            direction = direction / norm
        proton_pos = site_pos + direction * bond_len
        out = mol.copy()
        out.append(Atom("H", proton_pos))
        return out

    def _choose_anchor_indices(self, mol: Atoms, formula: str) -> list[int]:
        """Pick the atom indices that should face the surface, honoring anchor rules.

        When a rule applies, a non-empty subset of the allowed anchor *elements*
        present in the molecule is sampled at random for this placement. This lets
        a rule like ``anchor_element: [S, O]`` produce a diverse mix of binding
        modes across the database: monodentate through S, monodentate through O,
        and bidentate through both. All atoms of each chosen element are returned
        so multi-atom groups (e.g. a carboxylate's two O) are oriented together.

        Falls back to the single lowest-z atom when no rule applies.
        """
        z = mol.positions[:, 2]
        allowed = self._anchor_map.get(formula, [])
        if not allowed:
            return [int(np.argmin(z))]

        by_element: dict[str, list[int]] = {}
        for i, atom in enumerate(mol):
            if atom.symbol in allowed:
                by_element.setdefault(atom.symbol, []).append(i)
        if not by_element:
            return [int(np.argmin(z))]

        present_elements = list(by_element.keys())
        n_chosen = random.randint(1, len(present_elements))
        chosen_elements = random.sample(present_elements, n_chosen)
        chosen_indices: list[int] = []
        for element in chosen_elements:
            chosen_indices.extend(by_element[element])
        return chosen_indices

    def _orient_anchor_to_surface(self, mol: Atoms, anchor_indices: list[int]) -> None:
        """Rotate ``mol`` in place so the anchor group faces the surface.

        The molecule is rotated so the vector from its centre of mass to the
        centroid of the anchor atoms points along -z (toward the surface), then a
        random spin about z is applied for orientational diversity. This makes the
        anchor atom(s) the surface-facing atoms instead of leaving orientation to
        chance (which previously let H/O dangle below the intended anchor).
        """
        com = mol.get_center_of_mass()
        anchor_centroid = mol.positions[anchor_indices].mean(axis=0)
        direction = anchor_centroid - com
        norm = np.linalg.norm(direction)
        if norm > 1e-6:
            mol.rotate(direction / norm, (0, 0, -1), center='COM')
        # Azimuthal randomization keeps the anchor pointing down while varying
        # the in-plane orientation of the rest of the molecule.
        mol.rotate(
            random.uniform(self.database_config.dimensions.angle_min,
                           self.database_config.dimensions.angle_max),
            'z', center='COM',
        )

    def _sites_of_elements(self, mol: Atoms, elements) -> list[int]:
        """Return indices of atoms whose symbol is in the given element list."""
        allowed = set(elements or [])
        return [i for i, atom in enumerate(mol) if atom.symbol in allowed]

    def _build_forced_base(self, mol: Atoms) -> Atoms:
        """Apply the forced protonation/deprotonation operations to obtain the
        mandatory base state that every generated variant must share.

        Forced protons are appended first (this does not shift existing indices),
        then hydrogens bound to forced-deprotonation elements are removed. The
        result is the structural starting point for optional enumeration.
        """
        cfg = self.physics_config.reactive_states
        base = mol.copy()

        # Forced protonation: add a proton to each site of the forced elements.
        for site_idx in sorted(self._sites_of_elements(base, cfg.force_protonation_elements)):
            base = self._add_proton_to_site(base, site_idx)

        # Forced deprotonation: remove every H bound to a forced-deprotonation site.
        deprot_sites = self._sites_of_elements(base, cfg.force_deprotonation_elements)
        h_to_remove = sorted(
            {h for s in deprot_sites for h in self._find_bound_hydrogens(base, s)},
            reverse=True,
        )
        if h_to_remove:
            del base[h_to_remove]
        return base

    def _enumerate_reactive_variants(self, mol: Atoms, base_name: str) -> list[Atoms]:
        """
        Generate protonation-state variants from a template molecule.

        Forced operations (``force_deprotonation_elements`` / ``force_protonation_elements``)
        are applied first to build a mandatory base state — e.g. a thiolate whose S is always
        deprotonated so it can anchor to the metal. Optional protonation and deprotonation are
        then enumerated *on top of* that base, and combined (mixed) states are produced so
        zwitterions (simultaneously protonated and deprotonated) are included.
        """
        cfg = self.physics_config.reactive_states

        if not cfg.enabled:
            neutral = mol.copy()
            neutral.info["adsorbate_name"] = base_name
            return [neutral]

        # Mandatory base state shared by every variant.
        base = self._build_forced_base(mol)
        forced_suffix = ""
        if cfg.force_deprotonation_elements:
            forced_suffix += "_fdeprot" + "".join(cfg.force_deprotonation_elements)
        if cfg.force_protonation_elements:
            forced_suffix += "_fprot" + "".join(cfg.force_protonation_elements)
        base_name_full = base_name + forced_suffix
        base.info["adsorbate_name"] = base_name_full
        variants: list[Atoms] = [base]

        if not cfg.enumerate_protonation_states:
            return variants

        # Optional sites are computed on the forced base, excluding forced elements
        # (those are already handled and must not be toggled again).
        deprot_elems = set(cfg.deprotonation_site_elements) - set(cfg.force_deprotonation_elements)
        prot_elems = set(cfg.protonation_site_elements) - set(cfg.force_protonation_elements)
        deprot_sites = self._sort_sites_by_priority(base, self._sites_of_elements(base, deprot_elems), 'deprotonation')
        prot_sites = self._sort_sites_by_priority(base, self._sites_of_elements(base, prot_elems), 'protonation')

        removable_h: list[int] = []
        seen_h: set[int] = set()
        for site_idx in deprot_sites:
            for h_idx in self._find_bound_hydrogens(base, site_idx):
                if h_idx not in seen_h:
                    seen_h.add(h_idx)
                    removable_h.append(h_idx)

        # Build optional combos (including the empty selection) for each operation.
        deprot_combos: list[tuple] = [()]
        for k in range(1, min(cfg.max_deprotonations, len(removable_h)) + 1):
            deprot_combos.extend(combinations(removable_h, k))
        prot_combos: list[tuple] = [()]
        for k in range(1, min(cfg.max_protonations, len(prot_sites)) + 1):
            prot_combos.extend(combinations(prot_sites, k))

        # Cartesian product => pure deprotonated, pure protonated, AND mixed (zwitterion) states.
        for dcombo in deprot_combos:
            for pcombo in prot_combos:
                if not dcombo and not pcombo:
                    continue  # this is the forced base, already added
                new_mol = base.copy()
                # Protonate first (appends atoms; keeps base H indices valid), then deprotonate.
                for site_idx in pcombo:
                    new_mol = self._add_proton_to_site(new_mol, site_idx)
                if dcombo:
                    del new_mol[sorted(dcombo, reverse=True)]
                tag = base_name_full
                if dcombo:
                    tag += f"__deprot{len(dcombo)}_{'_'.join(map(str, dcombo))}"
                if pcombo:
                    tag += f"__prot{len(pcombo)}_{'_'.join(map(str, pcombo))}"
                new_mol.info["adsorbate_name"] = tag
                variants.append(new_mol)

        # Avoid combinatorial blow-up in large runs (forced base + single-site states come first).
        if len(variants) > 32:
            logger.warning(
                f"Reactive state enumeration produced {len(variants)} variants for {base_name}; "
                "truncating to first 32 variants."
            )
            variants = variants[:32]

        return variants

    def generate_database(self):
        """
        Generates a database of adsorbate-surface structures,
        handling multiple distinct surface terminations if configured.
        """
        logger.info("Starting database generation from files...")
        
        db_config = self.database_config
        physics_config = self.physics_config

        # Use the structure_config directly, as it holds the correct parameters from the YAML.
        # The previous override logic was faulty and has been removed.
        structure_config = self.structure_config

        # 1. Prepare Surface(s) - This can now return a list of surfaces
        all_prepared_surfaces = []
        try:
            initial_system = read_surface_file(db_config.surface_file, "surface")
            
            use_as_slab = False
            if db_config.surface_type == 'auto':
                use_as_slab = is_slab_auto(initial_system)
            elif db_config.surface_type == 'slab':
                use_as_slab = True
            elif db_config.surface_type == 'bulk':
                use_as_slab = False
            else:
                raise ValueError(f"Invalid surface_type '{db_config.surface_type}'. Must be 'auto', 'slab', or 'bulk'.")

            if use_as_slab:
                # If it's already a slab, or detected as one, we use it directly
                # And apply standardization as create_surface now does this internally
                prepared_surface = standardize_surface(initial_system, structure_config)
                if not hasattr(prepared_surface, 'info'):
                    prepared_surface.info = {}
                prepared_surface.info['termination_id'] = f"Slab_Input_{structure_config.surface_miller_index[0]}{structure_config.surface_miller_index[1]}{structure_config.surface_miller_index[2]}"
                prepared_surface_or_list = [prepared_surface]
                logger.info(f"Loaded pre-made slab from: {db_config.surface_file}")
                logger.info("Ignoring surface_miller_index, surface_size, and surface_layers from config.")
            else:
                # This calls the create_surface which might return a list
                prepared_surface_or_list = create_surface(structure_config, physics_config, bulk_atoms=initial_system)
                if isinstance(prepared_surface_or_list, Atoms):
                    # Ensure it's always a list for consistent processing later
                    prepared_surface_or_list = [prepared_surface_or_list]
                    if not hasattr(prepared_surface_or_list[0], 'info') or 'termination_id' not in prepared_surface_or_list[0].info:
                        # Fallback for when single surface is returned but no ID was set
                        prepared_surface_or_list[0].info['termination_id'] = f"Single_Bulk_Term_{structure_config.surface_miller_index[0]}{structure_config.surface_miller_index[1]}{structure_config.surface_miller_index[2]}"

                logger.info(f"Generated surface(s) from bulk in {db_config.surface_file}")
                
            all_prepared_surfaces.extend(prepared_surface_or_list)

        except Exception as e:
            logger.error(f"Failed to prepare surface: {e}", exc_info=True)
            return

        if not all_prepared_surfaces:
            logger.error("No surfaces were prepared successfully. Aborting.")
            return

        logger.info(f"Prepared {len(all_prepared_surfaces)} unique surface termination(s).")

        # 2. Prepare Adsorbates
        adsorbate_pools = {}
        all_adsorbate_options = [] # Flat list for fair sampling

        for ads_config in db_config.adsorbates:
            try:
                mol = read(ads_config.file)
                base_name = Path(ads_config.file).stem
                variants = self._enumerate_reactive_variants(mol, base_name)
                if ads_config.placement_policy not in adsorbate_pools:
                    adsorbate_pools[ads_config.placement_policy] = []
                for variant in variants:
                    adsorbate_pools[ads_config.placement_policy].append(variant)
                    all_adsorbate_options.append((ads_config.placement_policy, variant))
                
            except Exception as e:
                logger.error(f"Failed to process adsorbate file: {ads_config.file}. Error: {e}", exc_info=True)
        
        if not adsorbate_pools:
            logger.error("No valid adsorbate molecules were loaded. Aborting.")
            return
            
        logger.info(f"Adsorbate pools prepared. Found {len(all_adsorbate_options)} unique adsorbate templates.")

        # 3. Generate Structures for each unique surface
        base_output_dir = Path(db_config.output_database_directory)
        base_output_dir.mkdir(exist_ok=True, parents=True)

        for surface_idx, current_base_surface in enumerate(all_prepared_surfaces):
            termination_id = current_base_surface.info.get('termination_id', f"Unknown_Term_{surface_idx+1}")
            surface_output_dir = base_output_dir / termination_id
            surface_output_dir.mkdir(exist_ok=True, parents=True)
            
            logger.info(f"Generating systems for termination: {termination_id} in {surface_output_dir}")

            # Recalculate top atoms/z-coordinate for the current surface
            # Note: _get_surface_top_layer_atoms and get_surface_top_z_coordinate need the correct surface
            surface_top_atoms = _get_surface_top_layer_atoms(current_base_surface, self.structure_config)
            adsorption_sites = [atom.position for atom in surface_top_atoms]
            surface_top_z = get_surface_top_z_coordinate(current_base_surface)

            consecutive_failures = 0
            MAX_CONSECUTIVE_FAILURES = 20
            MAX_PLACEMENT_ATTEMPTS = 50
            
            molecule_counts = {}
            detailed_stats = {}

            with tqdm(total=db_config.n_systems_to_generate, desc=f"Generating {termination_id} Systems") as pbar:
                current_system_count = 0
                while current_system_count < db_config.n_systems_to_generate:
                    final_structure = current_base_surface.copy() # Start with the current base surface
                    
                    # Target number of molecules for this specific system
                    num_to_place = random.randint(self.structure_config.n_molecules_min, self.structure_config.n_molecules_max)
                    
                    placements = 0
                    current_system_composition = {}
                    
                    # Try to place molecules one by one up to the target number
                    if num_to_place == 0:
                        # Special case: Clean slab requested
                        pass
                    else:
                        for mol_idx in range(num_to_place):
                            molecule_placed = False
                            
                            # Strategy: "Fair Start"
                            # To ensure all input adsorbates are represented, we force the FIRST molecule 
                            # of each system to cycle through the list of available inputs (Round-Robin).
                            # Subsequent molecules in the same system are chosen randomly.
                            forced_adsorbate_template = None
                            if mol_idx == 0 and all_adsorbate_options:
                                 forced_idx = current_system_count % len(all_adsorbate_options)
                                 forced_adsorbate_template = all_adsorbate_options[forced_idx]

                            # Retry loop for a single molecule placement
                            for _ in range(MAX_PLACEMENT_ATTEMPTS):
                                if forced_adsorbate_template:
                                    policy, mol_template = forced_adsorbate_template
                                    mol = mol_template.copy()
                                else:
                                    policy = 'any' if 'any' in adsorbate_pools else random.choice(list(adsorbate_pools.keys()))
                                    if not adsorbate_pools.get(policy):
                                        continue
                                    mol = random.choice(adsorbate_pools[policy]).copy()

                                is_gas = (policy == 'gas_phase') or (policy == 'any' and random.random() < 0.5)

                                if is_gas:
                                    # Gas-phase molecules float freely: full random orientation.
                                    mol.rotate(random.uniform(db_config.dimensions.angle_min, db_config.dimensions.angle_max), 'x', center='COM')
                                    mol.rotate(random.uniform(db_config.dimensions.angle_min, db_config.dimensions.angle_max), 'y', center='COM')
                                    mol.rotate(random.uniform(db_config.dimensions.angle_min, db_config.dimensions.angle_max), 'z', center='COM')

                                    x_frac, y_frac = random.random(), random.random()
                                    z_abs = random.uniform(db_config.dimensions.z_min_gas, db_config.dimensions.z_max_gas)
                                    # Use current_base_surface's cell to determine target_pos for gas phase
                                    target_pos = np.dot([x_frac, y_frac, 0], current_base_surface.get_cell())
                                    target_pos[2] = surface_top_z + z_abs
                                    anchor_atom_idx = np.argmin(mol.get_positions()[:, 2])
                                else:
                                    # --- Robust XY Placement Strategy ---
                                    site_pos = np.dot([random.random(), random.random(), 0], current_base_surface.get_cell())[:2]
                                    # Choose the anchor atom(s) (formula-specific rules when provided)
                                    # and orient them toward the surface, then spin about z.
                                    formula = mol.get_chemical_formula()
                                    anchor_indices = self._choose_anchor_indices(mol, formula)
                                    self._orient_anchor_to_surface(mol, anchor_indices)
                                    # Height reference: the lowest atom of the chosen anchor group.
                                    z_coords = mol.get_positions()[:, 2]
                                    anchor_atom_idx = int(min(anchor_indices, key=lambda i: z_coords[i]))
                                    anchor_symbol = mol[anchor_atom_idx].symbol

                                    surface_atoms_for_bonding = _get_surface_top_layer_atoms(current_base_surface, self.structure_config)
                                    if not len(surface_atoms_for_bonding):
                                        continue 
                                    
                                    distances = np.linalg.norm(surface_atoms_for_bonding.get_positions()[:,:2] - site_pos[:2], axis=1)
                                    surface_atom_idx = np.argmin(distances)
                                    surface_atom_symbol = surface_atoms_for_bonding[surface_atom_idx].symbol
                                    
                                    # Placement-only tolerance: use the dedicated anchor_bond_tolerance when set,
                                    # otherwise fall back to the shared fragmentation tolerance.
                                    placement_tolerance = db_config.anchor_bond_tolerance
                                    if placement_tolerance is None:
                                        placement_tolerance = self.full_config.analysis.fragmentation.tolerance_bond_cutoff
                                    bond_length = get_covalent_bond_cutoff(anchor_symbol, surface_atom_symbol, placement_tolerance)

                                    if bond_length is None or bond_length < 1.0: 
                                        anchor_atom_vdw = _get_vdw_radius(anchor_symbol)
                                        surface_atom_vdw = _get_vdw_radius(surface_atom_symbol)
                                        z_abs = (anchor_atom_vdw + surface_atom_vdw) * 0.9 + random.uniform(0.1, 0.5)
                                    else: 
                                        z_abs = bond_length + random.uniform(-0.2, 0.2)
                                    
                                    target_pos = np.array([site_pos[0], site_pos[1], surface_top_z + z_abs])

                                mol.translate(target_pos - mol.positions[anchor_atom_idx])
                                
                                if not is_collision(final_structure, mol, self.structure_config.overlap_threshold):
                                    final_structure.extend(mol)
                                    molecule_placed = True
                                    mol_name = mol.info.get('adsorbate_name', 'unknown')
                                    current_system_composition[mol_name] = current_system_composition.get(mol_name, 0) + 1
                                    break # Successful placement of this molecule, break retry loop

                            if molecule_placed:
                                placements += 1
                            else:
                                # Could not place this molecule after max retries.
                                # We stop trying to add more molecules to this system and check if we have enough.
                                break

                    if placements >= self.structure_config.n_molecules_min:
                        system_dir = surface_output_dir / f"system_{current_system_count + 1}"
                        system_dir.mkdir(exist_ok=True)
                        write_poscar(final_structure, "POSCAR", system_dir, vasp5=True)
                        
                        molecule_counts[placements] = molecule_counts.get(placements, 0) + 1
                        
                        comp_key = tuple(sorted(current_system_composition.items()))
                        if placements not in detailed_stats:
                             detailed_stats[placements] = {}
                        detailed_stats[placements][comp_key] = detailed_stats[placements].get(comp_key, 0) + 1
                        
                        current_system_count += 1
                        pbar.update(1)
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                             error_msg = (f"Failed to generate valid systems for {termination_id} after {MAX_CONSECUTIVE_FAILURES} consecutive attempts. "
                                          f"Could not place at least {self.structure_config.n_molecules_min} molecules (Min requirement). "
                                          "Please lower 'n_molecules_min' in your configuration or reduce the molecule size.")
                             logger.error(error_msg)
                             raise RuntimeError(error_msg)
                             
                        # Log warning occasionally to avoid spamming
                        if consecutive_failures % 5 == 0:
                            logger.warning(f"Retrying system generation... ({consecutive_failures} failures). "
                                           f"Managed to place {placements} molecules, but need {self.structure_config.n_molecules_min}.")
            
            logger.info(f"Database generation complete for termination: {termination_id}.")
            logger.info(f"Statistics for {termination_id}:")
            sorted_counts = sorted(molecule_counts.items())
            for count, num_systems in sorted_counts:
                logger.info(f"  - {num_systems} systems generated with {count} molecules.")
                if count in detailed_stats:
                    for comp, comp_count in detailed_stats[count].items():
                        comp_str = ", ".join([f"{n} x{c}" for n, c in comp])
                        logger.info(f"      * {comp_count} systems: {comp_str}")

        logger.info("All database generation tasks complete.")
