import logging
import numpy as np
from ase import Atoms
from typing import Optional
import tempfile
import os

logger = logging.getLogger(__name__)


def assign_stereochemistry_rdkit(fragment_atoms: Atoms, parent_structure: Optional[Atoms] = None) -> str:
    """
    Determine stereochemistry using RDKit CIP (Cahn-Ingold-Prelog) rules.
    
    Returns the stereochemistry string, e.g., 'LL', 'DD', 'DL', 'LLL', etc.,
    representing the configuration of each stereocenter (L = counterclockwise, D = clockwise).
    
    Parameters
    ----------
    fragment_atoms : Atoms
        ASE Atoms object of the fragment/molecule
    parent_structure : Atoms, optional
        Full structure for context (not currently used)
    
    Returns
    -------
    str
        Stereochemistry string ('LL', 'DD', 'DL', etc.) or 'unknown' if cannot determine
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        logger.warning("RDKit not installed. Cannot determine stereochemistry.")
        return 'unknown'
    
    try:
        # Convert ASE atoms to RDKit molecule
        mol = ase_to_rdkit_mol(fragment_atoms)
        if mol is None:
            return 'unknown'
        
        # Step 1: read the 3D geometry and set CW/CCW chiral tags on each atom.
        # This must come BEFORE AssignStereochemistry, which only converts
        # existing CW/CCW tags into CIP codes — it does not read 3D coords itself.
        Chem.AssignAtomChiralTagsFromStructure(mol)

        # Step 2: compute CIP R/S labels from the chiral tags.
        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)

        # Extract CIP codes from all stereocenters.
        # We output R/S directly rather than converting to L/D, because the L/D ↔ R/S
        # mapping depends on the specific molecule (e.g. L-cysteine is R-CIP, not S-CIP
        # like most L-amino acids), making any generic conversion error-prone.
        stereochemistry_list = []
        for atom in mol.GetAtoms():
            cip = atom.GetPropsAsDict().get('_CIPCode')
            if cip in ('R', 'S'):
                stereochemistry_list.append(cip)

        if not stereochemistry_list:
            return 'unknown'

        # Combine into single string (e.g., ['R', 'R'] → 'RR')
        stereochemistry = ''.join(stereochemistry_list)
        return stereochemistry
        
    except Exception as e:
        logger.debug(f"Could not assign stereochemistry with RDKit: {e}")
        return 'unknown'


def ase_to_rdkit_mol(atoms: Atoms) -> Optional[object]:
    """
    Convert ASE Atoms object to RDKit Mol object with 3D coordinates.
    
    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    
    Returns
    -------
    Mol or None
        RDKit Mol object with coordinates, or None if conversion fails
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from ase.io import write
        
        # Write to temporary XYZ file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            write(f.name, atoms)
            xyz_file = f.name
        
        try:
            # Read with RDKit — XYZ gives coordinates only, no bonds
            mol = Chem.MolFromXYZFile(xyz_file)

            if mol is None:
                logger.debug("RDKit could not read XYZ file")
                return None

            # XYZ has no bond info — infer connectivity from 3D geometry.
            # Try rdDetermineBonds first (RDKit ≥ 2022.03); fall back to a manual
            # distance-based approach for older RDKit versions.
            connectivity_ok = False
            try:
                from rdkit.Chem import rdDetermineBonds
                mol_rw = Chem.RWMol(mol)
                rdDetermineBonds.DetermineConnectivity(mol_rw)
                mol = mol_rw.GetMol()
                connectivity_ok = True
            except Exception as e:
                logger.debug(f"rdDetermineBonds failed ({e}), using distance-based fallback")

            if not connectivity_ok:
                # Fallback: add single bonds wherever distance < 1.2 × sum of covalent radii
                try:
                    from ase.data import covalent_radii as _cov_r
                    mol_rw = Chem.RWMol(mol)
                    conf = mol_rw.GetConformer()
                    n_at = mol_rw.GetNumAtoms()
                    pts = np.array([[conf.GetAtomPosition(k).x,
                                     conf.GetAtomPosition(k).y,
                                     conf.GetAtomPosition(k).z] for k in range(n_at)])
                    for ii in range(n_at):
                        for jj in range(ii + 1, n_at):
                            d = np.linalg.norm(pts[ii] - pts[jj])
                            r1 = _cov_r[mol_rw.GetAtomWithIdx(ii).GetAtomicNum()]
                            r2 = _cov_r[mol_rw.GetAtomWithIdx(jj).GetAtomicNum()]
                            if d < (r1 + r2) * 1.2:
                                try:
                                    mol_rw.AddBond(ii, jj, Chem.BondType.SINGLE)
                                except Exception:
                                    pass
                    mol = mol_rw.GetMol()
                    connectivity_ok = True
                except Exception as e2:
                    logger.debug(f"Distance-based connectivity also failed: {e2}")
                    return None

            if not connectivity_ok:
                return None

            conf = mol.GetConformer()
            if conf is None:
                logger.debug("No conformer found in RDKit mol")
                return None

            return mol
            
        finally:
            # Clean up temp file
            if os.path.exists(xyz_file):
                os.unlink(xyz_file)
        
    except Exception as e:
        logger.debug(f"Failed to convert ASE to RDKit: {e}")
        return None
