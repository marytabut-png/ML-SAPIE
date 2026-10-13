# ml_sapie/src/io/writers.py

import logging
from pathlib import Path
from collections import Counter
import pandas as pd
from ase.io import write
from ase.constraints import FixAtoms
import time # For timestamp in report
from typing import Dict, Any, List, Optional, Tuple # Added for type hinting
from ase import Atoms # Added for type hinting
import numpy as np # Import numpy
from ..config import Config, EnergyValidation, MLConfig, RunSettings # Import Pydantic config models

# Import geometry validator
from ..generation.geometry_validator import GeometryValidator

logger = logging.getLogger(__name__)

def _group_atoms_by_element(structure):
    """
    Returns a new ASE Atoms object with atoms grouped by element type
    but same geometry, cell, and PBC.
    """
    symbols = structure.get_chemical_symbols()

    # Preserve element order as they first appear
    unique_order = []
    for s in symbols:
        if s not in unique_order:
            unique_order.append(s)

    # Reorder atoms according to grouped elements
    grouped_indices = []
    for element in unique_order:
        grouped_indices.extend([i for i, sym in enumerate(symbols) if sym == element])

    atoms_grouped = structure[grouped_indices]
    atoms_grouped.set_cell(structure.get_cell())
    atoms_grouped.set_pbc(structure.get_pbc())

    # Correctly map FixAtoms constraints to the new atom order
    # structure[indices] typically handles this in ASE, but we ensure it here
    # to avoid the bug where constraints were being overwritten with old indices.
    
    new_constraints = []
    
    # Check if slicing already preserved them correctly
    if atoms_grouped.constraints:
         # If ASE slicing preserved them, trust it (it usually maps indices correctly)
         pass
    else:
        # If lost, manually map them
        for constr in structure.constraints:
            if isinstance(constr, FixAtoms):
                indices = constr.get_indices()
                mask = np.zeros(len(structure), dtype=bool)
                mask[indices] = True
                new_mask = mask[grouped_indices]
                new_constraints.append(FixAtoms(mask=new_mask))
    
    if new_constraints:
        atoms_grouped.set_constraint(new_constraints)

    return atoms_grouped



def write_poscar(structure, filename, output_dir, predictions=None, vasp5=True):
    """Write a structure to POSCAR format with grouped elements."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    poscar_path = output_dir / filename

    structure_grouped = _group_atoms_by_element(structure)

    # Write using ASE
    # Ensure vasp5=True is passed to support Selective Dynamics
    # direct=True ensures fractional coordinates
    write(str(poscar_path), structure_grouped, format='vasp', vasp5=vasp5, direct=True)

    if predictions:
        with open(str(poscar_path), 'r') as f:
            lines = f.readlines()
        
        comment = (
            f"ML Predicted - Ads: {predictions.get('adsorption_energy', 0):.3f} eV, "
            f"Total: {predictions.get('total_energy', 0):.3f} eV"
        )
        if 'adsorption_energy_uncertainty' in predictions:
            comment += f", Unc: ±{predictions['adsorption_energy_uncertainty']:.3f} eV"
        lines[0] = comment + "\n"

        with open(str(poscar_path), 'w') as f:
            f.writelines(lines)

    logger.debug("POSCAR written to {}".format(poscar_path))


def write_interactive_3d_viz(structure: Atoms, filename: str, output_dir: Path,
                             centers_of_mass: List[np.ndarray],
                             dipole_moment_vectors: List[np.ndarray],
                             mol_fragments: List[List[Tuple[str, np.ndarray]]]):
    """
    Generates a Jupyter Notebook (.ipynb) file with embedded NGLView visualization code.
    This notebook can be opened to view the structure interactively, including COM and dipole vectors.
    """
    try:
        import json
        import nbformat
        import pickle
        import base64
        import numpy as np # Needed for np.ndarray in notebook
        from nbformat.v4 import new_notebook, new_code_cell
        from io import StringIO
        from ase.io import read, write
        from ase import Atoms # Import Atoms for type hinting in notebook code

        interactive_viz_dir = output_dir / "interactive_visualizations"
        interactive_viz_dir.mkdir(exist_ok=True, parents=True)
        notebook_path = interactive_viz_dir / f"{filename}_interactive_viz.ipynb"

        # Serialize the full Atoms object to preserve cell and PBC
        atoms_pkl = pickle.dumps(structure)
        atoms_b64 = base64.b64encode(atoms_pkl).decode('utf-8')

        # Serialize COM and Dipole vectors
        com_pkl = pickle.dumps(np.array(centers_of_mass)) # Convert to np array for consistent serialization
        com_b64 = base64.b64encode(com_pkl).decode('utf-8')

        dipole_pkl = pickle.dumps(np.array(dipole_moment_vectors))
        dipole_b64 = base64.b64encode(dipole_pkl).decode('utf-8')

        # Code to be executed in the notebook
        code = f"""
import nglview as nv # Ensure nglview is imported as nv within the notebook
from ase.io import read
from io import StringIO
from ase import Atoms
import pickle
import base64
import numpy as np

# Deserialize the ASE Atoms object
atoms_b64 = '{atoms_b64}'
atoms_pkl = base64.b64decode(atoms_b64)
atoms = pickle.loads(atoms_pkl)

# Deserialize COM and Dipole vectors
com_b64 = '{com_b64}'
com_pkl = base64.b64decode(com_b64)
centers_of_mass = pickle.loads(com_pkl)

dipole_b64 = '{dipole_b64}'
dipole_pkl = base64.b64decode(dipole_b64)
dipole_moment_vectors = pickle.loads(dipole_pkl)


# Apply wrap to positions if PBC are enabled, so molecules appear correctly in unit cell
if any(atoms.get_pbc()):
    atoms.wrap()

view = nv.show_ase(atoms)
view.add_unitcell()
view.center() # Center the view on the atoms

# Set a background color for better contrast
view.stage.set_parameters(backgroundColor="white")

# Add default representation (e.g., licorice)
view.add_licorice()

# --- Visualize Centers of Mass (COM) ---
if len(centers_of_mass) > 0:
    # Create a single Shape object for all COM spheres
    com_shapes = nv.shape.Shape(view=view)
    for i, com_pos in enumerate(centers_of_mass):
        # Add a sphere at the COM position (green color, increased radius for visibility)
        com_shapes.add_sphere(com_pos.tolist(), [0, 1, 0], 1.0) # green color, radius 1.0
    # view.add_component(com_shapes) # Removed: Shape(view=view) handles this
    print(f"Added {len(centers_of_mass)} Center of Mass spheres (green).")

# --- Visualize Dipole Moment Vectors ---
if len(dipole_moment_vectors) > 0 and len(centers_of_mass) == len(dipole_moment_vectors):
    dipole_shapes = nv.shape.Shape(view=view)
    for i, dipole_vec in enumerate(dipole_moment_vectors):
        if np.linalg.norm(dipole_vec) > 1e-6: # Avoid drawing tiny vectors
            start_pos = centers_of_mass[i]
            # Scale the dipole vector for better visualization (e.g., length 3.0 Angstrom)
            target_length = 3.0
            current_length = np.linalg.norm(dipole_vec)
            scale_factor = target_length / current_length if current_length > 0 else 0
            end_pos = start_pos + dipole_vec * scale_factor
            
            # Add an arrow for the dipole moment (red color, thicker radius)
            dipole_shapes.add_arrow(start_pos.tolist(), end_pos.tolist(), [1, 0, 0], 0.2) # Red arrow, radius 0.2
    # view.add_component(dipole_shapes) # Removed: Shape(view=view) handles this
    print(f"Added {len(dipole_moment_vectors)} Dipole Moment vectors (red arrows).")

print(f"Interactive 3D visualization of {{atoms.get_chemical_formula()}} ({{atoms.get_global_number_of_atoms()}} atoms)")
view
"""
        # Create a new notebook
        notebook = new_notebook(cells=[new_code_cell(code)])

        # Write the notebook to a file
        with open(notebook_path, 'w') as f:
            nbformat.write(notebook, f)
        
        logger.debug(f"Interactive 3D visualization saved to {notebook_path}")
    except ImportError as e:
        logger.warning(f"Required library not installed for interactive 3D visualization: {e}. "
                       "Skipping interactive 3D visualization. Ensure nglview, nbformat, ipywidgets, and ase are installed and Jupyter kernel is running.")
    except Exception as e:
        logger.error(f"Error generating interactive 3D visualization for {filename}: {e}", exc_info=True)


def write_energy_explanation_guide(guide_path, summary_df):
    """Write a comprehensive guide explaining all energies in the output"""
    try:
        with open(guide_path, 'w') as f:
            f.write("# Understanding Generated Structures & Energy Predictions\n\n")
            
            f.write("## Energy Values Explained\n\n")
            
            f.write("### 1. **Predicted Total Energy** (eV)\n")
            f.write("   - Full electronic energy of the entire adsorbate-surface system\n")
            f.write("   - Absolute values (e.g., -387.5 eV) are not meaningful; only differences matter\n")
            f.write("   - Used for: Ranking relative stability, internal reference\n\n")
            
            f.write("### 2. **Predicted Adsorption Energy** (eV) ← MAIN STABILITY INDICATOR\n")
            f.write("   - Energy released when adsorbate binds to surface\n")
            f.write("   - **Negative = STABLE** (favorable bonding, adsorbate stays on surface)\n")
            f.write("   - **Positive = UNSTABLE** (repulsive, adsorbate desorbs from surface)\n")
            f.write("   - Calculated as: E_ads = E(system) - E(surface) - E(adsorbate)\n")
            f.write("   - Range in training data: typically -2.5 to +2.0 eV\n\n")
            
            f.write("### 3. **Predicted Adsorption Energy Uncertainty** (eV)\n")
            f.write("   - How confident is the ML model about the E_ads prediction\n")
            f.write("   - **Low uncertainty (< 0.2 eV)**: Model is CONFIDENT ✓ (good)\n")
            f.write("   - **Moderate uncertainty (0.2-0.3 eV)**: Model is REASONABLE\n")
            f.write("   - **High uncertainty (> 0.3 eV)**: Model is UNSURE ✗ (unreliable)\n")
            f.write("   - High uncertainty usually indicates **out-of-distribution structure**\n")
            f.write("     (structure unlike anything in training data)\n\n")
            
            f.write("---\n\n")
            f.write("## How Structures Are Generated\n\n")
            f.write("1. **Warm-Start**: BO starts from known stable training structures (E_ads ≈ -2.0 to -2.5 eV)\n")
            f.write("2. **Explore**: BO varies molecular placement/rotation to find similar stable configurations\n")
            f.write("3. **Refine**: ML model predicts energies; BO seeks regions of:\n")
            f.write("   - **Low uncertainty** (confident predictions)\n")
            f.write("   - **Low E_ads** (stable structures, if possible)\n")
            f.write("4. **Select**: Top candidates ranked by energy + 0.7×uncertainty\n\n")
            
            f.write("---\n\n")
            f.write("## How to Interpret Your Results\n\n")
            f.write("### Scenario 1: All Negative E_ads (✓ GOOD)\n")
            f.write("- Generated structures are predicted STABLE\n")
            f.write("- All candidates have favorable bonding\n")
            f.write("- High confidence in predictions\n")
            f.write("- Action: Proceed with DFT validation\n\n")
            
            f.write("### Scenario 2: Mix of Negative and Positive E_ads (~ ACCEPTABLE)\n")
            f.write("- Some stable, some unstable predictions\n")
            f.write("- May indicate boundary cases or uncertain predictions\n")
            f.write("- Check uncertainty values: low = trustworthy, high = unreliable\n")
            f.write("- Action: Validate most stable ones (lowest E_ads + lowest uncertainty)\n\n")
            
            f.write("### Scenario 3: All Positive E_ads (✗ PROBLEM INDICATOR)\n")
            f.write("- All candidates predicted unstable\n")
            f.write("- Likely causes:\n")
            f.write("  1. Training data itself is unstable (check if training mean E_ads > 0)\n")
            f.write("  2. Generated structures are out-of-distribution (high uncertainty)\n")
            f.write("  3. BO didn't converge well (check BO iterations)\n")
            f.write("- Action: Review uncertainty values; validate 1-2 best candidates (lowest E_ads)\n\n")
            
            f.write("---\n\n")
            f.write("## Next Steps After Generation\n\n")
            f.write("1. **Check candidates_summary.csv**\n")
            f.write("   - Look at E_ads and uncertainty columns\n")
            f.write("   - Low uncertainty structures are more trustworthy\n\n")
            f.write("2. **Review POSCAR files**\n")
            f.write("   - Visualize structure geometry (adsorbate placement, orientation)\n")
            f.write("   - Check for steric clashes, unrealistic configurations\n\n")
            f.write("3. **Run DFT Validation** on 5-10 best candidates\n")
            f.write("   - Use VASP or similar with same settings as training data\n")
            f.write("   - Compare actual E_ads vs ML prediction\n")
            f.write("   - Uncertainty should reflect prediction error\n\n")
            
            f.write("4. **Compare to Training Data**\n")
            if len(summary_df) > 0:
                f.write(f"   - Your candidates E_ads range: {summary_df['predicted_adsorption_energy'].min():.3f} to {summary_df['predicted_adsorption_energy'].max():.3f} eV\n")
                f.write(f"   - Your candidates uncertainty range: {summary_df['predicted_adsorption_energy_uncertainty'].min():.4f} to {summary_df['predicted_adsorption_energy_uncertainty'].max():.4f} eV\n")
                f.write("   - If uncertainty is high, structures may be beyond training distribution\n")
            
            f.write("\n---\n\n")
            f.write("## Technical Details: BO Objective Function\n\n")
            f.write("Bayesian Optimization minimizes: `obj = uncertainty - (E_ads / 5.0)`\n\n")
            f.write("This prioritizes:\n")
            f.write("1. **Finding confident regions** (low uncertainty first)\n")
            f.write("2. **Then refining for low energy** (within confident regions)\n\n")
            f.write("Rationale: Generated structures are inherently different from training,\n")
            f.write("so finding structures the model is confident about is more important\n")
            f.write("than forcing artificially negative energies.\n\n")
        
        logger.info(f"Energy explanation guide written to {guide_path}")
    except Exception as e:
        logger.error(f"Error writing energy explanation guide: {e}", exc_info=True)


def write_best_candidates(candidates, generated_structures_output_dir, overall_output_dir, enable_interactive_3d_viz=False):
    """Write all best candidates (ase.Atoms objects) to POSCAR files and optionally interactive 3D visualizations"""
    logger.info("Writing {} POSCAR files...".format(len(candidates)))
    generated_structures_output_dir = Path(generated_structures_output_dir)

    # Initialize geometry validator
    validator = GeometryValidator()
    
    # Create summary file
    summary_data = []
    validation_report = []
    valid_count = 0
    invalid_count = 0

    for i, (structure_dict, predictions_dict) in enumerate(candidates):
        atoms = structure_dict["structure"]
        predicted_total_energy = predictions_dict['total_energy']
        predicted_adsorption_energy = predictions_dict['adsorption_energy']
        predicted_adsorption_energy_uncertainty = predictions_dict.get('adsorption_energy_uncertainty')
        
        # VALIDATION: Check geometry before writing
        is_valid, validation_msg = validator.validate_structure(
            atoms,
            anchor_element=structure_dict.get('anchor_element', ['S']),
            z_min=2.0,
            z_max=4.0
        )
        
        # Infer a simple name, or use enumeration
        system_name = getattr(atoms, 'info', {}).get('name', f"candidate_{i+1}")
        poscar_filename = f"{system_name}.vasp"
        
        validation_report.append({
            'candidate': system_name,
            'valid': is_valid,
            'message': validation_msg,
            'n_atoms': len(atoms),
            'predicted_e_ads': predicted_adsorption_energy
        })
        
        if is_valid:
            valid_count += 1
            predictions = {
                "adsorption_energy": predicted_adsorption_energy,
                "total_energy": predicted_total_energy,
                "adsorption_energy_uncertainty": predicted_adsorption_energy_uncertainty
            }
            
            write_poscar(atoms, poscar_filename, generated_structures_output_dir, predictions=predictions)

            if enable_interactive_3d_viz:
                write_interactive_3d_viz(
                    atoms,
                    system_name,
                    overall_output_dir,
                    centers_of_mass=structure_dict.get('centers_of_mass', []),
                    dipole_moment_vectors=structure_dict.get('dipole_moment_vectors', []),
                    mol_fragments=structure_dict.get('mol_fragments', [])
                )

            # Add to summary
            summary_data.append({
                'filename': poscar_filename,
                'n_atoms': len(atoms),
                'chemical_formula': atoms.get_chemical_formula(),
                'enantiomer': structure_dict.get('enantiomer', 'unknown'),
                'protonation': structure_dict.get('protonation', 'unknown'),
                'predicted_total_energy': predicted_total_energy,
                'predicted_adsorption_energy': predicted_adsorption_energy,
                'predicted_adsorption_energy_uncertainty': predicted_adsorption_energy_uncertainty,
                'geometry_valid': True
            })
        else:
            invalid_count += 1
            logger.warning(f"Candidate {system_name} FAILED geometry validation: {validation_msg}")
            summary_data.append({
                'filename': poscar_filename,
                'n_atoms': len(atoms),
                'chemical_formula': atoms.get_chemical_formula(),
                'enantiomer': structure_dict.get('enantiomer', 'unknown'),
                'protonation': structure_dict.get('protonation', 'unknown'),
                'predicted_total_energy': predicted_total_energy,
                'predicted_adsorption_energy': predicted_adsorption_energy,
                'predicted_adsorption_energy_uncertainty': predicted_adsorption_energy_uncertainty,
                'geometry_valid': False,
                'validation_reason': validation_msg
            })

    # Log validation summary
    logger.info("=" * 80)
    logger.info("GEOMETRY VALIDATION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Valid candidates: {valid_count}")
    logger.info(f"Invalid candidates: {invalid_count}")
    logger.info(f"Pass rate: {100 * valid_count / len(candidates):.1f}%")
    
    if invalid_count > 0:
        logger.info("\nInvalid candidates details:")
        for report in validation_report:
            if not report['valid']:
                logger.info(f"  - {report['candidate']}: {report['message']}")
    logger.info("=" * 80)

    # Write summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_path = generated_structures_output_dir / "candidates_summary.csv"
    summary_df.to_csv(str(summary_path), index=False)

    # Write validation report
    validation_df = pd.DataFrame(validation_report)
    validation_path = generated_structures_output_dir / "geometry_validation_report.csv"
    validation_df.to_csv(str(validation_path), index=False)
    
    # Write comprehensive guide
    guide_path = generated_structures_output_dir / "ENERGY_EXPLANATION.md"
    write_energy_explanation_guide(guide_path, summary_df)
    
    logger.info("POSCAR files written to {}".format(generated_structures_output_dir))
    logger.info("Summary written to {}".format(summary_path))
    logger.info("Validation report written to {}".format(validation_path))
    logger.info("Energy explanation guide written to {}".format(guide_path))


def create_comprehensive_report(results: List[Dict[str, Any]], config: Config, ml_output_dir: Path, overall_output_dir: Path):
    """Create comprehensive analysis report"""
    try:
        report_path = ml_output_dir / "comprehensive_analysis_report.md"

        with open(str(report_path), 'w') as f:
            f.write("# Comprehensive VASP Analysis with Machine Learning Report\n\n")
            f.write("Generated on: {}\n\n".format(time.strftime('%Y-%m-%d %H:%M:%S')))

            # Dataset summary
            f.write("## Dataset Summary\n\n")
            f.write("- Total systems analyzed: {}\n".format(len(results)))
            f.write("- Systems with valid energies: {}\n".format(
                len([r for r in results if r.get('total_energies')]) ))
            f.write("- Systems with adsorption energies: {}\n\n".format(
                len([r for r in results if r.get('adsorption_energies')]) ))

            # Energy validation summary (using config data)
            f.write("## Energy Validation\n\n")
            f.write("- Energy validation enabled for cysteine-gold systems (as configured)\n")
            f.write("- Maximum total energy: {:.1f} eV\n".format(config.physics.energy_validation.max_total_energy))
            # Removing `max_adsorption_energy` as it's not defined in Pydantic schema
            f.write("- Unphysical systems automatically excluded\n\n")

            # Analysis results
            f.write("## Traditional Analysis Results\n\n")
            f.write("- System similarity heatmap generated in `{}/similarity_heatmaps/`\n".format(overall_output_dir))
            f.write("- Systems classified into 'most different', 'most similar', and 'middle similarity' categories.\n")
            f.write("- Detailed classification files and a summary are saved in `{}/classified_systems/` directory:\n".format(overall_output_dir))
            f.write("  - `most_different_systems.txt`: Outlier systems for further investigation.\n")
            f.write("  - `most_similar_systems.txt`: Redundant systems or closely related structures.\n")
            f.write("  - `middle_similarity_systems.txt`: Representative systems.\n")
            f.write("  - `classification_summary.txt`: An overview of the classification process.\n\n")

            # ML results
            f.write("## Machine Learning Results\n\n")
            if config.run_settings.enable_ml:
                f.write("### Models Trained\n")
                f.write("- Random Forest\n")
                f.write("- Gradient Boosting\n")
                # Check for XGBoost availability in config rather than global flag
                if "xgb" in config.ml.models:
                    f.write("- XGBoost\n")
                f.write("- Neural Network (if selected)\n")
                f.write("- Gaussian Process (with uncertainty quantification, if selected)\n")
                f.write("- NGBoost (with uncertainty quantification, if selected)\n\n")

                f.write("### Generated Structures\n")
                structures_dir = ml_output_dir / "generated_structures"
                poscar_files = list(structures_dir.glob("*.vasp"))
                f.write("- Number of generated structures: {}\n".format(len(poscar_files)))
                f.write("- POSCAR files location: `{}`\n".format(structures_dir))
                f.write("- Summary file: `{}`\n\n".format(structures_dir / 'candidates_summary.csv'))
            else:
                f.write("- Machine learning analysis was not enabled.\n\n")


            # Usage instructions
            f.write("## Usage Instructions\n\n")
            f.write("### Running VASP Calculations on Generated Structures\n")
            f.write("1. Copy the generated POSCAR files to your VASP calculation directories\n")
            f.write("2. Set up appropriate INCAR, POTCAR, and KPOINTS files\n")
            f.write("3. Run VASP calculations to validate the predicted stabilities\n")
            f.write("4. Compare actual energies with ML predictions\n\n")

            f.write("### Files Generated\n")
            f.write("- `{}/` - Traditional analysis results (e.g., similarity heatmaps, classified systems)\n".format(overall_output_dir.name))
            f.write("- `{}/models/` - Trained ML models (if ML enabled)\n".format(ml_output_dir.name))
            f.write("- `{}/generated_structures/` - New POSCAR files (if ML enabled and generation enabled)\n".format(ml_output_dir.name))
            f.write("- `{}/ml_analysis/*.csv` - Performance metrics and summaries (if ML enabled)\n\n".format(ml_output_dir.parent.name))

        logger.info("Comprehensive analysis report created: {}".format(report_path))

    except Exception as e:
        logger.error("Error creating comprehensive report: {}".format(e))