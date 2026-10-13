
import logging
import argparse
import time
import pickle
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import psutil
import os # Added for setup_logger
import logging # Ensure logging is imported
import random # Added for reproducibility
import datetime # Added for timestamped file copying

logger = logging.getLogger(__name__) # Initialize logger for main.py
import numpy as np # Added for reproducibility
from typing import List, Dict, Any, Optional # Added for type hinting

from ase import Atom, Atoms # Added for creating Atoms objects
from .config import load_config, Config # Added Config import
from .pipeline import process_system_for_features # Import process_system_for_features
from .analysis.constants import ATOMIC_COVALENT_RADIUS # Import ATOMIC_COVALENT_RADIUS
from .ml.features import extract_features # Import extract_features
from .plotting.plots import plot_highly_correlated_features # Import plot_highly_correlated_features
from .ml.features import analyze_system_similarity # Import analyze_system_similarity
from .io.classification_writers import write_classified_systems # Import write_classified_systems
from .ml.training import train_ml_models # Import train_ml_models
from .io.classification_writers import plot_similarity_heatmap # Import plot_similarity_heatmap
from .generation.generation_ml import MLGenerator # Import MLGenerator
from .generation.generation_database import DatabaseGenerator # Import DatabaseGenerator


from .analysis.chemistry import compute_3d_structure_hash as _compute_3d_structure_hash


def print_classification_summary(classifications_with_scores: Dict[str, Any], 
                                  overall_similarity_stats: Dict[str, Any],
                                  energy_stats: Dict[str, Any]) -> None:
    """Print a formatted summary of system classifications."""
    try:
        logger.info("\n" + "=" * 80)
        logger.info("SYSTEM CLASSIFICATION ANALYSIS SUMMARY")
        logger.info("=" * 80)
        
        logger.info("\n📊 CLASSIFICATION BREAKDOWN:")
        for category, systems in classifications_with_scores.items():
            if isinstance(systems, list) and len(systems) > 0:
                avg_sim = np.mean([s.get('similarity_score', 0) for s in systems if isinstance(s, dict)])
                logger.info(f"  • {category:25s}: {len(systems):4d} systems (avg similarity: {avg_sim:.3f})")
        
        logger.info("\n📈 OVERALL STATISTICS:")
        if overall_similarity_stats:
            logger.info(f"  • Mean similarity score: {overall_similarity_stats.get('mean_similarity', 0):.3f}")
            logger.info(f"  • Std dev similarity:    {overall_similarity_stats.get('std_similarity', 0):.3f}")
            logger.info(f"  • Min similarity:        {overall_similarity_stats.get('min_similarity', 0):.3f}")
            logger.info(f"  • Max similarity:        {overall_similarity_stats.get('max_similarity', 0):.3f}")
        
        if energy_stats:
            logger.info(f"\n  • Avg total energy:      {energy_stats.get('mean_total_energy', 0):.3f} eV")
            logger.info(f"  • Avg ads energy:        {energy_stats.get('mean_ads_energy', 0):.3f} eV")
        
        logger.info("=" * 80 + "\n")
    except Exception as e:
        logger.debug(f"Could not print classification summary: {e}")


def setup_logger(log_filename="ml-sapie-output.log"):
    """Configure root logger to stdout; sbatch script mirrors stdout to ml-sapie-output.log."""
    os.makedirs(os.path.dirname(log_filename) or ".", exist_ok=True)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    root_logger.handlers = []
    root_logger.addHandler(stream_handler)

    return root_logger


def save_config_to_output(config: Config, config_path: str) -> None:
    """
    Saves a copy of the input configuration file to the output directory
    with a timestamp for audit trail purposes.
    
    Parameters
    ----------
    config : Config
        The main validated configuration object.
    config_path : str
        Path to the original input.yaml file.
    """
    try:
        output_dir = Path(config.io.output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        config_filename = f"input_used_{timestamp}.yaml"
        config_copy_path = output_dir / config_filename
        
        shutil.copy(config_path, config_copy_path)
        logger.info(f"Configuration saved to {config_copy_path}")
    except Exception as e:
        logger.warning(f"Could not save config copy: {e}")

def discover_systems(base_directory: str, config: Config) -> List[Dict[str, Any]]: # Type changed to Config
    """
    Discovers VASP systems within the specified base directory by recursively
    looking for directories containing OUTCAR and CONTCAR files.

    Parameters
    ----------
    base_directory : str
        The path to the directory where VASP system folders are located.
    config : Config
        The main validated configuration object.

    Returns
    -------
    List[Dict[str, Any]]
        A list of dictionaries, where each dictionary contains configuration
        details for a discovered VASP system. Returns an empty list if
        no systems are found or the base directory does not exist.
    """
    systems = []
    base_directory = Path(base_directory)
    if not base_directory.exists():
        logger.error(f"Base directory not found: {base_directory}")
        return []

    # Recursively find all OUTCAR files
    for outcar_path in base_directory.rglob("OUTCAR"):
        system_dir = outcar_path.parent
        contcar_path = system_dir / "CONTCAR"

        if contcar_path.exists():
            # The system name will be the name of the directory containing OUTCAR/CONTCAR
            system_name = system_dir.name
            system_config = {
                "name": system_name,
                "directory": system_dir,
                "surface_atom_types": config.physics.surface_atom_types,
                "ad_atom_element": config.physics.ad_atoms,

                "atomic_charges": config.physics.atomic_charges,
                "tolerance_bond_cutoff": config.analysis.fragmentation.tolerance_bond_cutoff,
                "surface_gas_phase_energy": config.physics.energetic_references.surface_gas_phase_energy,
                "reference_gas_phase_energies": config.physics.reference_gas_phase_energies,
                "reactive_states": config.physics.reactive_states.model_dump(),
                "energy_validation": config.physics.energy_validation.model_dump()
            }
            systems.append(system_config)
    
    logger.info(f"Discovered {len(systems)} VASP systems")
    return systems

def run_process(config: Config) -> Optional[List[Dict[str, Any]]]: 
    """
    Executes the 'process' stage of the pipeline. Discovers VASP systems,
    processes them in parallel to extract raw features, and saves the
    processed data.

    Parameters
    ----------
    config : Config
        The main validated configuration object.

    Returns
    -------
    Optional[List[Dict[str, Any]]]
        A list of dictionaries, where each dictionary contains the processed
        data for a VASP system. Returns None if no systems
        are successfully processed.
    """
    overall_output_dir = config.io.output_directory
    ml_output_dir = overall_output_dir / "ml_analysis"
    ml_output_dir.mkdir(exist_ok=True, parents=True)

    save_config_to_output(config, "src/input.yaml")
    logger.info("Starting 'process' stage: discovering and processing VASP systems...")
    systems = discover_systems(config.io.base_directory, config)
    if not systems:
        logger.error("No VASP systems found!")
        return None # Return None as per type hint

    results = []
    total = len(systems)
    completed = 0
    failed = 0
    start_time = time.time()
    log_every = max(1, total // 20)  # log at every ~5% increment

    with ProcessPoolExecutor(max_workers=config.run_settings.n_processes) as executor:
        future_to_system = {executor.submit(process_system_for_features, system, ATOMIC_COVALENT_RADIUS, config.analysis.fragmentation.replication, overall_output_dir, config): system for system in systems}
        for future in as_completed(future_to_system):
            result = future.result()
            completed += 1
            if result:
                results.append(result)
            else:
                failed += 1

            if completed % log_every == 0 or completed == total:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                remaining = total - completed
                eta_s = remaining / rate if rate > 0 else 0
                logger.info(
                    f"Progress: {completed}/{total} done "
                    f"({100*completed/total:.1f}%) | "
                    f"failed: {failed} | "
                    f"elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))} | "
                    f"ETA: {time.strftime('%H:%M:%S', time.gmtime(eta_s))}"
                )

    if not results:
        logger.error("No systems were successfully processed!")
        return None # Return None as per type hint
        
    processed_data_path = ml_output_dir / "processed_data.pkl"
    with open(processed_data_path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"Processing complete. Saved processed data to {processed_data_path}")
    return results # Return results for subsequent stages

def run_train(config: Config, results: Optional[List[Dict[str, Any]]] = None) -> None: # Type changed to Config
    """
    Executes the 'train' stage of the pipeline. Loads processed data,
    extracts and scales features (optionally applying dimensionality reduction
    like PCA), performs similarity analysis, and trains machine learning models.

    Parameters
    ----------
    config : Config
        The main validated configuration object.
    results : Optional[List[Dict[str, Any]]], optional
        A list of dictionaries containing processed data for VASP systems.
        If None, data is loaded from `processed_data.pkl`. Defaults to None.
    """
    overall_output_dir = config.io.output_directory
    ml_output_dir = overall_output_dir / "ml_analysis"
    processed_data_path = ml_output_dir / "processed_data.pkl"
    features_data_path = ml_output_dir / "features_data.pkl"

    if results is None: # If not passed from run_process, load it
        if not processed_data_path.exists():
            logger.error(f"Processed data not found at {processed_data_path}. Please run the 'process' stage first.")
            return
        with open(processed_data_path, "rb") as f:
            results = pickle.load(f)

    save_config_to_output(config, "src/input.yaml")
    logger.info("Starting 'train' stage: loading processed data and training models...")
    
    feature_vectors, feature_names, scaler, master_elements, master_pair_keys = extract_features(results, config)
    
    if feature_vectors is None:
        logger.error("Feature extraction failed, cannot proceed with training or similarity analysis.")
        return # Gracefully exit run_train

    # Scale feature vectors *after* extraction and *before* saving/using them for ML/analysis
    feature_vectors_scaled = scaler.transform(feature_vectors)
    logger.info("Feature vectors scaled.")

    pca_model = None
    selector = None
    if config.ml.feature_reduction.enable:
        method = config.ml.feature_reduction.method
        n_components = config.ml.feature_reduction.n_components

        if method == "pca":
            logger.info(f"Applying PCA with n_components={n_components} for dimensionality reduction.")
            from sklearn.decomposition import PCA
            pca_model = PCA(n_components=n_components)
            feature_vectors_scaled = pca_model.fit_transform(feature_vectors_scaled)
            feature_names = [f"pca_component_{i+1}" for i in range(feature_vectors_scaled.shape[1])]
            logger.info(f"Reduced feature dimensionality to {feature_vectors_scaled.shape[1]} components.")

        elif method == "selectkbest":
            k = int(n_components)
            logger.info(f"Applying SelectKBest with k={k} using f_regression scored against both energy targets.")
            from sklearn.feature_selection import SelectKBest, f_regression

            # Collect both energy targets from results — only rows with valid energies,
            # matching the valid_indices filtering done in training.py.
            valid_indices = [
                i for i, r in enumerate(results)
                if r.get("total_energies") and r.get("adsorption_energies")
            ]
            y_total = np.array([results[i]["total_energies"][0][0] for i in valid_indices])
            y_ads   = np.array([results[i]["adsorption_energies"][0][0] for i in valid_indices])
            X_valid = feature_vectors_scaled[valid_indices]

            # Score features against each target independently using only valid rows,
            # then take the maximum so features informative for either target are retained.
            f_total, _ = f_regression(X_valid, y_total)
            f_ads,   _ = f_regression(X_valid, y_ads)
            combined_scores = np.maximum(f_total, f_ads)

            # Build selector: fit on valid rows with total energy target so sklearn
            # sets the internal shape, then override scores with the combined scores.
            top_k_indices = np.argsort(combined_scores)[-k:][::-1]
            selector = SelectKBest(f_regression, k=k)
            selector.fit(X_valid, y_total)
            selector.scores_ = combined_scores
            selector.pvalues_ = np.ones(len(combined_scores))  # placeholder

            # Apply to full feature matrix (all 7179 rows) and update feature names
            n_orig = feature_vectors_scaled.shape[1]
            feature_vectors_scaled = selector.transform(feature_vectors_scaled)
            feature_names = [feature_names[i] for i in top_k_indices]
            logger.info(f"Reduced feature dimensionality from {n_orig} to {feature_vectors_scaled.shape[1]} features.")

        else:
            logger.warning(f"Unknown feature_reduction method '{method}'. Skipping feature reduction.")

    # Save extracted features and scaler (and dimensionality reduction objects) for 'generate' stage
    reduction_label = " and PCA-reduced" if pca_model else (" and SelectKBest-reduced" if selector else "")
    with open(features_data_path, "wb") as f:
        pickle.dump({
            "feature_vectors": feature_vectors_scaled,
            "feature_names": feature_names,
            "scaler": scaler,
            "pca_model": pca_model,
            "selector": selector,
            "master_elements": master_elements,
            "master_pair_keys": master_pair_keys,
            "results": results
        }, f)
    logger.info(f"Extracted features (scaled{reduction_label}) saved to {features_data_path}")

    # If dimensionality reduction was applied, per-feature correlation plots are less meaningful.
    if pca_model is None and selector is None: # Only plot correlations for original features
        non_soap_feature_indices = [i for i, name in enumerate(feature_names) if not name.startswith("soap_")]
        non_soap_feature_vectors_for_plotting = feature_vectors_scaled[:, non_soap_feature_indices]
        non_soap_feature_names_for_plotting = [feature_names[i] for i in non_soap_feature_indices]
        plot_highly_correlated_features(non_soap_feature_vectors_for_plotting, non_soap_feature_names_for_plotting, overall_output_dir)
    else:
        logger.info("Skipping correlation plots for individual features as PCA has been applied.")
    
    # Analyze and write classified systems
    analysis_results = analyze_system_similarity(results, feature_vectors_scaled, feature_names, config.ml, overall_output_dir) # <-- Passes scaled features

    if analysis_results:
        classifications_with_scores = analysis_results["summary_data"]["classifications_with_scores"]
        overall_similarity_stats = analysis_results["summary_data"]["overall_similarity_stats"]
        energy_stats = analysis_results["summary_data"]["energy_stats"]
        n_systems = analysis_results["summary_data"]["n_systems"]
        similarity_matrix_data = analysis_results["similarity_matrix_data"]

        write_classified_systems(classifications_with_scores, overall_similarity_stats, energy_stats, n_systems, results, overall_output_dir)
        print_classification_summary(classifications_with_scores, overall_similarity_stats, energy_stats)
        plot_similarity_heatmap(similarity_matrix_data, config.ml, overall_output_dir)
    else:
        logger.warning("Similarity analysis skipped due to no valid feature vectors.")


    if config.run_settings.enable_ml:
        train_ml_models(results, feature_vectors_scaled, feature_names, config.ml, ml_output_dir) # <-- Passes feature names
    else:
        logger.warning("ML training is disabled in the config. Skipping 'train' stage.")
    
    logger.info("\n" + "=" * 80)
    logger.info("'train' STEP COMPLETED SUCCESSFULLY")
    logger.info("=" * 80 + "\n")


def run_generate(config: Config, results: Optional[List[Dict[str, Any]]] = None) -> None:
    """
    Executes the 'generate' stage of the pipeline. Loads trained ML models
    and features, then generates new candidate structures using either
    random sampling or Bayesian Optimization, and selects the most stable ones.
    """
    overall_output_dir = config.io.output_directory
    ml_output_dir = overall_output_dir / "ml_analysis"
    features_data_path = ml_output_dir / "features_data.pkl"
    model_path = ml_output_dir / "models" / "trained_ml_models.pkl"

    if not features_data_path.exists():
        logger.error(f"Features data not found at {features_data_path}. Please run the 'train' stage first.")
        return
        
    if not model_path.exists():
        logger.error(f"Trained models not found at {model_path}. Please run the 'train' stage first.")
        return

    save_config_to_output(config, "src/input.yaml")
    logger.info("Starting 'generate' stage: loading models and generating new structures...")
    
    # Load features data
    with open(features_data_path, "rb") as f:
        features_data = pickle.load(f)
        feature_vectors_scaled = features_data["feature_vectors"]
        feature_names = features_data["feature_names"]
        scaler = features_data["scaler"]
        pca_model = features_data.get("pca_model", None)
        selector = features_data.get("selector", None)
        master_elements = features_data["master_elements"]
        master_pair_keys = features_data["master_pair_keys"]
        results_for_generation = features_data["results"]


    with open(model_path, "rb") as f:
        model_data = pickle.load(f)
        predictor_total = model_data["predictor_total"]
        predictor_ads = model_data["predictor_ads"]

    # Validate that both predictors have at least one surviving model.
    surviving_total = list(predictor_total.models.keys())
    surviving_ads   = list(predictor_ads.models.keys())
    if not surviving_total or not surviving_ads:
        logger.error(
            f"Cannot run generate: one or both predictors have no trained models. "
            f"total={surviving_total}, ads={surviving_ads}. "
            "Re-run the 'train' stage and check for errors in model training."
        )
        return
    logger.info(f"Loaded predictors — total: {surviving_total}, ads: {surviving_ads}")

    if config.ml.generate_structures:
        # These local imports are now handled within MLGenerator's _prepare_available_surfaces method.
        # from src.io.vasp import read_contcar
        # from .generation.surface import create_surface, extract_clean_surface
        
        # --- Adsorbate Sourcing: Collect unique fragments with stereochemistry and protonation ---
        from .analysis.stereochemistry import assign_stereochemistry_rdkit, ase_to_rdkit_mol
        from .analysis.protonation import detect_protonation_state
        from .analysis.chemistry import compute_3d_structure_hash

        # Pass 1: collect adsorption energies per fragment hash from training data
        hash_to_energies = {}
        hash_to_mol_and_parent = {}
        for res in results_for_generation:
            if not res.get("mol_fragments"):
                continue
            e_ads = None
            if res.get("adsorption_energies"):
                e_ads = res["adsorption_energies"][0][0]
            for frag_data in res["mol_fragments"]:
                symbols = [s for s, p in frag_data]
                positions = [p for s, p in frag_data]
                fragment_mol = Atoms(symbols=symbols, positions=positions)
                mol_hash = compute_3d_structure_hash(fragment_mol)
                if mol_hash not in hash_to_mol_and_parent:
                    hash_to_mol_and_parent[mol_hash] = (fragment_mol, res.get('structure_atoms'))
                if e_ads is not None:
                    hash_to_energies.setdefault(mol_hash, []).append(e_ads)

        # Pass 2: build unique fragment list with metadata + mean training adsorption energy
        adsorbate_molecules = []
        for mol_hash, (fragment_mol, parent_structure) in hash_to_mol_and_parent.items():
            enantiomer = assign_stereochemistry_rdkit(fragment_mol, parent_structure=parent_structure)
            protonation = detect_protonation_state(fragment_mol)
            energies = hash_to_energies.get(mol_hash, [])
            mean_ads_energy = float(np.mean(energies)) if energies else None

            adsorbate_molecules.append({
                'molecule': fragment_mol,
                'hash_3d': mol_hash,
                'formula': fragment_mol.get_chemical_formula(),
                'enantiomer': enantiomer,
                'protonation': protonation,
                'mean_ads_energy': mean_ads_energy,
            })
            mean_str = f"{mean_ads_energy:.3f} eV" if mean_ads_energy is not None else "N/A"
            logger.info(f"Fragment: {fragment_mol.get_chemical_formula():15s} | "
                       f"Enantiomer: {enantiomer:6s} | Protonation: {protonation:15s} | "
                       f"Mean E_ads (train): {mean_str}")

        if not adsorbate_molecules:
            logger.error("No adsorbate molecules (fragments) found in processed data. Cannot generate structures.")
            return

        logger.info(f"\nCollected {len(adsorbate_molecules)} unique fragments with stereochemistry and protonation labels")

        # Initialize MLGenerator with extracted data
        generator = MLGenerator( 
            config.ml, config, 
            ml_adsorbates_configs=config.ml.adsorbates, # Pass original ML adsorbate configs
            fragment_molecules=adsorbate_molecules, # Pass unique fragment molecules
            results_for_generation=results_for_generation, # Pass results for internal surface prep
            predictor_total=predictor_total, predictor_ads=predictor_ads,
            master_elements=master_elements,
            master_pair_keys=master_pair_keys,
            feature_scaler=scaler,
            pca_model=pca_model,
            selector=selector
        )

        candidates_raw = []
        if config.ml.bayesian_optimization.enable:
            logger.info("Bayesian Optimization is enabled. Generating candidates via BO.")
            absorbate_conformations = generator.absorbate_builder.generate_conformations(
                int(config.ml.n_candidates * 5),
                weights=generator.fragment_selection_weights
            )
            
            # PHASE 3: Check if discovery mode is enabled
            discovery_config = getattr(config.ml, 'discovery', None)
            if discovery_config and getattr(discovery_config, 'enable', False):
                logger.info("PHASE 3: Discovery mode enabled. Running iterative BO for structure discovery...")
                n_iterations = getattr(discovery_config, 'n_iterations', 5)
                selected_candidates, discovery_summary = generator.bayesian_optimize_structures_iterative(
                    generator.available_surfaces, 
                    absorbate_conformations,
                    n_iterations=n_iterations
                )
                
                # Write results directly (already selected and predicted)
                if selected_candidates:
                    logger.info(f"Phase 3 complete: {len(selected_candidates)} best candidates selected across all iterations")
                    from .io.writers import write_best_candidates # Local import
                    from .plotting.plots import create_generation_analysis # Local import
                    generated_structures_output_dir = ml_output_dir / "generated_structures"
                    
                    # Format selected_candidates as tuples for write_best_candidates
                    write_best_candidates(
                        selected_candidates, 
                        generated_structures_output_dir, 
                        overall_output_dir,
                        enable_interactive_3d_viz=config.run_settings.enable_interactive_3d_viz
                    )
                    create_generation_analysis(selected_candidates, generated_structures_output_dir)
                    
                    # Write discovery summary
                    logger.info("=" * 80)
                    logger.info("PHASE 3 DISCOVERY SUMMARY")
                    logger.info("=" * 80)
                    if discovery_summary.get('discovery_progress'):
                        logger.info("Discovery Progress (best E_ads per iteration):")
                        for progress in discovery_summary['discovery_progress']:
                            logger.info(f"  Iteration {progress['iteration']}: {progress['best_e_ads']:.4f} eV "
                                       f"(unc={progress['best_uncertainty']:.4f} eV, n_cand={progress['n_candidates']})")
                    if discovery_summary.get('molecule_count_analysis', {}).get('by_count'):
                        logger.info("Molecule Count Analysis:")
                        for n_mol, stats in discovery_summary['molecule_count_analysis']['by_count'].items():
                            logger.info(f"  n={n_mol}: mean E_ads={stats['mean_e_ads']:.4f} eV, min={stats['min_e_ads']:.4f} eV")
                    logger.info("=" * 80)
                    # Phase 3 complete - skip the standard flow below
                    return
                else:
                    logger.warning("Phase 3: No candidates were selected.")
            else:
                # Standard BO without Phase 3 discovery
                logger.info("Standard Bayesian Optimization (Phase 3 discovery disabled)")
                candidates_raw = generator.bayesian_optimize_structures(generator.available_surfaces, absorbate_conformations)
        else:
            logger.info("Bayesian Optimization is disabled. Generating candidates via random sampling.")
            candidates_raw = generator.generate_candidate_structures()
            
        if candidates_raw:
            logger.info(f"Generated {len(candidates_raw)} candidate structures. Predicting stability...")
            candidates_with_predictions = generator.predict_candidates_stability(candidates_raw)
            if candidates_with_predictions:
                selected_candidates = generator.select_best_candidates(candidates_with_predictions)
                if selected_candidates:
                    from .io.writers import write_best_candidates # Local import
                    from .plotting.plots import create_generation_analysis # Local import
                    generated_structures_output_dir = ml_output_dir / "generated_structures"
                    write_best_candidates(
                        selected_candidates, 
                        generated_structures_output_dir, 
                        overall_output_dir,
                        enable_interactive_3d_viz=config.run_settings.enable_interactive_3d_viz
                    )
                    create_generation_analysis(selected_candidates, generated_structures_output_dir)
                else:
                    logger.warning("No candidates were selected based on stability criteria.")
            else:
                logger.warning("No predictions could be made for the generated candidates.")
        else:
            logger.warning("No candidate structures were generated.")


def run_build_db(config: Config) -> None:
    """
    Executes the 'build-db' stage of the pipeline.
    """
    logger.info("Starting 'build-db' stage: generating new database from scratch...")
    if not config.database_generator or not config.database_generator.enable:
        logger.error("'database_generator' is not enabled or configured in your input YAML. Cannot proceed.")
        return
    db_generator = DatabaseGenerator(config.structure, config.database_generator, config.physics, config)
    db_generator.generate_database()


def run_outputs(config: Config) -> None:
    """
    Executes the 'outputs' stage: generates visualizations and analysis outputs
    from checkpoint files (without re-running the full pipeline).
    
    This requires:
    - ml_analysis/features_data.pkl
    - ml_analysis/processed_data.pkl
    - ml_analysis/models/trained_ml_models.pkl
    """
    logger.info("="*80)
    logger.info("Starting 'outputs' stage: generating visualizations from checkpoints...")
    logger.info("="*80)
    
    try:
        from .plotting.output_generation import generate_all_outputs
        logger.info("Running output generation...")
        success = generate_all_outputs(ml_config=config.ml)
        if success:
            logger.info("✅ Output generation completed successfully!")
        else:
            logger.error("❌ Output generation failed - check logs for details")
            return
    except Exception as e:
        logger.error(f"❌ Error running output generation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return


def run_full(config: Config) -> None: # Type changed to Config
    """
    Executes the entire analysis pipeline, including processing, training,
    and generation stages. Logs total execution time and peak memory usage.

    Parameters
    ----------
    config : Config
        The main validated configuration object.
    """
    start_time = time.time()
    logger.info("Starting full analysis pipeline...")
    
    results = run_process(config) # Capture results from run_process
    if results is None:
        logger.error("Process stage failed, cannot continue with train or generate stages.")
        return

    run_train(config, results) # Pass results to run_train
    run_generate(config) # run_generate will load features from file

    # Some final analysis that requires data from all stages
    overall_output_dir = config.io.output_directory
    ml_output_dir = overall_output_dir / "ml_analysis"
    processed_data_path = ml_output_dir / "processed_data.pkl"
    if processed_data_path.exists():
        with open(processed_data_path, "rb") as f:
            results_for_report = pickle.load(f) # Load results for report
        from .io.writers import create_comprehensive_report # Local import to resolve NameError
        create_comprehensive_report(results_for_report, config, ml_output_dir, overall_output_dir)

    # Generate outputs (visualizations and analysis)
    logger.info("\n" + "="*80)
    logger.info("Generating analysis visualizations and outputs...")
    logger.info("="*80)
    run_outputs(config)

    total_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info("ANALYSIS COMPLETE!")
    logger.info(f"Total analysis time: {total_time:.1f} seconds ({total_time / 60:.1f} minutes)")
    memory_info = psutil.virtual_memory()
    logger.info(f"Peak memory usage: {memory_info.percent:.1f}% ({memory_info.used / (1024 ** 3):.1f} GB)")

def main() -> None:
    """
    Main entry point for the VASP + ML analysis pipeline.
    Parses command-line arguments, loads configuration, sets up logging
    and random seeds, then executes the specified analysis stage (process,
    train, generate, or full_run).
    """
    parser = argparse.ArgumentParser(description="Run integrated VASP + ML analysis pipeline")
    parser.add_argument("config_file", help="Path to YAML configuration file")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("full_run", help="Run the full analysis pipeline (process, train, generate, outputs).")
    subparsers.add_parser("process", help="Process VASP data and extract features.")
    subparsers.add_parser("train", help="Train ML models on processed features.")
    subparsers.add_parser("generate", help="Generate new structures using trained models.")
    subparsers.add_parser("outputs", help="Generate visualizations and analysis outputs from checkpoints.")
    subparsers.add_parser("build-db", help="Build a new database of structures from scratch.")
    subparsers.add_parser("gui", help="Start the web-based GUI to view outputs.") # New GUI command
    
    args = parser.parse_args()
    
    config = load_config(args.config_file)
    
    # Check for slab_energy.txt and override config if it exists
    slab_energy_file = Path("slab_energy.txt")
    if slab_energy_file.exists():
        try:
            slab_energy = float(slab_energy_file.read_text().strip())
            logger.warning(
                f"slab_energy.txt found: overriding surface_gas_phase_energy "
                f"({config.physics.energetic_references.surface_gas_phase_energy} eV → "
                f"{slab_energy} eV). The timestamped config copy will reflect this override."
            )
            config.physics.energetic_references.surface_gas_phase_energy = slab_energy
        except ValueError:
            logger.warning("Found 'slab_energy.txt' but could not parse the energy value. Using value from input.yaml.")

    # Set random seeds for reproducibility
    random_seed = config.run_settings.random_seed # Access directly from Pydantic model
    random.seed(random_seed)
    np.random.seed(random_seed)
    logger.info(f"Global random seed set to: {random_seed}")

    setup_logger(config.io.output_directory / "ml-sapie-output.log") # Access directly from Pydantic model

    if args.command == "process":
        run_process(config)
    elif args.command == "train":
        run_train(config)
    elif args.command == "generate":
        run_generate(config)
    elif args.command == "outputs":
        run_outputs(config)
    elif args.command == "build-db":
        run_build_db(config)
    elif args.command == "gui": # New GUI command execution
        from . import gui # Import the GUI module
        logger.info("Starting ML-SAPIE GUI...")
        gui.run()
    else: # full_run or no command
        if config.database_generator and config.database_generator.enable:
            logger.info("Database generator is enabled but 'full_run' command will not execute it.")

        run_full(config)

if __name__ == "__main__":
    main()

