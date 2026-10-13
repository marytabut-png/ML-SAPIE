# ml_sapie/src/config.py

import yaml
from typing import Dict, Any, List, Optional, Union, Literal, Tuple
from pydantic import BaseModel, ConfigDict, Field, conint, confloat, FilePath, DirectoryPath, field_validator
from pydantic_core.core_schema import ValidationInfo
from pathlib import Path # Added for Path type hint


class StrictModel(BaseModel):
    """Base for every config section.

    `extra="forbid"` makes an unknown or misplaced key a hard validation error
    instead of being silently dropped. Without it, a mis-indented block (e.g.
    `reactive_states` written at the top level rather than under `physics`) or a
    misspelled knob is discarded without warning and the pipeline quietly runs
    with default values.
    """
    model_config = ConfigDict(extra="forbid")


class IoConfig(StrictModel):
    base_directory: DirectoryPath = Field(".", description="Base directory containing VASP system folders.")
    output_directory: Path = Field("outputs", description="Directory for all generated output files.")

class RunSettings(StrictModel):
    n_processes: conint(ge=1) = Field(1, description="Number of parallel processes to use for system processing.")
    enable_ml: bool = Field(True, description="Whether to enable ML model training and generation stages.")
    enable_interactive_3d_viz: bool = Field(False, description="Whether to generate interactive 3D visualizations for candidate structures.")
    random_seed: Optional[int] = Field(42, description="Global random seed for reproducibility.")

class EnergeticReferences(StrictModel):
    surface_gas_phase_energy: confloat() = Field(0.0, description="Gas-phase energy of the clean surface.")

class EnergyValidation(StrictModel):
    max_total_energy: confloat() = Field(0.0, description="Maximum allowed total energy for a VASP OUTCAR to be considered valid.")
    max_adsorption_energy: confloat() = Field(10.0, description="Maximum allowed adsorption energy for a system to be considered valid.")
    min_adsorption_energy: confloat() = Field(-15.0, description="Minimum allowed adsorption energy for a system to be considered valid.")

    @field_validator('min_adsorption_energy')
    @classmethod
    def min_less_than_max(cls, v, info: ValidationInfo):
        max_ads = info.data.get('max_adsorption_energy')
        if max_ads is not None and v >= max_ads:
            raise ValueError(
                f'min_adsorption_energy ({v} eV) must be less than '
                f'max_adsorption_energy ({max_ads} eV)'
            )
        return v

class ReactiveStateConfig(StrictModel):
    enabled: bool = Field(False, description="Enable state-aware adsorption energy corrections.")
    enumerate_protonation_states: bool = Field(
        False,
        description="Generate protonated/deprotonated adsorbate variants during database generation."
    )
    protonation_site_elements: List[str] = Field(
        default_factory=list,
        description="Elements allowed to be protonated (e.g. ['N'])."
    )
    deprotonation_site_elements: List[str] = Field(
        default_factory=list,
        description="Elements allowed to be deprotonated (e.g. ['O','S'])."
    )
    protonation_site_priority: Dict[str, int] = Field(
        default_factory=dict,
        description="Optional per-element priority for protonation (lower number = higher priority)."
    )
    deprotonation_site_priority: Dict[str, int] = Field(
        default_factory=dict,
        description="Optional per-element priority for deprotonation (lower number = higher priority)."
    )
    max_protonations: conint(ge=0) = Field(
        0,
        description="Maximum number of OPTIONAL protonation operations to apply per adsorbate template "
                    "(in addition to any forced ones). Set >=2 to allow multiple sites protonated at once."
    )
    max_deprotonations: conint(ge=0) = Field(
        0,
        description="Maximum number of OPTIONAL deprotonation operations to apply per adsorbate template "
                    "(in addition to any forced ones). Set >=2 to allow multiple sites deprotonated at once."
    )
    force_deprotonation_elements: List[str] = Field(
        default_factory=list,
        description="Elements whose bound hydrogens are ALWAYS removed in every generated variant "
                    "(e.g. ['S'] to guarantee a thiolate that anchors to the metal). Applied as a forced base "
                    "state before optional enumeration, so the protonated form never enters the pool. "
                    "Requires reactive_states.enabled=true."
    )
    force_protonation_elements: List[str] = Field(
        default_factory=list,
        description="Elements that ALWAYS receive an added proton in every generated variant. Applied as a "
                    "forced base state before optional enumeration. Requires reactive_states.enabled=true."
    )
    proton_bond_length: confloat(gt=0.0) = Field(
        1.05,
        description="Bond length (Å) used when adding a proton to a reactive site."
    )
    reservoir_chemical_potentials: Dict[str, float] = Field(
        default_factory=dict,
        description="Chemical potentials mu_i (eV) for generic reservoirs/species (e.g. H, e-, H2)."
    )
    state_stoichiometries: Dict[str, Dict[str, float]] = Field(
        default_factory=dict,
        description="Optional per-fragment stoichiometries nu_i by formula. Correction is sum_i(nu_i*mu_i)."
    )
    default_state_stoichiometry: Dict[str, float] = Field(
        default_factory=dict,
        description="Fallback stoichiometry nu_i applied when a formula has no explicit state entry."
    )

class PhysicsConfig(StrictModel):
    surface_atom_types: List[str] = Field(default_factory=list, description="List of chemical symbols of the surface atoms.")
    ad_atoms: str = Field("None", description="Chemical symbol of an adatom on the surface.")
    atomic_charges: Dict[str, float] = Field(default_factory=dict, description="Dictionary mapping element symbols to their partial charges.")
    energetic_references: EnergeticReferences = Field(default_factory=lambda: EnergeticReferences(surface_gas_phase_energy=0.0))
    reference_gas_phase_energies: Dict[str, float] = Field(default_factory=dict, description="Gas-phase energies of reference fragments.")
    energy_validation: EnergyValidation = Field(default_factory=EnergyValidation)
    reactive_states: ReactiveStateConfig = Field(default_factory=ReactiveStateConfig)

class FragmentationConfig(StrictModel):
    tolerance_bond_cutoff: confloat(ge=0.0) = Field(0.5, description="Tolerance added to covalent radii sum for bond detection.")
    replication: conint(ge=1) = Field(6, description="Replication factor for inter-fragment distance calculations.")

class PdfConfig(StrictModel):
    r_max: confloat(ge=0.0) = Field(30.0, description="Maximum distance for pair distribution function calculation.")
    bin_size: confloat(gt=0.0) = Field(0.1, description="Bin size for pair distribution function histogram.")

class SoapConfig(StrictModel):
    r_cut: confloat(ge=0.0) = Field(6.0, description="Cutoff radius for SOAP descriptors.")
    n_max: conint(ge=1) = Field(8, description="Principal quantum number for SOAP basis functions.")
    l_max: conint(ge=0) = Field(6, description="Angular momentum quantum number for SOAP basis functions.")

class AnalysisConfig(StrictModel):
    fragmentation: FragmentationConfig = Field(default_factory=FragmentationConfig, description="Configuration for molecular fragmentation.")
    pair_distribution_function: PdfConfig = Field(default_factory=PdfConfig, description="Configuration for pair distribution function calculation.")
    soap: SoapConfig = Field(default_factory=SoapConfig, description="Configuration for SOAP descriptor calculation.")


class PlacementDimensions(StrictModel):
    x_min: confloat() = Field(0.0)
    x_max: confloat() = Field(1.0)
    y_min: confloat() = Field(0.0)
    y_max: confloat() = Field(1.0)
    z_min: confloat() = Field(1.0, description="Minimum z-position for an adsorbed molecule, relative to the highest surface atom.")
    z_max: confloat() = Field(3.0, description="Maximum z-position for an adsorbed molecule, relative to the highest surface atom.")
    z_min_gas: confloat() = Field(5.0, description="Minimum z-position for a gas-phase molecule, relative to the highest surface atom.")
    z_max_gas: confloat() = Field(15.0, description="Maximum z-position for a gas-phase molecule, relative to the highest surface atom.")
    angle_min: confloat() = Field(0.0)
    angle_max: confloat() = Field(360.0)


class BayesianOptimizationConfig(StrictModel):
    enable: bool = Field(False, description="Whether to enable Bayesian Optimization for structure generation.")
    n_calls: conint(ge=1) = Field(50, description="Number of calls to the objective function for BO.")
    n_initial_points: conint(ge=1) = Field(10, description="Number of initial random points for BO.")
    predefined_surfaces: Optional[List[FilePath]] = Field(None, description="List of paths to predefined surface VASP/CONCAR files for BO.")
    dimensions: PlacementDimensions = Field(..., description="Search space dimensions for Bayesian Optimization.")


class DiscoveryConfig(StrictModel):
    """Configuration for PHASE 3: Iterative discovery loop."""
    enable: bool = Field(False, description="Whether to enable Phase 3 iterative discovery for finding new stable structures.")
    n_iterations: conint(ge=1) = Field(5, description="Number of discovery iterations (1 exploitation + n-1 discovery).")
    novelty_weight: confloat(ge=0.0, le=1.0) = Field(0.5, description="Uncertainty penalty weight for discovery objective (iterations 2+). minimize(E_ads - novelty_weight*uncertainty)")


class FeatureReduction(StrictModel):
    enable: bool = Field(False, description="Whether to enable feature dimensionality reduction.")
    method: str = Field("pca", description="Method for feature reduction (e.g., 'pca').")
    n_components: Union[confloat(gt=0.0, le=1.0), conint(ge=1)] = Field(0.95, description="Number of components for PCA (float for variance explained, int for fixed number).")


class SimilarityConfig(StrictModel):
    chunk_size: conint(ge=1) = Field(2000)
    metric: str = Field('cosine')
    pool_percentage: Optional[confloat(ge=0.0, le=100.0)] = Field(30.0, description="Defines the percentage of systems to include in the candidate pool for each category.")
    selection_percentage_from_pool: Optional[confloat(ge=0.0, le=100.0)] = Field(10.0, description="Percentage of systems to randomly select from the pool for each category's output file.")



class MLAdsorbateConfig(StrictModel):
    anchor_molecule: List[str] = Field(..., description="List of formulas/names of the anchor molecules.")
    placement_policy: Literal['adsorbed', 'gas_phase', 'any'] = Field('adsorbed', description="Policy for placing this molecule.")
    anchor_element: Optional[List[str]] = Field(None, description="List of elements to use as anchor for this molecule.")


class MLConfig(StrictModel):
    """Configuration for the machine learning part of the pipeline."""
    generate_structures: bool = Field(False)
    n_candidates: int = Field(50)
    n_best_candidates: int = Field(15)
    stability_threshold: float = Field(-0.5)
    models: List[str] = Field(default_factory=lambda: ["rf"])
    test_size: float = Field(0.2)
    random_state: int = Field(42)
    similarity: SimilarityConfig = Field(default_factory=SimilarityConfig)
    feature_reduction: FeatureReduction = Field(default_factory=FeatureReduction)
    bayesian_optimization: BayesianOptimizationConfig = Field(default_factory=lambda: BayesianOptimizationConfig(dimensions=PlacementDimensions()))
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    max_systems_for_plot: int = Field(250)
    adsorbates: Optional[List[MLAdsorbateConfig]] = None

    # --- Per-estimator hyperparameters (read by StabilityPredictor) ---
    # These are consumed in src/ml/models.py via ml_config.get(...). They must be
    # declared here or `extra="forbid"` rejects them; before they were declared,
    # pydantic silently dropped them and the hardcoded fallbacks were used instead.
    n_jobs: int = Field(-1, description="Parallel jobs for tree ensembles (-1 = all cores).")
    cv_folds: conint(ge=2) = Field(5, description="Number of cross-validation folds used during training.")
    rf_n_estimators: conint(ge=1) = Field(100, description="Number of trees for the RandomForest model ('rf').")
    xgb_n_estimators: conint(ge=1) = Field(100, description="Number of boosting rounds for XGBoost ('xgb').")
    cb_n_estimators: conint(ge=1) = Field(300, description="Number of boosting rounds for CatBoost ('cb').")
    nn_hidden_layers: Tuple[int, ...] = Field(
        (256, 128, 64), description="Hidden layer sizes for the MLPRegressor model ('nn')."
    )

    # --- Calibrated / OOD-aware uncertainty (src/ml/ood_uncertainty.py) ---
    uncertainty_target_coverage: confloat(gt=0.0, lt=1.0) = Field(
        0.90, description="Target coverage for the conformal uncertainty multiplier."
    )
    enable_ood_uncertainty: bool = Field(
        True, description="Add a distance-to-training-manifold term to the reported uncertainty."
    )
    ood_pca_components: conint(ge=1) = Field(40, description="PCA components used for the OOD distance metric.")
    ood_k_neighbors: conint(ge=1) = Field(5, description="Neighbours used for the OOD distance metric.")


class StructureConfig(StrictModel):
    surface_miller_index: List[int] = Field([1, 1, 1], description="Miller indices of the surface for synthetic surface generation.")
    surface_layers: conint(ge=1) = Field(4, description="Number of layers for the synthetic surface.")
    surface_size: List[int] = Field([4, 4], description="Dimensions of the synthetic surface.")
    surface_layers_fixed: conint(ge=1) = Field(2, description="Number of bottom layers to fix in the synthetic surface.")
    vacuum: confloat(ge=0.0) = Field(20.0, description="Vacuum layer thickness for synthetic surface.")
    always_reconstruct_surface: bool = Field(False, description="If true, always reconstruct the surface using provided parameters, even if the input is already a slab.")
    initial_supercell_size: Optional[List[int]] = Field(None, description="Size of the supercell in the input file, e.g., [4, 4].")
    crystal_structure: str = Field('fcc', description="Crystal structure of the bulk material (e.g., 'fcc', 'bcc', 'hcp').")
    lattice_parameter: Optional[float] = Field(None, description="Lattice parameter of the bulk material. If not provided, it will be estimated.")
    n_molecules_min: conint(ge=0) = Field(1, description="Minimum number of adsorbate molecules to place on the surface for each system.")
    n_molecules_max: conint(ge=0) = Field(1, description="Maximum number of adsorbate molecules to place on the surface for each system.")
    min_mol_distance: confloat(ge=0.0) = Field(2.0, description="Minimum allowed distance between centers of mass of two molecules.")
    overlap_threshold: confloat(ge=0.0, le=1.0) = Field(1.00, description="Overlap threshold for collision detection between atoms.")
    surface_top_layer_threshold: confloat(ge=0.0) = Field(0.5, description="Threshold for determining the top layer of surface atoms.")
    enumerate_terminations: bool = Field(False, description="If true, attempt to enumerate all distinct surface terminations for multi-element bulks using an advanced slab generation algorithm.")
    max_slabs_to_generate: Optional[conint(ge=1)] = Field(None, description="Maximum number of unique slabs to generate (e.g., if too many terminations are found).")
    primitive_slab_cell: bool = Field(True, description="Whether to use the primitive cell of the structure for SlabGenerator, which can affect the generated slabs.")
    min_slab_thickness: float = Field(5.0, description="Minimum thickness (Å) for generated slabs to ensure bulk-like behavior in the interior (passed to SlabGenerator as min_slab_size).")
    min_vacuum_thickness_for_slab_gen: float = Field(10.0, description="Minimum vacuum thickness (Å) for generated slabs (passed to SlabGenerator as min_vacuum_size).")
    symmetrize_slabs_in_gen: bool = Field(True, description="Whether to attempt to generate symmetric slabs during enumeration (passed to SlabGenerator.get_slabs() as 'symmetrize'). Set to False to potentially obtain more asymmetric/non-stoichiometric terminations.")
    
    # Geometry optimization parameters (LEVEL 1, 2, 3)
    apply_height_optimization: bool = Field(True, description="LEVEL 1: Whether to optimize Z-height using UFF energy scanning.")
    apply_geometry_relaxation: bool = Field(True, description="LEVEL 2: Whether to relax geometry using BFGS with UFF calculator.")
    apply_interaction_scoring: bool = Field(True, description="LEVEL 3: Whether to score inter-molecular interactions for multi-adsorbate systems.")
    height_optimization_z_range: confloat(ge=0.0) = Field(0.5, description="Z-range (±) to sample during height optimization (Å).")
    height_optimization_n_samples: conint(ge=2) = Field(5, description="Number of Z-height samples to test during optimization.")
    geometry_relax_fmax: confloat(ge=0.0) = Field(0.1, description="Force convergence criterion for geometry relaxation (eV/Å).")
    geometry_relax_max_steps: conint(ge=1) = Field(50, description="Maximum number of geometry relaxation steps.")
    use_uff_calculator: bool = Field(True, description="Legacy flag. Used only if relax_calculator is not set: True->'uff', False->'none'.")
    relax_calculator: str = Field("uff", description="Pre-relaxation backend: 'mace' (MLIP, recommended; correct Au-S chemisorption), 'uff' (fast but wrong for Au-S), or 'none' (skip).")
    mace_model: str = Field("small", description="MACE-MP foundation model size ('small'/'medium'/'large') or path to a local model file (use a local path on offline compute nodes).")
    mace_device: str = Field("cpu", description="Device for the MACE calculator: 'cpu' or 'cuda'.")
    mace_dispersion: bool = Field(True, description="Add D3 dispersion to MACE (needs torch-dftd). Matters for cysteine/Au vdW; falls back gracefully if unavailable.")
    freeze_anchor_z: bool = Field(False, description="If True, completely freeze Z-coordinate of anchor atoms during geometry relaxation (no movement allowed).")
    clamp_anchor_z: bool = Field(False, description="If True, allow anchor atom Z-movement but constrain it to stay within [z_min, z_max] bounds. Preferred over freeze_anchor_z for flexible height optimization.")

    @field_validator('n_molecules_max')
    @classmethod
    def max_not_less_than_min(cls, v, info: ValidationInfo):
        n_min = info.data.get('n_molecules_min')
        if n_min is not None and v < n_min:
            raise ValueError(
                f'n_molecules_max ({v}) must be >= n_molecules_min ({n_min}). '
                f'Set n_molecules_min <= n_molecules_max in the structure section.'
            )
        return v


class DBAdsorbateConfig(StrictModel):
    file: Optional[str] = Field(None, description="Path to the CONTCAR/POSCAR file for the adsorbate molecule. Only validated if database_generator.enable=true.")
    placement_policy: Literal['adsorbed', 'gas_phase', 'any'] = Field('adsorbed', description="Policy for placing this molecule.")

class DBAnchorRuleConfig(StrictModel):
    anchor_molecule: List[str] = Field(..., description="Formulas this anchor rule applies to.")
    anchor_element: Optional[List[str]] = Field(None, description="Allowed anchor elements for these formulas.")


class DatabaseGeneratorConfig(StrictModel):
    enable: bool = Field(False, description="Enable the database generation workflow.")
    surface_file: Optional[str] = Field(None, description="Path to the CONTCAR/POSCAR file for the surface. Only validated if enable=true.")
    surface_type: Literal['auto', 'slab', 'bulk'] = Field('auto', description="Type of the surface file ('auto', 'slab', or 'bulk'). 'auto' will try to detect automatically.")
    adsorbates: Optional[List[DBAdsorbateConfig]] = Field(None, description="List of adsorbate molecules to place on the surface.")
    n_systems_to_generate: conint(ge=1) = Field(100, description="Number of diverse systems to generate for the database.")
    output_database_directory: Optional[str] = Field(None, description="Directory to save the generated database.")
    dimensions: Optional[PlacementDimensions] = Field(None, description="Defines the search space (position, height, rotation) for placing molecules.")
    anchor_rules: Optional[List[DBAnchorRuleConfig]] = Field(
        None,
        description="Optional formula-specific anchor-element rules for database generation."
    )
    anchor_bond_tolerance: Optional[float] = Field(
        None,
        description="Tolerance (A) added to the sum of covalent radii when placing the anchor atom above the "
                    "surface (anchor height = covalent_radius(surface) + covalent_radius(anchor) + tolerance). "
                    "Lower values bring the molecule closer to the surface. If None, falls back to "
                    "analysis.fragmentation.tolerance_bond_cutoff. This knob affects placement only, not bond "
                    "detection / fragmentation."
    )
    surface_miller_index: Optional[List[int]] = Field(None, description="Miller indices of the surface for synthetic surface generation.")
    surface_size: Optional[List[int]] = Field(None, description="Dimensions of the synthetic surface.")
    surface_layers: Optional[conint(ge=1)] = Field(None, description="Number of layers for the synthetic surface.")


class Config(StrictModel):
    io: IoConfig = Field(default_factory=IoConfig, description="Input/Output configuration.")
    run_settings: RunSettings = Field(default_factory=RunSettings, description="General runtime settings.")
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig, description="Physics-related parameters.")
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig, description="Analysis parameters.")
    ml: MLConfig = Field(default_factory=MLConfig, description="Machine learning parameters.")
    structure: StructureConfig = Field(default_factory=StructureConfig, description="Structure generation parameters.")
    database_generator: Optional[DatabaseGeneratorConfig] = Field(None, description="Configuration for the database generation workflow.")


def load_config(config_path: str) -> Config: # Return type changed to Config Pydantic model
    """
    Loads and validates the YAML configuration file using Pydantic models.

    Parameters
    ----------
    config_path : str
        The path to the YAML configuration file.

    Returns
    -------
    Config
        A validated Pydantic Config model instance.
    """
    with open(config_path, "r") as f:
        config_data = yaml.safe_load(f)
    return Config(**config_data)
