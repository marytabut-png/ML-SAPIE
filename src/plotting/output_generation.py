"""
Unified output generation module for ML-SAPIE pipeline.

Generates comprehensive visualizations and analysis outputs from checkpoint files.
This consolidates all output generation logic into a single module.
"""

import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import pandas as pd
from scipy.stats import linregress
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_distances
import random
from src.ml.similarity_tools import similarity_matrix_chunked
from src.plotting.plots import plot_similarity_heatmap

logger = logging.getLogger(__name__)

# Color palette for models (one color per model)
MODEL_COLORS = {
    'RF': '#1f77b4',      # Blue
    'XGB': '#ff7f0e',     # Orange
    'CB': '#2ca02c',      # Green
    'RANDOM_FOREST': '#1f77b4',
    'XGBOOST': '#ff7f0e',
    'CATBOOST': '#2ca02c',
}

def get_model_color(model_name):
    """Get consistent color for a model across all plots."""
    model_upper = model_name.upper()
    for key, color in MODEL_COLORS.items():
        if key in model_upper:
            return color
    return '#1f77b4'

def generate_feature_correlation_similarity(feature_vectors, feature_names, output_dir, predictor_total=None):
    """
    Generate feature similarity heatmap based on correlations of top features.
    Shows which top features are similar to each other.
    """
    try:
        logger.info("  Generating feature correlation similarity heatmap...")
        
        similarity_dir = output_dir / "similarity_heatmaps"
        similarity_dir.mkdir(parents=True, exist_ok=True)
        
        # Get top features from models
        selected_features = set()
        
        if predictor_total and hasattr(predictor_total, 'models'):
            for model_name, model in predictor_total.models.items():
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    top_indices = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)[:15]
                    for idx in top_indices:
                        selected_features.add(feature_names[idx])
        
        # If no features found from models, use all features
        if not selected_features:
            logger.warning("  No top features found from models, using first 20 features")
            selected_features = set(feature_names[:20])
        
        # Limit to 25 features
        selected_features = sorted(list(selected_features))[:25]
        
        if len(selected_features) < 2:
            logger.warning("  Not enough selected features for similarity heatmap (<2)")
            return
        
        logger.info(f"  Using {len(selected_features)} top features for similarity heatmap")
        
        # Get indices and compute filtered correlation matrix
        selected_indices = [feature_names.index(f) for f in selected_features]
        selected_vectors = feature_vectors[:, selected_indices]
        
        with np.errstate(invalid='ignore'):
            filtered_correlation = np.corrcoef(selected_vectors, rowvar=False)
        filtered_correlation = np.nan_to_num(filtered_correlation)
        
        # Create DataFrame with selected features
        similarity_df = pd.DataFrame(filtered_correlation, index=selected_features, columns=selected_features)
        
        # Generate heatmap
        fig_size = max(10, len(selected_features) * 0.6)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9), dpi=100)
        
        # Draw heatmap with RdBu palette
        hm = sns.heatmap(
            similarity_df,
            cmap='RdBu_r', vmin=-1.0, vmax=1.0, square=True,
            annot=True, fmt=".2f", annot_kws={"size": 10, "weight": "bold"},
            linewidths=0.5, linecolor='#CCCCCC',
            cbar_kws={'label': 'Correlation Coefficient', 'shrink': 0.8},
            ax=ax
        )
        
        cbar = hm.collections[0].colorbar
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Correlation Coefficient', fontsize=14, fontweight='bold')
        
        ax.set_title("Feature Correlation Similarity (Top Features)", 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=12, fontweight='bold')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        heatmap_path = similarity_dir / "filtered_feature_similarity_heatmap.png"
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"  ✓ Generated feature correlation similarity heatmap")
        
    except Exception as e:
        logger.error(f"  Error generating feature similarity: {e}")
        import traceback
        logger.debug(traceback.format_exc())


def generate_system_similarity_heatmap(feature_vectors, output_dir, ml_config=None, results=None):
    """
    Generate system similarity heatmap using the same method as training stage.
    Calls the original plot_similarity_heatmap function from plots.py.
    """
    try:
        logger.info("  Generating system similarity heatmap...")

        n_total = feature_vectors.shape[0]
        # Use real VASP system names so rows sort by true system ID (matches
        # train-stage heatmap). Fall back to indices only if names aren't available.
        if results is not None and len(results) == n_total:
            system_names = [str(r.get('name', i)) for i, r in enumerate(results)]
        else:
            if results is not None:
                logger.warning(
                    f"  results length ({len(results)}) != feature_vectors rows ({n_total}); "
                    "falling back to integer indices for heatmap ordering."
                )
            system_names = [str(i) for i in range(n_total)]

        # Compute similarity matrix using the same method as training
        logger.info(f"  Computing similarity matrix ({n_total} systems)...")
        similarity_matrix = similarity_matrix_chunked(
            feature_vectors,
            chunk_size=2000,
            metric='cosine'
        )

        # Keep raw cosine similarity in [-1, 1] to match the train-stage heatmap.
        plot_similarity_heatmap(similarity_matrix, system_names, output_dir, ml_config)
        logger.info(f"  ✓ Generated system similarity heatmap")
        
    except Exception as e:
        logger.error(f"  Error generating system similarity: {e}")
        import traceback
        logger.debug(traceback.format_exc())



def generate_all_outputs(output_base_dir=None, ml_config=None):
    """
    Generates all outputs (correlations, feature importance, heatmaps, parity plots, etc.)
    from checkpoint files.
    
    Parameters
    ----------
    output_base_dir : Optional[Path]
        Base output directory. If None, uses current working directory.
    ml_config : Optional
        ML configuration object. If None, creates a default config with standard parameters.
        
    Outputs
    -------
    Creates visualizations and analysis files in outputs/ml_analysis/
    """
    # Create default ml_config if not provided
    if ml_config is None:
        class DefaultMLConfig:
            max_systems_for_plot = 250
        ml_config = DefaultMLConfig()
    
    # ============================================================================
    # PATHS - Find checkpoint files intelligently
    # ============================================================================
    
    possible_checkpoint_dirs = [
        Path("ml_analysis"),
        Path("outputs/ml_analysis"),
    ]
    
    ml_analysis_dir = None
    for checkpoint_dir in possible_checkpoint_dirs:
        if (checkpoint_dir / "features_data.pkl").exists():
            ml_analysis_dir = checkpoint_dir
            logger.info(f"Found checkpoint files in: {checkpoint_dir}")
            break
    
    if ml_analysis_dir is None:
        logger.error(f"Could not find checkpoint files in any of these locations:")
        for d in possible_checkpoint_dirs:
            logger.error(f"  - {d}")
        return False
    
    output_dir = Path("outputs/ml_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("="*80)
    logger.info("UNIFIED VISUALIZATION & ANALYSIS GENERATION")
    logger.info("Generating ALL outputs in one comprehensive run")
    logger.info("="*80)

    # ============================================================================
    # LOAD DATA
    # ============================================================================
    logger.info("\n[STEP 0] Loading checkpoint files...")
    try:
        with open(ml_analysis_dir / "features_data.pkl", "rb") as f:
            features_data = pickle.load(f)
        logger.info("  ✓ Loaded features_data.pkl")
        
        with open(ml_analysis_dir / "processed_data.pkl", "rb") as f:
            processed_data = pickle.load(f)
        logger.info("  ✓ Loaded processed_data.pkl")
        
        with open(ml_analysis_dir / "models" / "trained_ml_models.pkl", "rb") as f:
            models = pickle.load(f)
        logger.info("  ✓ Loaded trained_ml_models.pkl")
    except Exception as e:
        logger.error(f"ERROR loading checkpoint files: {e}")
        return False

    feature_vectors = features_data.get("feature_vectors")
    feature_names = features_data.get("feature_names", [])
    scaler = features_data.get("scaler")
    results = features_data.get("results", [])

    logger.info(f"  ✓ Features: {len(feature_names)}, Samples: {feature_vectors.shape[0]}")

    predictor_total = models.get('predictor_total')
    predictor_ads = models.get('predictor_ads')

    # ============================================================================
    # STEP 1: GENERATE CORRELATION PLOTS
    # ============================================================================
    logger.info("\n[STEP 1] Generating correlation plots...")

    try:
        correlation_output_dir = output_dir / "correlation_plots"
        correlation_output_dir.mkdir(parents=True, exist_ok=True)
        
        with np.errstate(invalid='ignore'):
            correlation_matrix = np.corrcoef(feature_vectors, rowvar=False)
        correlation_matrix = np.nan_to_num(correlation_matrix)
        
        def get_soap_atoms(feature_name):
            """Extract atom pair from SOAP descriptor name."""
            if not feature_name.startswith('soap_'):
                return None
            parts = feature_name.split('_')
            if len(parts) >= 3:
                return f"{parts[1]}_{parts[2]}"
            return None
        
        highly_correlated_pairs = []
        for i in range(correlation_matrix.shape[0]):
            for j in range(i + 1, correlation_matrix.shape[0]):
                corr = correlation_matrix[i, j]
                
                if abs(corr) > 0.7 and abs(corr) < 0.99:
                    feat1_atoms = get_soap_atoms(feature_names[i])
                    feat2_atoms = get_soap_atoms(feature_names[j])
                    
                    if feat1_atoms and feat2_atoms and feat1_atoms == feat2_atoms:
                        continue
                    
                    highly_correlated_pairs.append((i, j, corr))
        
        if not highly_correlated_pairs:
            logger.info("  After filtering, no meaningful correlations found. Lowering threshold...")
            for i in range(correlation_matrix.shape[0]):
                for j in range(i + 1, correlation_matrix.shape[0]):
                    corr = correlation_matrix[i, j]
                    if abs(corr) > 0.5 and abs(corr) < 0.99:
                        feat1_atoms = get_soap_atoms(feature_names[i])
                        feat2_atoms = get_soap_atoms(feature_names[j])
                        if feat1_atoms and feat2_atoms and feat1_atoms == feat2_atoms:
                            continue
                        highly_correlated_pairs.append((i, j, corr))
        
        highly_correlated_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        selected_pairs = highly_correlated_pairs[:100]
        
        logger.info(f"  Found {len(highly_correlated_pairs)} meaningful pairs, generating top 100...")
        
        correlation_matrix_df = pd.DataFrame(correlation_matrix, index=feature_names, columns=feature_names)
        correlation_matrix_df.to_csv(correlation_output_dir / "correlation_matrix_full.csv")
        
        selected_pairs_df = pd.DataFrame([
            {'Feature_1': feature_names[i], 'Feature_2': feature_names[j], 'Correlation': corr, 'R_squared': corr**2}
            for i, j, corr in selected_pairs
        ])
        selected_pairs_df.to_csv(correlation_output_dir / "top_correlations.csv", index=False)
        
        png_count = 0
        for idx, (i, j, corr) in enumerate(selected_pairs, 1):
            try:
                if np.std(feature_vectors[:, i]) < 1e-9 or np.std(feature_vectors[:, j]) < 1e-9:
                    continue
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.scatter(feature_vectors[:, i], feature_vectors[:, j], alpha=0.5, s=10)
                
                slope, intercept, r_value, p_value, std_err = linregress(feature_vectors[:, i], feature_vectors[:, j])
                line = slope * feature_vectors[:, i] + intercept
                ax.plot(feature_vectors[:, i], line, color='red', linestyle='--', label=f'Fit (r={r_value:.3f})')
                
                ax.set_xlabel(feature_names[i], fontsize=12, fontweight='bold')
                ax.set_ylabel(feature_names[j], fontsize=12, fontweight='bold')
                r_squared = corr**2
                ax.set_title(f"Correlation = {corr:.3f} | r² = {r_squared:.3f}", fontsize=13, fontweight='bold')
                ax.legend(fontsize=11, loc='upper left', framealpha=0.9, title=f'r = {r_value:.3f}\n(r² = {r_value**2:.3f})', title_fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.tick_params(labelsize=11)
                
                plot_path = correlation_output_dir / f"{idx:03d}_{feature_names[i]}_vs_{feature_names[j]}.png"
                plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
                plt.close(fig)
                png_count += 1
                
            except Exception as e:
                logger.debug(f"  Skipped plot {idx}: {str(e)[:50]}")
                continue
        
        logger.info(f"  ✓ Generated {png_count} PNG plots + 2 CSV files")
        
    except Exception as e:
        logger.error(f"ERROR generating correlation plots: {e}")

    # ============================================================================
    # STEP 2: GENERATE PARITY PLOTS (PREDICTED VS ACTUAL)
    # ============================================================================
    logger.info("\n[STEP 2] Generating parity plots...")

    try:
        parity_dir = output_dir / "parity_plots"
        parity_dir.mkdir(parents=True, exist_ok=True)
        
        etotal_values = np.array([r.get('total_energies', [(None,)])[0][0] for r in results 
                                   if r.get('total_energies') and r.get('total_energies')[0][0]])
        eads_values = np.array([r.get('adsorption_energies', [(None,)])[0][0] for r in results 
                                 if r.get('adsorption_energies') and r.get('adsorption_energies')[0][0]])
        
        scaler_parity = StandardScaler()
        features_scaled = scaler_parity.fit_transform(feature_vectors)
        
        parity_count = 0
        
        logger.info("  Generating parity plots for Total Energy...")
        if predictor_total and hasattr(predictor_total, 'models') and predictor_total.models:
            for model_name, model in predictor_total.models.items():
                try:
                    y_pred = model.predict(features_scaled)
                    y_true = etotal_values
                    
                    if len(y_true) < 10:
                        continue
                    
                    y_pred_subset = y_pred[:len(y_true)]
                    mae = mean_absolute_error(y_true, y_pred_subset)
                    r2 = r2_score(y_true, y_pred_subset)
                    
                    fig, ax = plt.subplots(figsize=(8, 8))
                    color = get_model_color(model_name)
                    ax.scatter(y_true, y_pred_subset, alpha=0.5, s=20, edgecolors='k', linewidth=0.5, color=color)
                    
                    min_val = min(y_true.min(), y_pred_subset.min())
                    max_val = max(y_true.max(), y_pred_subset.max())
                    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect Prediction')
                    
                    ax.set_xlabel('DFT Total Energy (eV)', fontsize=13, fontweight='bold')
                    ax.set_ylabel('ML-Predicted Total Energy (eV)', fontsize=13, fontweight='bold')
                    ax.set_title(f'Parity Plot: {model_name} (Total Energy)\nR² = {r2:.4f}, MAE = {mae:.4f} eV', 
                               fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.legend(fontsize=12)
                    ax.tick_params(labelsize=11)
                    
                    plot_file = parity_dir / f"parity_etotal_{model_name}.png"
                    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    parity_count += 1
                    
                except Exception as e:
                    logger.debug(f"    Skipped {model_name}: {str(e)[:40]}")
                    continue
        
        logger.info("  Generating parity plots for Adsorbate Energy...")
        if predictor_ads and hasattr(predictor_ads, 'models') and predictor_ads.models:
            for model_name, model in predictor_ads.models.items():
                try:
                    y_pred = model.predict(features_scaled)
                    y_true = eads_values
                    
                    if len(y_true) < 10:
                        continue
                    
                    y_pred_subset = y_pred[:len(y_true)]
                    mae = mean_absolute_error(y_true, y_pred_subset)
                    r2 = r2_score(y_true, y_pred_subset)
                    
                    fig, ax = plt.subplots(figsize=(8, 8))
                    color = get_model_color(model_name)
                    ax.scatter(y_true, y_pred_subset, alpha=0.5, s=20, edgecolors='k', linewidth=0.5, color=color)
                    
                    min_val = min(y_true.min(), y_pred_subset.min())
                    max_val = max(y_true.max(), y_pred_subset.max())
                    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect Prediction')
                    
                    ax.set_xlabel('DFT Adsorption Energy (eV)', fontsize=13, fontweight='bold')
                    ax.set_ylabel('ML-Predicted Adsorption Energy (eV)', fontsize=13, fontweight='bold')
                    ax.set_title(f'Parity Plot: {model_name} (Adsorption Energy)\nR² = {r2:.4f}, MAE = {mae:.4f} eV', 
                               fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.legend(fontsize=12)
                    ax.tick_params(labelsize=11)
                    
                    plot_file = parity_dir / f"parity_eads_{model_name}.png"
                    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    parity_count += 1
                    
                except Exception as e:
                    logger.debug(f"    Skipped {model_name}: {str(e)[:40]}")
                    continue
        
        logger.info(f"  ✓ Generated {parity_count} parity plots")
        
    except Exception as e:
        logger.warning(f"WARNING: Could not generate parity plots: {e}")

    # ============================================================================
    # STEP 3: ENHANCED FEATURE IMPORTANCE PLOTS
    # ============================================================================
    logger.info("\n[STEP 3] Generating enhanced feature importance plots...")

    try:
        fi_dir = output_dir / "feature_importance"
        fi_dir.mkdir(parents=True, exist_ok=True)
        
        explanation = """
═══════════════════════════════════════════════════════════════════════════════
                    HOW TO READ FEATURE IMPORTANCE PLOTS
═══════════════════════════════════════════════════════════════════════════════

WHAT IS FEATURE IMPORTANCE?
──────────────────────────
Feature importance scores indicate which input features (descriptors) have the 
greatest influence on the model's predictions. Higher scores mean the model 
relies more heavily on that feature.

KEY INSIGHTS FROM THESE PLOTS:
─────────────────────────────

1. TOP 20 FEATURES
   • Shown as horizontal bars, ordered by importance
   • Each model has its own characteristic color:
     - BLUE: Random Forest (RF)
     - ORANGE: XGBoost (XGB)
     - GREEN: CatBoost (CB)

2. BAR LENGTH & PERCENTAGE (REAL CONTRIBUTION TO MODEL LEARNING)
   • Longer bar = More important feature
   • Percentage shows the REAL contribution to model learning (out of all 8324 features)
   • Example: 2.5% means this feature contributes 2.5% of total model importance
   • Sum of top 20 tells you if model is robust or overfitted:
      - Sum ~80% = Robust, interpretable model (learns from key physics)
      - Sum ~20% = Fragile model (overfitting to many minor features)

3. INTERPRETING RESULTS
   • HIGH importance in many models → Universally important descriptor
   • HIGH in one model only → Model-specific learned pattern
   • LOW across all models → Feature contributes little to predictions

4. ENERGY PREDICTIONS
   • "Total Energy" plots: Importance for predicting total system energy
   • "Adsorbate Energy" plots: Importance for predicting adsorbate binding energy

5. PRACTICAL USE
   • Focus on features with HIGH importance when analyzing results
   • Features with LOW importance can be removed in future models
   • Compare importance across different models to understand robustness

6. SOAP DESCRIPTORS
   • SOAP features like "soap_O_Au_n7_n0_l2" encode local atomic structure
   • High SOAP importance → Atomic configuration is crucial for energy
   • SOAP descriptors capture:
     * Atomic positions relative to neighbors
     * Element types in local environment
     * Chemical interactions in local region

WHAT TO LOOK FOR:
────────────────
✓ Consistent top features across models (indicates robust features)
✓ SOAP descriptors in top 20 (atomic structure matters)
✓ Few very high-importance features (model learns clear patterns)
✗ Many equally important features (noisy, less interpretable)
✗ Importance concentrated in one model only (may overfit)

NEXT STEPS:
──────────
1. Identify the TOP 5 most important features
2. Understand what these features represent physically
3. Use for hypothesis generation about structure-property relationships
4. Consider feature engineering based on important descriptors

═══════════════════════════════════════════════════════════════════════════════
"""
        
        with open(fi_dir / "HOW_TO_READ_FEATURE_IMPORTANCE.txt", "w") as f:
            f.write(explanation)
        
        fi_count = 0
        
        for predictor_name, predictor in [('Total Energy', predictor_total), ('Adsorption Energy', predictor_ads)]:
            if predictor is None:
                logger.warning(f"  ⚠ {predictor_name} predictor not available")
                continue
            
            feature_importance_dict = predictor.feature_importance
            
            for model_name, importance_values in feature_importance_dict.items():
                if importance_values is None or len(importance_values) == 0:
                    continue
                
                top_n = 20
                top_indices = np.argsort(importance_values)[-top_n:][::-1]
                top_features = [feature_names[i] for i in top_indices]
                top_values = importance_values[top_indices]
                
                fig, ax = plt.subplots(figsize=(12, 10))
                color = get_model_color(model_name)
                
                bars = ax.barh(range(len(top_features)), top_values, 
                              color=color, edgecolor='black', linewidth=1.2, alpha=0.85)
                
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features, fontsize=11)
                ax.set_xlabel('Importance Score', fontsize=14, fontweight='bold')
                ax.set_title(f'{model_name.upper()} - Feature Importance (Top 20)\n{predictor_name}', 
                           fontsize=16, fontweight='bold', pad=20)
                ax.grid(axis='x', alpha=0.3, linestyle='--')
                ax.invert_yaxis()
                ax.tick_params(axis='x', labelsize=11)
                
                # Calculate REAL percentages: each feature's importance / total importance across ALL features
                total_importance = importance_values.sum()
                cumulative = 0
                for i, (bar, val) in enumerate(zip(bars, top_values)):
                    real_pct = (val / total_importance) * 100
                    cumulative += real_pct
                    # Position text inside or near bar to fit within plot
                    text_x = val * 0.95  # Position inside bar
                    ax.text(text_x, i, f' {real_pct:.1f}%', 
                           va='center', ha='right', fontsize=10, fontweight='bold', color='white')
                
                # Bigger legend box in bottom right
                legend_text = f'Model: {model_name}'
                legend_color = color
                ax.text(0.98, 0.05, legend_text, 
                       transform=ax.transAxes, fontsize=13, fontweight='bold',
                       verticalalignment='bottom', horizontalalignment='right',
                       bbox=dict(boxstyle='round,pad=0.7', facecolor=legend_color, alpha=0.4, edgecolor='black', linewidth=2))
                
                # Add right margin to fit content
                plt.subplots_adjust(right=0.95)
                plt.tight_layout()
                filename = fi_dir / f"{model_name.upper()}_importance_{predictor_name.lower().replace(' ', '_')}.png"
                plt.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0.2)
                plt.close(fig)
                fi_count += 1
        
        logger.info(f"  ✓ Generated {fi_count} enhanced feature importance plots with explanations")
        
    except Exception as e:
        logger.error(f"ERROR generating feature importance: {e}")
        import traceback
        logger.error(traceback.format_exc())

    # ============================================================================
    # STEP 4: MODEL COMPARISON HEATMAP
    # ============================================================================
    logger.info("\n[STEP 4] Generating model comparison heatmaps...")

    try:
        comparison_dir = output_dir / "model_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        
        etotal_values = np.array([r.get('total_energies', [(None,)])[0][0] for r in results 
                                   if r.get('total_energies') and r.get('total_energies')[0][0]])
        eads_values = np.array([r.get('adsorption_energies', [(None,)])[0][0] for r in results 
                                 if r.get('adsorption_energies') and r.get('adsorption_energies')[0][0]])
        
        scaler_comp = StandardScaler()
        features_scaled = scaler_comp.fit_transform(feature_vectors)
        
        logger.info("  Generating model comparison for Total Energy...")
        if predictor_total and hasattr(predictor_total, 'models'):
            model_predictions = {}
            for model_name, model in predictor_total.models.items():
                try:
                    y_pred = model.predict(features_scaled)
                    model_predictions[model_name.upper()] = y_pred[:len(etotal_values)]
                except:
                    continue
            
            if len(model_predictions) >= 2:
                models_list = sorted(model_predictions.keys())
                comparison_matrix = np.zeros((len(models_list), len(models_list)))
                
                for i, m1 in enumerate(models_list):
                    for j, m2 in enumerate(models_list):
                        if i == j:
                            # Diagonal is 1 (perfect self-correlation)
                            comparison_matrix[i, j] = 1.0
                        else:
                            # Off-diagonal: correlation between predictions
                            comparison_matrix[i, j] = np.corrcoef(model_predictions[m1], 
                                                                   model_predictions[m2])[0, 1]
                
                fig, ax = plt.subplots(figsize=(9, 8))
                sns.heatmap(comparison_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0.5,
                           xticklabels=models_list, yticklabels=models_list,
                           cbar_kws={'label': 'Correlation', 'shrink': 0.8}, ax=ax, vmin=0, vmax=1, linewidths=1,
                           annot_kws={'size': 12})
                ax.set_title('Model Prediction Similarity: Total Energy\n(Diagonal=Self-correlation, Off-diagonal=Prediction correlation)', 
                           fontsize=15, fontweight='bold', pad=15)
                ax.set_xlabel('Model', fontsize=13, fontweight='bold')
                ax.set_ylabel('Model', fontsize=13, fontweight='bold')
                ax.tick_params(axis='both', labelsize=12)
                cbar = ax.collections[0].colorbar
                cbar.ax.tick_params(labelsize=11)
                cbar.set_label('Correlation', fontsize=12, fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(comparison_dir / "model_comparison_etotal.png", dpi=300, bbox_inches='tight')
                plt.close(fig)
                logger.info("  ✓ Generated model comparison heatmap for Total Energy")
        
        logger.info("  Generating model comparison for Adsorbate Energy...")
        if predictor_ads and hasattr(predictor_ads, 'models'):
            model_predictions = {}
            for model_name, model in predictor_ads.models.items():
                try:
                    y_pred = model.predict(features_scaled)
                    model_predictions[model_name.upper()] = y_pred[:len(eads_values)]
                except:
                    continue
            
            if len(model_predictions) >= 2:
                models_list = sorted(model_predictions.keys())
                comparison_matrix = np.zeros((len(models_list), len(models_list)))
                
                for i, m1 in enumerate(models_list):
                    for j, m2 in enumerate(models_list):
                        if i == j:
                            # Diagonal is 1 (perfect self-correlation)
                            comparison_matrix[i, j] = 1.0
                        else:
                            # Off-diagonal: correlation between predictions
                            comparison_matrix[i, j] = np.corrcoef(model_predictions[m1], 
                                                                   model_predictions[m2])[0, 1]
                
                fig, ax = plt.subplots(figsize=(9, 8))
                sns.heatmap(comparison_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0.5,
                           xticklabels=models_list, yticklabels=models_list,
                           cbar_kws={'label': 'Correlation', 'shrink': 0.8}, ax=ax, vmin=0, vmax=1, linewidths=1,
                           annot_kws={'size': 12})
                ax.set_title('Model Prediction Similarity: Adsorption Energy\n(Diagonal=Self-correlation, Off-diagonal=Prediction correlation)', 
                           fontsize=15, fontweight='bold', pad=15)
                ax.set_xlabel('Model', fontsize=13, fontweight='bold')
                ax.set_ylabel('Model', fontsize=13, fontweight='bold')
                ax.tick_params(axis='both', labelsize=12)
                cbar = ax.collections[0].colorbar
                cbar.ax.tick_params(labelsize=11)
                cbar.set_label('Correlation', fontsize=12, fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(comparison_dir / "model_comparison_eads.png", dpi=300, bbox_inches='tight')
                plt.close(fig)
                logger.info("  ✓ Generated model comparison heatmap for Adsorbate Energy")
        
    except Exception as e:
        logger.warning(f"WARNING: Could not generate model comparison: {e}")

    # ============================================================================
    # STEP 5: FEATURE CORRELATION SIMILARITY HEATMAP & SYSTEM SIMILARITY
    # ============================================================================
    logger.info("\n[STEP 5] Generating similarity heatmaps...")
    
    try:
        generate_feature_correlation_similarity(feature_vectors, feature_names, output_dir, predictor_total)
    except Exception as e:
        logger.error(f"ERROR generating feature similarity: {e}")
        import traceback
        logger.debug(traceback.format_exc())
    
    try:
        generate_system_similarity_heatmap(feature_vectors, output_dir, ml_config, results=results)
    except Exception as e:
        logger.error(f"ERROR generating system similarity: {e}")
        import traceback
        logger.debug(traceback.format_exc())

    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    logger.info("\n" + "="*80)
    logger.info("✅ OUTPUT GENERATION COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    logger.info("\nGenerated files:")
    logger.info("  1. correlation_plots/       → Top 100 feature correlations with scatter plots (r² in legend)")
    logger.info("  2. parity_plots/           → Model predictions vs actual values (DFT reference)")
    logger.info("  3. feature_importance/     → Top 20 important features per model (legend at bottom right)")
    logger.info("  4. model_comparison/       → Model prediction similarity (diagonal=1, off-diagonal=correlation)")
    logger.info("  5. similarity_heatmaps/    → Feature correlation similarity + system similarity heatmap")
    logger.info("\nNote: All outputs saved to outputs/ml_analysis/")
    
    return True
