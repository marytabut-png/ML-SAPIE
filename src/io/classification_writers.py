import logging
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter # For robust energy extraction from lists
import random # For plot_similarity_heatmap random sampling
import matplotlib.pyplot as plt # For plot_similarity_heatmap
import seaborn as sns # For plot_similarity_heatmap
from typing import Dict, Any, List, Optional # Added for type hinting
from ..config import Config, MLConfig # Import Pydantic config models

logger = logging.getLogger(__name__)

def write_classified_systems(classifications_with_scores: Dict[str, Any], overall_similarity_stats: Dict[str, Any], energy_stats: Dict[str, Any], n_systems_total: int, results: List[Dict[str, Any]], output_dir: Path):
    """
    Writes classified systems into detailed text files and a global summary.

    Args:
        classifications_with_scores (dict): Dictionary containing classification results (most_different, most_similar, etc.).
        overall_similarity_stats (dict): Statistics about overall system similarity.
        energy_stats (dict): Statistics about system energies.
        n_systems_total (int): Total number of systems analyzed.
        results (list): List of all processed system results (used for extracting full system info).
        output_dir (Path): Base output directory.
    """
    classified_output_dir = output_dir / "classified_systems"
    classified_output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write Detailed Text Files for each category
    for category, systems_list in classifications_with_scores.items():
        filename = classified_output_dir / f"{category}_systems.txt"
        with open(str(filename), 'w') as f:
            score_type_label = "" # Label for the main score in the file

            # Determine sorting key and score type label
            if category == 'most_different':
                # Sort by similarity_score (which is min_pairwise_similarity) ascending
                systems_with_scores_sorted = sorted(systems_list, key=lambda x: x["similarity_score"])
                score_type_label = "Minimum Pairwise Similarity Score"
            elif category == 'most_similar':
                # Sort by similarity_score (which is max_pairwise_similarity) descending
                systems_with_scores_sorted = sorted(systems_list, key=lambda x: x["similarity_score"], reverse=True)
                score_type_label = "Maximum Pairwise Similarity Score"
            else: # middle_similarity (based on average similarity)
                # Sort by similarity_score (closest to overall mean of avg similarities)
                systems_with_scores_sorted = sorted(systems_list, key=lambda x: np.abs(x["similarity_score"] - overall_similarity_stats["mean"]))
                score_type_label = "Average Similarity Score"


            f.write(f"{category.replace('_', ' ').title()} Systems ({len(systems_with_scores_sorted)} systems)\n")
            f.write("=" * 60 + "\n\n")

            for system_info in systems_with_scores_sorted:
                f.write(f"System: {system_info['system_name']}\n")
                
                # Score Line and Partner Info (if available)
                score_to_display = system_info["similarity_score"] # Now consistently named

                line = f"  {score_type_label}: {score_to_display:.4f}"
                
                # Check for partner_system for most_different and most_similar categories
                if category in ['most_different', 'most_similar'] and "partner_system" in system_info:
                    line += f" (Partner: {system_info['partner_system']})"
                
                f.write(f"{line}\n")
                
                # Physical Details - robustly extract from results
                system_result = next((r for r in results if r['name'] == system_info['system_name']), None)
                if system_result:
                    info = system_result.get('structure_info', {})
                    f.write(f"  Atoms: {info.get('n_atoms', 'N/A')}\n")
                    f.write(f"  Volume: {info.get('volume', 0.0):.2f} A^3\n")
                    
                    # Handle Energies (Robustly extract first value from list of tuples)
                    total_energies_raw = system_result.get('total_energies')
                    if total_energies_raw:
                        try:
                            f.write(f"  Total Energy: {total_energies_raw[0][0]:.3f} eV\n")
                        except (IndexError, TypeError):
                            f.write(f"  Total Energy: {total_energies_raw} eV (raw)\n")
                        
                    adsorption_energies_raw = system_result.get('adsorption_energies')
                    if adsorption_energies_raw:
                        try:
                            f.write(f"  Adsorption Energy: {adsorption_energies_raw[0][0]:.3f} eV\n")
                        except (IndexError, TypeError):
                            f.write(f"  Adsorption Energy: {adsorption_energies_raw} eV (raw)\n")
                    f.write("\n")
                else:
                    f.write("  Full details not found in processed results.\n\n")
        logger.info(f"Classified systems details written to {filename}")

    # 2. Write Global Summary File
    summary_file = classified_output_dir / "classification_summary.txt"
    with open(str(summary_file), 'w') as f:
        f.write("System Classification Summary\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"Total systems analyzed: {n_systems_total}\n\n")
        
        for category, systems_list in classifications_with_scores.items():
            f.write(f"{category.replace('_', ' ').title()} Systems selected: {len(systems_list)}\n")
        f.write("\n")

        f.write("\nOverall Similarity Statistics (Across all systems):\n")
        f.write(f"  Minimum Average Similarity: {overall_similarity_stats['min']:.4f}\n")
        f.write(f"  Maximum Average Similarity: {overall_similarity_stats['max']:.4f}\n")
        f.write(f"  Mean Average Similarity: {overall_similarity_stats['mean']:.4f}\n")
        f.write(f"  Median Average Similarity: {overall_similarity_stats['median']:.4f}\n")
        f.write(f"  Standard Deviation of Average Similarity: {overall_similarity_stats['std']:.4f}\n\n")
        f.write("Note on Similarity Scores (Cosine Similarity):\n")
        f.write("  Cosine similarity ranges from -1 to 1.\n")
        f.write("  - A score of 1 indicates identical feature vectors (most similar).\n")
        f.write("  - A score of 0 indicates orthogonal feature vectors (no correlation).\n")
        f.write("  - A score of -1 indicates diametrically opposed feature vectors (most different).\n")
        f.write("  'Most Different' systems are those with the lowest *minimum pairwise similarity* to any other system.\n")
        f.write("  'Most Similar' systems are those with the highest *maximum pairwise similarity* to any other system.\n")
        f.write("  'Middle Similarity' systems are those closest to the overall mean *average similarity*.\n\n")


        f.write("\nOverall Energy Statistics (for successfully processed systems):\n")
        if "total_energy_min" in energy_stats:
            f.write(f"  Total Energy Range: {energy_stats['total_energy_min']:.3f} to {energy_stats['total_energy_max']:.3f} eV\n")
            f.write(f"  Total Energy Mean: {energy_stats['total_energy_mean']:.3f} eV\n")
        else:
            f.write("  No total energy data available.\n")

        if "adsorption_energy_min" in energy_stats:
            f.write(f"  Adsorption Energy Range: {energy_stats['adsorption_energy_min']:.3f} to {energy_stats['adsorption_energy_max']:.3f} eV\n")
            f.write(f"  Adsorption Energy Mean: {energy_stats['adsorption_energy_mean']:.3f} eV\n")
        else:
            f.write("  No adsorption energy data available.\n")

    logger.info(f"Classification summary written to {summary_file}")


def extract_numeric_key(name_tuple):
    """
    Helper to extract numeric key from system name for sorting.
    Handles 'pk_123' or just '123' or purely string names.
    Arg is a tuple (name, index).
    """
    name = name_tuple[0]
    import re
    # Try to find the last sequence of digits in the string
    numbers = re.findall(r'\d+', str(name))
    if numbers:
        return int(numbers[-1])
    else:
        # Fallback to string sorting if no numbers found
        return str(name)

def plot_similarity_heatmap(similarity_matrix_data: Dict[str, Any], ml_config: MLConfig, output_dir: Path):
    """
    Generate and save similarity heatmap with publication-quality aesthetics.
    """

    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    import numpy as np
    import random

    logger.info("Generating similarity heatmap...")

    similarity_matrix = similarity_matrix_data["matrix"]
    system_names = similarity_matrix_data["names"]

    n_systems = len(system_names)
    max_systems_for_plot = ml_config.max_systems_for_plot

    # --- Sampling ---
    if n_systems > max_systems_for_plot:
        logger.info(f"Sampling {max_systems_for_plot} systems from {n_systems}")

        random_indices = random.sample(range(n_systems), max_systems_for_plot)
        sampled_info = [(system_names[i], i) for i in random_indices]
        sorted_sampled_info = sorted(sampled_info, key=extract_numeric_key)

        indices = [idx for _, idx in sorted_sampled_info]
        sampled_matrix = similarity_matrix[np.ix_(indices, indices)]

        num_systems_plotted = max_systems_for_plot
        filename_suffix = f"{num_systems_plotted}_of_{n_systems}_systems"

    else:
        sorted_info = sorted([(name, i) for i, name in enumerate(system_names)], key=extract_numeric_key)

        indices = [idx for _, idx in sorted_info]
        sampled_matrix = similarity_matrix[np.ix_(indices, indices)]

        num_systems_plotted = n_systems
        filename_suffix = f"{num_systems_plotted}_systems"

    logger.info(f"Plotting heatmap for {num_systems_plotted} systems.")

    # --- Figure size ---
    fig_size = max(8, num_systems_plotted * 0.06)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.95), dpi=600)

    # --- Proper cosine normalization ---
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    # --- Heatmap ---
    heatmap_plot = sns.heatmap(
        sampled_matrix,
        ax=ax,
        cmap="RdBu_r",        # FIXED: correct colormap
        norm=norm,            # FIXED: proper scaling
        xticklabels=False,
        yticklabels=False,
        square=True,
        linewidths=0.0,
        cbar_kws={"label": "Similarity Score", 
                  "shrink": 0.85,
                  "aspect": 25, 
                  "pad": 0.05}
    )

    # --- Colorbar styling ---
    cbar = heatmap_plot.collections[0].colorbar
    cbar.ax.tick_params(labelsize=30, width=2.2, length=5)
    cbar.set_label('Similarity Score', fontsize=36, fontweight='bold', labelpad=15)

    # force tick labels to be readable + bold
    for label in cbar.ax.get_yticklabels():
        label.set_fontsize(30)
        label.set_fontweight("bold")

    # --- Clean axes (thesis style) ---
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_title('')  # remove title (use LaTeX caption instead)

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()

    # --- Save ---
    heatmap_dir = output_dir / "similarity_heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = heatmap_dir / f"system_similarity_heatmap_{filename_suffix}.png"

    plt.savefig(str(heatmap_path), dpi=600, bbox_inches='tight')
    plt.close(fig)

    logger.info(f"Similarity heatmap saved to {heatmap_path}")
