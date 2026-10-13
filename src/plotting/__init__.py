"""Plotting module with optimized output generation."""

from .plots import (
    plot_highly_correlated_features,
    plot_parity,
    plot_parity_consolidated,
    plot_feature_importance,
    create_generation_analysis,
    save_output_optimization_index,
)

from .output_optimization import (
    OutputOptimizationConfig,
    create_optimization_summary,
    DEFAULT_OPTIMIZATION_CONFIG,
)

from .output_generation import (
    generate_all_outputs,
)

__all__ = [
    'plot_highly_correlated_features',
    'plot_parity',
    'plot_parity_consolidated',
    'plot_feature_importance',
    'create_generation_analysis',
    'save_output_optimization_index',
    'OutputOptimizationConfig',
    'create_optimization_summary',
    'DEFAULT_OPTIMIZATION_CONFIG',
    'generate_all_outputs',
]
