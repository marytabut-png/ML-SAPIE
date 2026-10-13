# ml_sapie/src/plotting/plot_styles.py
"""
Centralized plot styling and theme configuration for ML-SAPIE.

Provides consistent, professional styling across all visualizations using
seaborn and matplotlib with configurable color palettes and themes.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from typing import Dict, List, Optional, Tuple

# Color palettes
PALETTES = {
    'primary': 'RdBu',           # Recommended: Red-Blue diverging
    'sequential': 'YlOrRd',      # Yellow-Orange-Red for sequential
    'categorical': 'husl',       # Colorblind-friendly categorical
    'heatmap': 'Blues_r',        # Blue→white (white at similarity = 1)
    'importance': 'viridis',     # Green-Purple for feature importance
    'categorical_cb': 'Set2',    # Colorblind-safe categorical
}

# Style configuration
STYLE_CONFIG = {
    'style': 'whitegrid',        # whitegrid, darkgrid, white, dark, ticks
    'palette': PALETTES['primary'],
    'font_scale': 1.1,
    'color_codes': True,
}

# Figure defaults
FIGURE_DEFAULTS = {
    'figsize_small': (8, 6),
    'figsize_medium': (12, 8),
    'figsize_large': (16, 10),
    'figsize_heatmap': (12, 8),
    'dpi': 150,
    'bbox_inches': 'tight',
}

# Color constants for specific uses
COLORS = {
    'model_rf': '#1f77b4',       # Blue for RandomForest
    'model_xgb': '#ff7f0e',      # Orange for XGBoost
    'model_cb': '#2ca02c',       # Green for CatBoost
    'ensemble': '#9467bd',       # Purple for Ensemble
    'error': '#d62728',          # Red for errors
    'success': '#2ca02c',        # Green for success
    'warning': '#ff7f0e',        # Orange for warnings
    'info': '#1f77b4',           # Blue for info
}


def apply_ml_sapie_style(font_scale: float = 1.1) -> None:
    """
    Apply ML-SAPIE default styling to all matplotlib figures.
    
    Parameters:
    -----------
    font_scale : float
        Scale factor for font sizes (default: 1.1)
    """
    sns.set_style(STYLE_CONFIG['style'])
    sns.set_palette(STYLE_CONFIG['palette'])
    sns.set_context("notebook", font_scale=font_scale, rc={"lines.linewidth": 2})
    
    # Additional matplotlib configurations
    mpl.rcParams['figure.facecolor'] = 'white'
    mpl.rcParams['axes.facecolor'] = 'white'
    mpl.rcParams['axes.edgecolor'] = '#CCCCCC'
    mpl.rcParams['grid.color'] = '#E0E0E0'
    mpl.rcParams['grid.linewidth'] = 0.8
    mpl.rcParams['lines.linewidth'] = 2
    mpl.rcParams['patch.edgecolor'] = 'white'
    mpl.rcParams['legend.frameon'] = True
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['legend.shadow'] = True


def get_model_color(model_name: str) -> str:
    """
    Get color for a specific model.
    
    Parameters:
    -----------
    model_name : str
        Model identifier ('rf', 'xgb', 'cb', 'ensemble')
    
    Returns:
    --------
    str
        Hex color code for the model
    """
    model_colors = {
        'rf': COLORS['model_rf'],
        'xgb': COLORS['model_xgb'],
        'cb': COLORS['model_cb'],
        'ensemble': COLORS['ensemble'],
    }
    return model_colors.get(model_name.lower(), COLORS['info'])


def get_palette(palette_type: str = 'primary', n_colors: Optional[int] = None) -> any:
    """
    Get a seaborn color palette.
    
    Parameters:
    -----------
    palette_type : str
        Type of palette ('primary', 'sequential', 'categorical', 'heatmap', 'importance')
    n_colors : int, optional
        Number of colors to return (for categorical palettes)
    
    Returns:
    --------
    Color palette (list or string)
    """
    palette = PALETTES.get(palette_type, PALETTES['primary'])
    if n_colors and palette_type == 'categorical':
        return sns.color_palette(palette, n_colors=n_colors)
    return palette


def create_formatted_figure(figsize: Tuple[int, int] = FIGURE_DEFAULTS['figsize_medium'],
                            title: str = '',
                            xlabel: str = '',
                            ylabel: str = '') -> Tuple[any, any]:
    """
    Create a formatted figure with default ML-SAPIE styling.
    
    Parameters:
    -----------
    figsize : tuple
        Figure size (width, height) in inches
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """
    apply_ml_sapie_style()
    
    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DEFAULTS['dpi'])
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    
    return fig, ax


def format_parity_plot(ax: any, title: str = '', target_name: str = 'Energy') -> None:
    """
    Apply standard formatting to parity plots.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        Axes object to format
    title : str
        Plot title
    target_name : str
        Name of target variable (e.g., 'Total Energy')
    """
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel(f'True {target_name} (eV)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Predicted {target_name} (eV)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=10, loc='best', frameon=True, shadow=True)


def format_heatmap(ax: any, title: str = '', cbar_label: str = 'Value',
                   annot: bool = False, fmt: str = '.2f') -> None:
    """
    Apply standard formatting to heatmap plots.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        Axes object (from seaborn heatmap)
    title : str
        Plot title
    cbar_label : str
        Color bar label
    annot : bool
        Whether annotations are present
    fmt : str
        Format string for annotations
    """
    # Rotate labels for readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    
    # Format colorbar
    cbar = ax.collections[0].colorbar
    if cbar:
        cbar.set_label(cbar_label, fontsize=11, fontweight='bold')


def format_bar_plot(ax: any, title: str = '', xlabel: str = '', ylabel: str = '',
                    rotate_labels: bool = True) -> None:
    """
    Apply standard formatting to bar plots.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        Axes object to format
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    rotate_labels : bool
        Whether to rotate x-axis labels
    """
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold') if xlabel else None
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold') if ylabel else None
    
    if rotate_labels:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)


def format_scatter_plot(ax: any, title: str = '', xlabel: str = '', ylabel: str = '') -> None:
    """
    Apply standard formatting to scatter plots.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        Axes object to format
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    """
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=10, loc='best', frameon=True, shadow=True)


def save_figure(fig: any, output_path: str, dpi: int = FIGURE_DEFAULTS['dpi'],
                bbox_inches: str = FIGURE_DEFAULTS['bbox_inches']) -> None:
    """
    Save a figure with consistent settings.
    
    Parameters:
    -----------
    fig : matplotlib.figure.Figure
        Figure object to save
    output_path : str
        Path where to save the figure
    dpi : int
        Resolution in dots per inch
    bbox_inches : str
        Bounding box setting ('tight', 'standard', etc.)
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches=bbox_inches, facecolor='white')
    plt.close(fig)


# Model comparison color mapping
MODEL_COLORS = {
    'rf': COLORS['model_rf'],
    'xgb': COLORS['model_xgb'],
    'cb': COLORS['model_cb'],
    'ensemble': COLORS['ensemble'],
}

# Status colors for performance indicators
STATUS_COLORS = {
    'excellent': '#2ca02c',      # Green
    'good': '#1f77b4',           # Blue
    'acceptable': '#ff7f0e',     # Orange
    'poor': '#d62728',           # Red
}


def get_performance_color(r2_score: float) -> str:
    """
    Get color based on R² performance score.
    
    Parameters:
    -----------
    r2_score : float
        R² score (0-1)
    
    Returns:
    --------
    str
        Hex color code
    """
    if r2_score >= 0.95:
        return STATUS_COLORS['excellent']
    elif r2_score >= 0.85:
        return STATUS_COLORS['good']
    elif r2_score >= 0.70:
        return STATUS_COLORS['acceptable']
    else:
        return STATUS_COLORS['poor']
