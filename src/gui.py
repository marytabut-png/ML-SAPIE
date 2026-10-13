import os
from flask import Flask, render_template, send_from_directory

# Create the Flask application
app = Flask(__name__, template_folder='templates')

# Define the path to the outputs directory
# Use environment variable if provided, otherwise default to root 'outputs'
DEFAULT_OUTPUTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'outputs'))
OUTPUTS_DIR = os.environ.get('ML_SAPIE_OUTPUTS', DEFAULT_OUTPUTS_DIR)

@app.route('/')
def index():
    """
    Renders the main dashboard, scanning the outputs directory
    and classifying files into categories.
    """
    file_categories = {
        'Correlation Plots': [],
        'Similarity Heatmaps': [],
        'Classification Summaries': [],
        'Interactive Visualizations': [],
        'ML Analysis': [],
        'Other': []
    }

    if not os.path.exists(OUTPUTS_DIR):
        return f"Outputs directory not found at {OUTPUTS_DIR}. Please run the analysis first.", 404

    for root, _, files in os.walk(OUTPUTS_DIR):
        for file in files:
            # Ignore hidden files
            if file.startswith('.'):
                continue

            # Get the relative path from the 'outputs' directory
            relative_path = os.path.relpath(os.path.join(root, file), OUTPUTS_DIR)
            
            if 'correlation_plots' in root:
                file_categories['Correlation Plots'].append(relative_path)
            elif 'similarity_heatmaps' in root:
                file_categories['Similarity Heatmaps'].append(relative_path)
            elif 'classified_systems' in root and file.endswith('.txt'):
                file_categories['Classification Summaries'].append(relative_path)
            elif ('interactive_visualizations' in root or 'generated_structures' in root) and (file.endswith('.ipynb') or file.endswith('.html')):
                file_categories['Interactive Visualizations'].append(relative_path)
            elif 'ml_analysis' in root:
                 file_categories['ML Analysis'].append(relative_path)
            else:
                if not any(file in sl for sl in file_categories.values()):
                    file_categories['Other'].append(relative_path)


    return render_template('index.html', categories=file_categories)

@app.route('/outputs/<path:filepath>')
def serve_output_file(filepath):
    """
    Serves a file from the outputs directory.
    """
    return send_from_directory(OUTPUTS_DIR, filepath)

@app.route('/view_report/<path:filepath>')
def view_report(filepath):
    """
    Renders the content of a text-based report.
    """
    file_path = os.path.join(OUTPUTS_DIR, filepath)
    try:
        with open(file_path, 'r') as f:
            content = f.read()
        return render_template('report.html', content=content, filename=filepath)
    except FileNotFoundError:
        return "File not found.", 404


def run():
    """
    Runs the Flask development server.
    """
    app.run(debug=True, port=5001)

if __name__ == '__main__':
    run()