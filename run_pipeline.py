import click
import subprocess
import os
import yaml
from pathlib import Path
import time
import sys
import datetime

def log_status(message):
    """Writes a timestamped status message to pipeline_status.txt and forces disk sync."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("pipeline_status.txt", "a") as f:
        f.write(f"[{timestamp}] {message}\n")
        f.flush()
        os.fsync(f.fileno()) # Force write to disk
    click.echo(f"Status updated: {message}")

@click.group()
@click.option('--aiida-python-path', required=True, help='Path to the AiiDA Python interpreter (e.g., /home/user/envs/aiida/bin/python)')
@click.pass_context
def cli(ctx, aiida_python_path):
    """A master script to run the ML-SAPIE pipeline."""
    ctx.ensure_object(dict)
    ctx.obj['AIIDA_PYTHON_PATH'] = aiida_python_path

@cli.command()
@click.option('--wait', is_flag=True, help="Wait for the AiiDA workflow to finish.")
@click.pass_context
def run_aiida(ctx, wait):
    """Runs the AiiDA combined workflow."""
    log_status("Started: AiiDA Combined Workflow")
    click.echo("Running AiiDA workflow...")
    script_path = Path("aiida") / "combined_workflow_slab.py"
    pk_file = "workflow_pk.txt"
    aiida_python = ctx.obj['AIIDA_PYTHON_PATH']

    try:
        process = subprocess.run(
            [aiida_python, str(script_path), "--non-interactive", "--pk-file", pk_file],
            capture_output=True,
            text=True,
            check=True
        )
        click.echo(process.stdout)
        if process.stderr:
            click.echo(process.stderr)

        pk_path = Path(pk_file)
        if pk_path.exists():
            pk = pk_path.read_text().strip()
            log_status(f"AiiDA Workflow Submitted (PK: {pk})")
            click.echo(f"AiiDA workflow submitted with PK: {pk}.")
            if wait:
                max_wait_seconds = 24 * 3600  # 24-hour hard timeout
                log_status(f"Waiting for AiiDA Workflow (PK: {pk})...")
                click.echo("Waiting for workflow to finish...")
                start_time = time.time()
                while True:
                    elapsed = time.time() - start_time
                    if elapsed > max_wait_seconds:
                        raise click.ClickException(
                            f"AiiDA workflow (PK: {pk}) timed out after "
                            f"{max_wait_seconds // 3600}h. Check with "
                            f"'verdi process status {pk}'."
                        )
                    status_process = subprocess.run(
                        ["verdi", "process", "status", pk],
                        capture_output=True,
                        text=True
                    )
                    if "Finished" in status_process.stdout:
                        show_process = subprocess.run(
                            ["verdi", "process", "show", pk],
                            capture_output=True,
                            text=True
                        )
                        if "most_stable_structure" in show_process.stdout:
                            click.echo("Workflow finished successfully and output is available.")
                            break
                        else:
                            click.echo("Workflow finished, but output not yet available. Waiting...")
                    elif "Excepted" in status_process.stdout or "Killed" in status_process.stdout:
                        click.echo(click.style("Workflow failed.", fg='red'))
                        raise click.Abort()
                    time.sleep(10)
            else:
                click.echo(f"You can monitor its progress with 'verdi process watch {pk}'.")

        else:
            click.echo(click.style(f"Error: PK file '{pk_file}' not found after running the AiiDA workflow.", fg='red'))
            raise click.Abort()

    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"Error running AiiDA workflow script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: The script '{script_path}' or the python interpreter '{aiida_python}' was not found.", fg='red'))
        raise click.Abort()

@cli.command()
@click.option('--supercell', required=True, type=(str, str, str), help='Supercell size, e.g., "2 2 1"')
@click.pass_context
def create_supercell(ctx, supercell):
    """Creates a supercell from the AiiDA workflow output."""
    log_status(f"Started: Create Supercell {supercell}")
    click.echo(f"Creating supercell of size {supercell}...")
    script_path = Path("aiida") / "create_supercell.py"
    pk_file = "workflow_pk.txt"
    aiida_python = ctx.obj['AIIDA_PYTHON_PATH']

    supercell_str = [str(x) for x in supercell]

    try:
        process = subprocess.run(
            [
                aiida_python, str(script_path),
                "--pk-file", pk_file,
                "--supercell", supercell_str[0], supercell_str[1], supercell_str[2]
            ],
            capture_output=True,
            text=True,
            check=True
        )
        click.echo(process.stdout)
        if process.stderr:
            click.echo(click.style(process.stderr, fg='yellow'))
            click.echo(process.stderr)
        if not process.stdout and not process.stderr:
            click.echo(click.style("Warning: The 'create_supercell.py' script ran successfully but produced no output.", fg='yellow'))
            click.echo(click.style("This is unexpected and might indicate a problem. Continuing, but the next steps might fail.", fg='yellow'))
        log_status("Completed: Create Supercell")
        click.echo(f"Supercell created.")
    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"Error running create_supercell script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: The script '{script_path}' or the python interpreter '{aiida_python}' was not found.", fg='red'))
        raise click.Abort()


@cli.command()
@click.pass_context
def relax_slab(ctx):
    """Relaxes the clean slab supercell to get an accurate energy reference."""
    log_status("Started: Relax Clean Slab")
    click.echo("Relaxing clean slab supercell...")
    script_path = Path("aiida") / "relax_clean_slab.py"
    aiida_python = ctx.obj['AIIDA_PYTHON_PATH']

    try:
        process = subprocess.run(
            [aiida_python, str(script_path)],
            capture_output=True,
            text=True,
            check=True
        )
        click.echo(process.stdout)
        if process.stderr:
            click.echo(process.stderr)
        log_status("Completed: Relax Clean Slab")
        click.echo("Clean slab relaxed and energy updated.")

    except subprocess.CalledProcessError as e:
        log_status("Error: Relax Clean Slab Failed")
        click.echo(click.style(f"Error running relax_slab script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: The script '{script_path}' or the python interpreter '{aiida_python}' was not found.", fg='red'))
        raise click.Abort()

@cli.command()
@click.option('--config', help='Path to a custom input.yaml configuration file.')
@click.pass_context
def build_db(ctx, config):
    """Builds the database using ML-SAPIE."""
    log_status("Started: Build Database")
    click.echo("Building the database with ML-SAPIE...")

    input_yaml_path = Path(config) if config else Path("src") / "input.yaml"
    modified_yaml_path = Path("src") / "input_modified.yaml"

    # Default fallback surface from previous steps
    default_surface_file = Path("aiida") / "ps-teros_opt_slab.vasp"

    with open(input_yaml_path, 'r') as f:
        config_data = yaml.safe_load(f)

    # Extract surface file path from configuration
    yaml_surface_file = config_data.get('database_generator', {}).get('surface_file', '')
    yaml_surface_path = Path(yaml_surface_file) if yaml_surface_file else None

    # Logic to determine which surface file to use:
    # PRIORITY 1: Check for the relaxed slab from the previous pipeline step.
    # If it exists, we MUST use it to ensure consistency in the full run.
    if default_surface_file.exists():
        click.echo(f"Found relaxed slab from pipeline: {default_surface_file}")
        config_data['database_generator']['surface_file'] = str(default_surface_file.resolve())
        # FORCE surface_type to 'slab' because we are using the relaxed slab output
        click.echo("Forcing 'surface_type' to 'slab' and using the relaxed slab.")
        config_data['database_generator']['surface_type'] = 'slab'

    # PRIORITY 2: Fallback to the file specified in the YAML configuration.
    elif yaml_surface_path and yaml_surface_path.exists():
        click.echo(f"Relaxed slab not found. Using surface file from configuration: {yaml_surface_path}")
        # No change needed to config_data['database_generator']['surface_file']
        # No change to surface_type (respect user config)

    else:
        click.echo(click.style(f"Error: Surface file not found.\n"
                               f"  - Configured: {yaml_surface_file if yaml_surface_file else 'Not specified'} (Missing)\n"
                               f"  - Default: {default_surface_file} (Missing)\n"
                               f"Please ensure your input.yaml points to a valid file or run 'create-supercell' first.", fg='red'))
        raise click.Abort()

    # Temporarily set io.base_directory to current directory to satisfy pydantic validation for build-db
    config_data['io']['base_directory'] = "."

    # Inject calculated slab energy if available
    energy_file = Path("slab_energy.txt")
    if energy_file.exists():
        try:
            scaled_energy = float(energy_file.read_text().strip())
            if 'physics' not in config_data: config_data['physics'] = {}
            if 'energetic_references' not in config_data['physics']: config_data['physics']['energetic_references'] = {}
            config_data['physics']['energetic_references']['surface_gas_phase_energy'] = scaled_energy
            click.echo(f"Using calculated surface energy: {scaled_energy:.6f} eV")
        except ValueError:
            click.echo(click.style("Warning: Could not read slab_energy.txt", fg='yellow'))

    with open(modified_yaml_path, 'w') as f:
        yaml.dump(config_data, f)

    db_path_file = "db_path.txt"
    db_output_dir = Path(config_data['database_generator']['output_database_directory'])
    db_output_dir.mkdir(parents=True, exist_ok=True) # Create the directory and parents

    with open(db_path_file, 'w') as f:
        f.write(str(db_output_dir))

    try:
        env = os.environ.copy()
        env['PYTHONPATH'] = '.' + os.pathsep + env.get('PYTHONPATH', '')

        process = subprocess.run(
            [
                "python", "-m", "src.main",
                str(modified_yaml_path),
                "build-db"
            ],
            capture_output=True,
            text=True,
            check=True,
            env=env
        )
        click.echo(process.stdout)
        if process.stderr:
            click.echo(process.stderr)
        log_status("Completed: Build Database")
        click.echo(f"Database build process completed.")
    except subprocess.CalledProcessError as e:
        log_status("Error: Build Database Failed")
        click.echo(click.style(f"Error running build-db script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: Could not find the 'python' interpreter. Make sure it is in your PATH.", fg='red'))
        raise click.Abort()
    finally:
        # Clean up the modified yaml file
        if modified_yaml_path.exists():
            modified_yaml_path.unlink()

def run_ml_sapie_command(command: str, config_path: str = None, full_run: bool = False):
    """Helper function to run ML-SAPIE commands."""
    log_status(f"Started: ML-SAPIE Step '{command}'")
    click.echo(f"Running the {command} step of ML-SAPIE...")

    input_yaml_path = Path("src") / "input.yaml"
    modified_yaml_path = None

    try:
        env = os.environ.copy()
        env['PYTHONPATH'] = '.' + os.pathsep + env.get('PYTHONPATH', '')

        cmd = ["python", "-m", "src.main"]

        if command == "process":
            modified_yaml_path = Path("src") / "input_modified_process.yaml"
            with open(input_yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            # Only redirect base_directory to dft_results/ when called from
            # full_run (DFT was just exported there). For ml-run / standalone
            # process the user's input.yaml base_directory is used as-is.
            if full_run:
                config['io']['base_directory'] = "dft_results/"
            with open(modified_yaml_path, 'w') as f:
                yaml.dump(config, f)
            cmd.append(str(modified_yaml_path))
        elif command == "outputs":
            # outputs command also needs a config file
            config_file = Path(config_path) if config_path else input_yaml_path
            cmd.append(str(config_file))
        else:
            cmd.append(str(input_yaml_path))

        cmd.append(command)

        process = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            env=env
        )
        click.echo(process.stdout)
        if process.stderr:
            click.echo(process.stderr)
        click.echo(f"'{command}' step completed.")
    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"Error running {command} script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: Could not find the 'python' interpreter. Make sure it is in your PATH.", fg='red'))
        raise click.Abort()
    finally:
        if modified_yaml_path and modified_yaml_path.exists():
            modified_yaml_path.unlink()

@cli.command()
@click.option('--wait', is_flag=True, help="Wait for the DFT optimization workflow to finish.")
@click.pass_context
@click.option('--config', help='Path to a custom input.yaml configuration file.')
def run_dft(ctx, wait, config):
    """Runs the VASP DFT optimizations on the generated database."""
    log_status("Started: Run DFT Optimizations")
    click.echo("Running VASP DFT optimizations...")

    db_path_file = "db_path.txt"
    if not Path(db_path_file).exists():
        click.echo(click.style(f"Error: Database path file '{db_path_file}' not found. Please run the 'build-db' command first.", fg='red'))
        raise click.Abort()

    with open(db_path_file, 'r') as f:
        structures_folder = f.read().strip()

    input_yaml_path = Path(config) if config else Path("src") / "input.yaml"
    aiida_python = ctx.obj['AIIDA_PYTHON_PATH']
    script_path = Path("aiida") / "run_dft_optimizations.py"
    dft_pk_file = "dft_workflow_pk.txt"

    try:
        process = subprocess.run(
            [
                aiida_python, str(script_path),
                "--structures-folder", structures_folder,
                "--parameters-file", str(input_yaml_path)
            ],
            check=True
        )

        # Read PK directly from file written by run_dft_optimizations.py
        pk_file = Path("dft_workflow_pk.txt")

        if not pk_file.exists():
            click.echo(click.style("DFT workflow PK file not found.", fg='red'))
            raise click.Abort()

        pk = int(pk_file.read_text().strip())
        click.echo(f"DFT optimization workflow PK: {pk}.")

    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"Error running run-dft script: {e}", fg='red'))
        if e.stdout:
            click.echo(f"Stdout: {e.stdout}")
        if e.stderr:
            click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()
    except FileNotFoundError:
        click.echo(click.style(f"Error: The script '{script_path}' or the python interpreter '{aiida_python}' was not found.", fg='red'))
        raise click.Abort()

@cli.command(name="export-dft")
@click.pass_context
@click.option('--wf-pk', required=True, help='WorkGraph PK of the DFT workflow.')
def export_dft(ctx, wf_pk):
    """Exports the results of the DFT optimization workflow."""
    click.echo("Exporting DFT optimization results...")
    aiida_python = ctx.obj['AIIDA_PYTHON_PATH']
    script_path = Path("aiida") / "export_dft_results.py"
    output_dir = "dft_results"

    try:
        process = subprocess.run(
            [
                aiida_python,
                str(script_path),
                "--wf-pk", str(wf_pk),
                "--output-dir", output_dir
            ],
            capture_output=True,
            text=True,
            check=True
        )

        click.echo(process.stdout)
        if process.stderr:
            click.echo(process.stderr)

        click.echo(f"DFT results exported to '{output_dir}'.")

    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"Error running export-dft script: {e}", fg='red'))
        click.echo(f"Stdout: {e.stdout}")
        click.echo(f"Stderr: {e.stderr}")
        raise click.Abort()

@cli.command()
def process():
    """Runs the process step of ML-SAPIE."""
    run_ml_sapie_command("process")

@cli.command()
def train():
    """Runs the train step of ML-SAPIE."""
    run_ml_sapie_command("train")

@cli.command()
def generate():
    """Runs the generate step of ML-SAPIE."""
    run_ml_sapie_command("generate")

@cli.command()
@click.option('--config', help='Path to a custom input.yaml configuration file.')
def outputs(config):
    """Generates visualizations and analysis outputs from checkpoints."""
    log_status("Started: Output Generation")
    run_ml_sapie_command("outputs", config_path=config)
    log_status("Completed: Output Generation")
    click.echo("Output generation finished.")

@cli.command()
@click.option('--supercell', required=True, type=(str, str, str), help='Supercell size, e.g., "2 2 1"')
@click.option('--config', help='Path to a custom input.yaml configuration file.')
@click.pass_context
def full_run(ctx, supercell, config):
    """Runs the full pipeline."""
    log_status("Started: Full Pipeline")
    click.echo("Starting the full pipeline...")
    # This will call the other subcommands in sequence.
    ctx.invoke(run_aiida, wait=True)
    ctx.invoke(create_supercell, supercell=supercell)
    ctx.invoke(relax_slab)
    ctx.invoke(build_db, config=config)

    ctx.invoke(run_dft, wait=True, config=config)

    dft_pk_file = Path("dft_workflow_pk.txt")
    if not dft_pk_file.exists():
        click.echo(click.style("DFT workflow PK file not found. Skipping export.", fg="red"))
        raise click.Abort()

    wf_pk = int(dft_pk_file.read_text().strip())
    ctx.invoke(export_dft, wf_pk=wf_pk)

    # --- Custom process step for full_run ---
    log_status("Started: ML-SAPIE ML stages (process/train/generate)")
    click.echo("Running the process step of ML-SAPIE (full_run mode)...")

    input_yaml_path = Path("src") / "input.yaml"
    modified_yaml_path = Path("src") / "input_modified_fullrun_process.yaml"

    with open(input_yaml_path, 'r') as f:
        config_data = yaml.safe_load(f)

    # Remove database_generator block completely
    config_data.pop('database_generator', None)

    # Force base_directory to DFT results
    config_data['io']['base_directory'] = "dft_results/"

    with open(modified_yaml_path, 'w') as f:
        yaml.dump(config_data, f)

    env = os.environ.copy()
    env['PYTHONPATH'] = '.' + os.pathsep + env.get('PYTHONPATH', '')

    for stage in ["process", "train", "generate", "outputs"]:
        log_status(f"Started: ML-SAPIE Step '{stage}'")
        click.echo(f"Running ML-SAPIE step: {stage}")

        run = subprocess.run(
            ["python", "-m", "src.main", str(modified_yaml_path), stage],
            capture_output=True,
            text=True,
            check=True,
            env=env
        )

        click.echo(run.stdout)
        if run.stderr:
            click.echo(run.stderr)


    log_status("Completed: Full Pipeline")
    click.echo("Full pipeline finished.")

@cli.command()
@click.option('--config', help='Path to a custom input.yaml configuration file.')
@click.pass_context
def ml_run(ctx, config):
    """Runs the ML-only pipeline (Process -> Train -> Generate)."""
    log_status("Started: ML-Only Pipeline")
    click.echo("Starting the ML-only pipeline...")
    ctx.invoke(process)
    ctx.invoke(train)
    ctx.invoke(generate)
    log_status("Completed: ML-Only Pipeline")
    click.echo("ML pipeline finished.")

if __name__ == '__main__':
    cli()
