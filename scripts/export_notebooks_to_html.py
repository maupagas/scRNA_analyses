import os
import glob
import subprocess

# Directory containing your notebooks
notebooks_dir = "/home/maupagas/Documents/Bioinformatics/scRNA-Adipose-Tissue/notebooks"
# Output directory for HTML files
html_dir = f"{notebooks_dir}/html_notebooks"

os.makedirs(html_dir, exist_ok=True)

# Find all notebooks (01 to 06)
notebook_files = sorted(
    glob.glob(os.path.join(notebooks_dir, "[0-9][0-9]_*.ipynb"))
)

for nb in notebook_files:
    output_path = os.path.join(html_dir, os.path.splitext(os.path.basename(nb))[0] + ".html")
    print(f"Exporting {nb} to {output_path}")
    subprocess.run([
        "jupyter", "nbconvert", "--to", "html", nb, "--output", output_path, 
        "--template", "classic"
    ])