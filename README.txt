FINAL DELIVERABLE
Customer_Purchase_Behavior.ipynb

The notebook contains the complete report, all preprocessing and model code,
embedded charts, model evaluation, recommendations, limitations, references,
and concise answers to the four research questions. It uses actual MerRec data.
Customer_Purchase_Behavior.html is an optional browser-readable copy.

OPENING AND RERUNNING
Open the .ipynb file in Jupyter or VS Code and choose a Python environment with
requirements.txt installed. Keep data/ alongside the notebook. Run All Cells.
The notebook is self-contained in code; it does not import scripts/ helpers.
The local .venv environment has already been prepared on this computer.

To create an environment on another machine:
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m ipykernel install --prefix .venv --name merrec-project
Select that environment/kernel in your editor. requirements-lock.txt records the
exact packages used for this execution; requirements.txt is the portable list.

DATA
The three downloaded Parquet shards occupy about 197 MB. data/manifest.json
pins URLs, revision, seed, and checksums. Run scripts/download_data.py or the
notebook's optional download cell if the raw files are missing.
data/sessions.parquet is a derived session table, not additional original data.
Do not submit .venv or .jupyter as part of a class hand-in. Submit the notebook;
include data/ and requirements.txt if reproducible local execution is required.
The notebook's charts and outputs remain readable without the original data.

SHARING ON GITHUB
Commit the executed notebook, scripts/, requirements files, README.txt,
.gitignore, data/manifest.json, data/dataset_metadata.json, and the dataset card.
The HTML preview is optional. Keep notebook outputs so readers can see results.
The .gitignore excludes raw downloads, derived Parquet files, outputs/,
environments, caches, and local credentials. Do not ignore the entire data/
folder: its small metadata files are required to reproduce the sample.

From a fresh clone, install requirements, then run from the project directory:
  .venv/bin/python scripts/download_data.py
  .venv/bin/python scripts/prepare_data.py
Alternatively, Run All Cells in the notebook; it downloads missing raw files,
verifies checksums, rebuilds data/sessions.parquet, and regenerates outputs/.
The original raw shards are downloaded again, not generated from scratch;
this requires internet access and continued availability of the pinned source.

SUPPORTING FILES
scripts/prepare_data.py        preprocessing and session aggregation
scripts/analysis.py            exploratory analysis, classifiers, clustering
scripts/temporal_evaluation.py  separate July/August -> September check
scripts/holiday_analysis.py     pooled regular-day comparisons and readable factors
scripts/validate.py             targeted leakage/window tests
scripts/build_notebook.py       assembles inline code and report notebook
scripts/execute_notebook.py     executes notebook and exports HTML
outputs/                       audit tables, predictions, metrics, plot PNGs

SCOPE
One seeded shard per month; results are sample-specific observational findings.
The prediction target is a later recorded purchase in the same session after
a purchase-free five-minute window. The temporal analysis estimates session
purchase rates conditional on observed early traffic, not total future sales.

SOURCE AND LICENSE
https://huggingface.co/datasets/mercari-us/merrec
CC BY-NC 4.0; educational, noncommercial use with attribution.
