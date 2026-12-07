"""Execute the new notebook and export a standalone readable HTML."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
ROOT=Path(__file__).resolve().parents[1]
os.environ['JUPYTER_PATH']=str(ROOT/'.venv/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/cs381-jupyter/runtime'
os.environ['IPYTHONDIR']='/tmp/cs381-jupyter/ipython'
os.environ['MPLCONFIGDIR']='/tmp/cs381-mpl'
path=ROOT/'CS381_Explainable_Customer_Purchase_Behavior.ipynb'
n=nbformat.read(path,as_version=4)
def progress(cell,cell_index,**kwargs):
    print(f'Executing cell {cell_index}: {cell.source[:65].replace(chr(10), " ")}',flush=True)
client=NotebookClient(n,timeout=900,kernel_name='merrec-project',resources={'metadata':{'path':str(ROOT)}},on_cell_start=progress)
try:
    client.execute()
finally:
    nbformat.write(n,path)
exporter=HTMLExporter()
exporter.exclude_input=True
exporter.exclude_input_prompt=True
exporter.exclude_output_prompt=True
html,_=exporter.from_notebook_node(n)
path.with_suffix('.html').write_text(html)
print('Executed and exported',len(n.cells),'cells',flush=True)
