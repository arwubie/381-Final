from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
ROOT=Path(__file__).resolve().parents[1]
os.environ['JUPYTER_PATH']=str(ROOT/'.venv/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.jupyter/runtime')
os.environ['IPYTHONDIR']=str(ROOT/'.jupyter/ipython')
os.environ['MPLCONFIGDIR']='/tmp/merrec_mpl'
path=ROOT/'Customer_Purchase_Behavior.ipynb'
nb=nbformat.read(path,as_version=4)
client=NotebookClient(nb,timeout=600,kernel_name='merrec-project',resources={'metadata':{'path':str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(nb,path)
exporter=HTMLExporter()
exporter.exclude_input_prompt=True
exporter.exclude_output_prompt=True
body,_=exporter.from_notebook_node(nb)
(ROOT/'Customer_Purchase_Behavior.html').write_text(body)
print('Executed and exported',len(nb.cells),'cells')
