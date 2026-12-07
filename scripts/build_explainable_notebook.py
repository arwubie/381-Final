"""Build the research notebook from its cell-delimited source (clears outputs)."""
from pathlib import Path
import re
import nbformat
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'scripts/explainable_notebook_source.py').read_text()
sections=re.split(r'^# %%([^\n]*)\n', text, flags=re.MULTILINE)
cells=[]
for kind,source in zip(sections[1::2],sections[2::2]):
    if '[markdown]' in kind:
        source='\n'.join(line[2:] if line.startswith('# ') else '' for line in source.strip().splitlines())
        cell=nbformat.v4.new_markdown_cell(source)
    else:
        cell=nbformat.v4.new_code_cell(source.strip())
        if '[definitions]' in kind: cell.metadata['tags']=['definitions']
    cells.append(cell)
n=nbformat.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python (merrec-project)','language':'python','name':'merrec-project'},
    'language_info':{'name':'python'}})
nbformat.write(n,ROOT/'CS381_Explainable_Customer_Purchase_Behavior.ipynb')
print('Built',len(cells),'cells; run execute_explainable_notebook.py to regenerate results.')
