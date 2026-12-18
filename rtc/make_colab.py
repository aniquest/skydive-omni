"""Build one cell for execution in the GPU notebook's existing global namespace."""
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
target=Path(sys.argv[1]) if len(sys.argv)>1 else Path('dive_colab.py')
bootstrap="""import sys, subprocess, importlib.util
if not importlib.util.find_spec('aiortc'):
    subprocess.run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check','aiortc>=1.13,<2','pillow'],check=True)
"""
code=bootstrap+'\n'+(root/'backend.py').read_text()+'\n'+(root/'colab.py').read_text()
compile(code,str(target),'exec')
target.write_text(code)
