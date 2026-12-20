"""Execute all lab notebooks in-place."""
import sys, glob, os
import nbformat
from nbclient import NotebookClient

os.chdir(os.path.dirname(os.path.abspath(__file__)))

for path in sorted(glob.glob('lab*/[!_]*.ipynb')):
    print('=' * 60)
    print('Running', path)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name='python3',
                            resources={'metadata': {'path': os.path.dirname(path) or '.'}})
    try:
        client.execute()
        nbformat.write(nb, path)
        print('OK:', path)
    except Exception as e:
        print('FAILED:', path)
        print(str(e)[:3000])
        sys.exit(1)
