"""Runs all scripts in order."""
import pathlib
import subprocess
import sys

for f in sorted((pathlib.Path(__file__).resolve().parent / 'scripts').glob('[0-9]*.py')):
    print('=====', f.name, flush=True)
    subprocess.run([sys.executable, str(f)], check=True)
