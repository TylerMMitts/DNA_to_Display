# Runs the d2d command line from inside the d2d/ folder (where Claude Code works
# on the agents' tasks): python run.py <command> ...
#
# Guarded: on Windows a worker process re-imports this file as __mp_main__, and an unguarded
# run_module would start the whole command again inside every worker.
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    runpy.run_module('d2d', run_name='__main__')
