"""Portable local entry point: python run.py [--port 8765] [--headless]."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser=argparse.ArgumentParser(description='Run the local Smart Fireguard simulation')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error('port must be between 1 and 65535')
    root=Path(__file__).resolve().parent
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join(filter(None,[str(root/'src'),env.get('PYTHONPATH')]))
    return subprocess.call([sys.executable,'-m','streamlit','run',str(root/'src/fireguard/ui/streamlit_app.py'),
                            '--server.address=127.0.0.1',f'--server.port={args.port}',
                            f'--server.headless={str(args.headless).lower()}'],cwd=root,env=env)


if __name__=='__main__':
    raise SystemExit(main())
