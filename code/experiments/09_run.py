#!/usr/bin/env python3
"""Run only stage 09; no LLM calls."""
import sys,runpy
from pathlib import Path
if '--stage' in sys.argv: raise SystemExit('This launcher already fixes --stage.')
sys.argv.extend(['--stage','09'])
runpy.run_path(str(Path(__file__).with_name('GeoAI_09_10_CPU_Analysis.py')),run_name='__main__')
