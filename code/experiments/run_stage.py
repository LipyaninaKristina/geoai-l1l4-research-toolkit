#!/usr/bin/env python3
"""Load the original shared runtime and individual stage definitions. No LLM unless stages 3/4 explicitly authorized."""
import argparse, os, runpy, sys
from pathlib import Path
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--stage',type=int,required=True,choices=range(1,6));p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--allow-llm',action='store_true');a=p.parse_args()
if a.stage in (3,4) and not a.allow_llm: p.error('Stages 03–04 may incur GPU costs; pass --allow-llm explicitly.')
if a.input.resolve()==a.output.resolve() or a.output.resolve().is_relative_to(a.input.resolve()):p.error('Output must be separate from inputs.')
if a.work.resolve() in (a.input.resolve(),a.output.resolve()) or a.work.resolve().is_relative_to(a.input.resolve()):p.error('Use a separate work directory.')
os.environ.update(GEOAI_START_STAGE=str(a.stage),GEOAI_END_STAGE=str(a.stage),GEOAI_INPUT_DIR=str(a.input.resolve()),GEOAI_ARTICLE_OUT=str(a.output.resolve()),GEOAI_ARTICLE_WORK=str(a.work.resolve()),GEOAI_SPLIT='test',GEOAI_REPS='3',GEOAI_SMOKE='0')
ns={'__name__':'__main__','__file__':str(here/'00_shared_runtime.py')}
for f in [here/'00_shared_runtime.py',*sorted((here/'stages').glob('*.py'))]:exec(compile(f.read_text(encoding='utf-8'),str(f),'exec'),ns)
ns['run_section'](a.stage,ns[f'stage_{a.stage:02d}'])
