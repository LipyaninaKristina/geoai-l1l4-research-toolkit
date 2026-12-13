#!/usr/bin/env python3
"""Offline verification of package inventory and the included archived checksums."""
import hashlib,json,zipfile,sys
from pathlib import Path
r=Path(__file__).resolve().parent
checks=json.loads((r/'SHA256SUMS.json').read_text())
for n,h in checks.items():
 p=r/n;assert p.is_file(),f'Missing {n}';assert hashlib.sha256(p.read_bytes()).hexdigest()==h,f'Changed {n}'
for p in [*sorted((r/'experiments/frozen_results').glob('*.zip')),r/'data/02_benchmark.zip']:
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None,p
  c=json.loads(z.read('checksums.json'));assert set(c)==set(z.namelist())-{'checksums.json'},p
  for n,h in c.items():assert hashlib.sha256(z.read(n)).hexdigest()==h,(p,n)
print(f'OK: {len(checks)} inventory files; all included experiment ZIP member checksums verified.')
for p in [r/'data/01_data.zip',r/'experiments/frozen_results/06_gis_figures.zip']:
 print(('Present: ' if p.exists() else 'External asset not installed (expected until copied): ')+str(p.relative_to(r)))
