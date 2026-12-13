#!/usr/bin/env python3
"""Verify frozen package bytes; optionally restore only provably changed line endings."""
import argparse, hashlib, json, zipfile
from pathlib import Path

a = argparse.ArgumentParser()
a.add_argument('--restore-line-endings', action='store_true', help='Restore only text bytes that exactly match a known SHA-256 after line-ending conversion.')
args = a.parse_args()
r = Path(__file__).resolve().parent
checks = json.loads((r/'SHA256SUMS.json').read_text(encoding='utf-8'))
text_suffixes = {'.md','.txt','.csv','.json','.py','.ipynb','.drawio','.svg','.cff','.yml','.yaml','.bib','.xml'}
sha = lambda b: hashlib.sha256(b).hexdigest()
repairs, issues = [], []
for n,h in checks.items():
    p = r/n
    if not p.is_file():
        issues.append(f'Missing: {n}'); continue
    b = p.read_bytes()
    if sha(b) == h: continue
    if p.suffix.lower() in text_suffixes or p.name in {'.gitignore','.gitattributes','LICENSE'}:
        lf=b.replace(b'\r\n',b'\n')
        candidates=[lf,lf.replace(b'\n',b'\r\n')]
        exact=next((x for x in candidates if sha(x)==h),None)
        if exact is not None:
            repairs.append((p,exact)); continue
    issues.append(f'Unexpected byte change: {n}')
if issues:
    raise SystemExit('Verification failed; no files changed.\n'+'\n'.join(issues))
if repairs and not args.restore_line_endings:
    raise SystemExit(f'{len(repairs)} line-ending differences. No files changed. Run python verify_package.py --restore-line-endings to restore exact known bytes.')
for p,b in repairs:
    p.write_bytes(b)
for n,h in checks.items():
    assert sha((r/n).read_bytes())==h,n
for p in [*sorted((r/'experiments/frozen_results').glob('*.zip')),r/'data/02_benchmark.zip']:
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None,p
        c=json.loads(z.read('checksums.json')); assert set(c)==set(z.namelist())-{'checksums.json'},p
        for n,h in c.items(): assert sha(z.read(n))==h,(p,n)
print(f'OK: {len(checks)} inventory files; {len(repairs)} exact line-ending restorations; all included archive member checksums verified.')
for p in [r/'data/01_data.zip',r/'experiments/frozen_results/06_gis_figures.zip']:
    print(('Present: ' if p.exists() else 'External asset not installed (expected until copied): ')+str(p.relative_to(r)))
