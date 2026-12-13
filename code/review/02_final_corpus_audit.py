#!/usr/bin/env python3
"""Verify final record-level decisions and reproduce basic evidence counts from supplied CSVs."""
import csv,json,collections
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'review'
def read(n):
 with (r/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
ledger=read('PRISMA_screening_836.csv');e=read('evidence_register_169.csv');old=read('historical/evidence_register_175_metadata.csv');c=read('PRISMA_context_reclassification_6.csv')
norm=lambda x:x.strip().lower().removeprefix('https://doi.org/')
assert len(ledger)==836 and len(e)==len({norm(x['doi']) for x in e})==169 and len(old)==175 and len(c)==6
assert {norm(x['doi']) for x in old}-{norm(x['doi']) for x in e}=={norm(x['doi']) for x in c}
assert {norm(x['doi']) for x in ledger if x['final_membership']=='ELIGIBLE'}=={norm(x['doi']) for x in e}
counts=collections.Counter(x['final_membership'] for x in ledger)
assert counts=={'ELIGIBLE':169,'EXCLUDED_SOURCE_SCREENING':438,'OTHER_DOCUMENTED_NONINCLUSION_OR_QUARANTINE':153,'EXCLUDED_TYPE':66,'UNRESOLVED_HISTORICAL':4,'RECLASSIFIED_CONTEXT':6}
print(json.dumps({'membership':counts,'agency':collections.Counter(x['A'] for x in e),'levels':{k:collections.Counter(x[k+'_analysis'] for x in e) for k in ['L1','L2','L3','L4']}},indent=2))
