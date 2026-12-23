"""Build figure coordinates from the history experiment's saved tables."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('history', type=Path, help='H200 hgood/history results directory')
base = parser.parse_args().history
dest = Path("exports")
dest.mkdir(exist_ok=True)
pairs = ('AIDS-DHFR', 'BZR-COX2', 'ENZYMES-PROTEINS')
with (base / 'trajectory.csv').open() as f:
    rows = {(r['pair'], int(r['step'])):r for r in csv.DictReader(f) if r['seed'] == 'pooled'}
with (base / 'primary.csv').open() as f:
    primary = {r['pair']:r for r in csv.DictReader(f) if r['seed'] == 'pooled'}
with (dest/'history-trajectory.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['step', *pairs])
    for step in range(31):
        w.writerow([step, *(rows[pair,step]['changed_pct'] for pair in pairs)])
with (dest/'history-burst-intervals.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['pair','step','pct','minus','plus'])
    for pair in pairs:
        r=primary[pair]
        pct=float(r['changed_pct'])
        assert pct==float(rows[pair,15]['changed_pct'])
        w.writerow([pair,15,pct,pct-float(r['lo95']),float(r['hi95'])-pct])
