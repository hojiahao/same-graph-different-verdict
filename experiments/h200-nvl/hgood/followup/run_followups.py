"""Run the H200 HGOOD decision studies from a fresh nine-export directory."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PAIRS = ('AIDS-DHFR', 'BZR-COX2', 'ENZYMES-PROTEINS')
SEEDS = (17, 41, 73)
STUDIES = ('policy', 'size-match', 'replacements', 'one-swap', 'ablation')
MODULES = ('run', 'replay_full', 'matched_recall', 'full_summary', 'full_ablation',
           'full_size_match', 'full_size_audit', 'full_replacements')
SOURCE = [*(f'src/{m}.py' for m in MODULES), 'results/followup/policy/policy.py',
          'results/followup/one-swap/one_swap.py',
          *(f'results/followup/{s}/PROTOCOL.md' for s in ('policy','size-match','replacements','one-swap','transfer'))]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def stage(work, root, full, fits):
    for path in SOURCE:
        target = work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / path, target)
    subprocess.run(['patch', '-s', '-p1', '-i', str(HERE / 'analysis.patch')], cwd=work, check=True)
    (work / 'data').symlink_to(root / 'data')
    for path in ('results/splits.csv', 'results/manifest.json'):
        (work / path).symlink_to(root / path)
    model_inputs = []
    for stem in fits:
        parity = full / 'score-parity' / (stem + '.json')
        exp = full / 'exports' / (stem + '.npz')
        check = json.loads(parity.read_text())
        assert check['export_sha256'] == sha(exp)
        assert check['score_mismatches'] == check['decision_mismatches'] == check['margin_audit']['decision_mismatches'] == 0
        files = [parity, exp]
        for batch in (8, 16, 32):
            summary = full / 'replay' / f'{stem}-B{batch}-summary.json'
            assert json.loads(summary.read_text())['export_sha256'] == check['export_sha256']
            files.extend([summary, full / 'replay' / f'{stem}-B{batch}-scores.csv.gz'])
        for file in files:
            rel = file.relative_to(full)
            target = work / 'results/full' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(file)
            model_inputs.append({'path': str(rel), 'sha256': sha(file)})
    return model_inputs


def execute(work, chain):
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1')
    for program in chain:
        print(f'Running {program}', flush=True)
        subprocess.run([sys.executable, str(work / program)], cwd=work, env=environment, check=True)


def run(root, full, dest, fits):
    from target_summaries import supplement
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='followup-') as td:
        work = Path(td)
        model_inputs = stage(work, root, full, fits)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            jobs = [executor.submit(execute, work, chain) for chain in (
                ['src/full_ablation.py'], ['results/followup/policy/policy.py'],
                ['src/full_size_match.py', 'src/full_size_audit.py'],
                ['src/full_replacements.py', 'results/followup/one-swap/one_swap.py'])]
            for job in concurrent.futures.as_completed(jobs):
                job.result()
        follow = work / 'results/followup'
        shutil.move(work / 'results/full/ablation', follow / 'ablation')
        supplement(follow, fits, work / 'results/full')
        for study in STUDIES:
            for path in sorted((follow / study).rglob('*')):
                if path.is_file() and path.suffix not in ('.py', '.md', '.pyc'):
                    target = dest / path.relative_to(follow)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        provenance = dict(python=platform.python_version(), numpy=np.__version__, fits=fits,
                          protocol_sha256=sha(HERE / 'PROTOCOL.md'), split_sha256=sha(root / 'results/splits.csv'),
                          software={file: sha(HERE / file) for file in
                                    ('run_followups.py','target_summaries.py','analysis.patch')},
                          archive_sources={file: sha(root / file) for file in SOURCE},
                          executed_sources={file: sha(work / file) for file in SOURCE}, input_files=model_inputs)
        (dest / 'run.json').write_text(json.dumps(provenance, indent=2) + '\n')
    outputs = [*sorted(p for d in STUDIES for p in (dest / d).rglob('*') if p.is_file()), dest / 'run.json']
    (dest / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(dest)}\n' for p in outputs))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--full', type=Path, default=HERE.parent / 'full')
    ap.add_argument('--out', type=Path, default=HERE / 'results')
    ap.add_argument('--model', action='append', help='Run only specified fit(s), for a separate subset reproduction.')
    args = ap.parse_args()
    fits = args.model or [f'{p}-{s}' for p in PAIRS for s in SEEDS]
    run(args.root.resolve(), args.full.resolve(), args.out.resolve(), fits)
