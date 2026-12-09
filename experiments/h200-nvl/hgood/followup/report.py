"""Produce the compact report from the verified full follow-up tables."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def rows(path, key='seed', value='pooled'):
    with (OUT / path).open() as f:
        return [r for r in csv.DictReader(f) if key is None or r[key] == value]


def f(r, k):
    return f"{float(r[k]):.2f}"


def interval(r, value, lo, hi):
    return f"{f(r,value)} [{f(r,lo)}, {f(r,hi)}]"


def table(headers, entries):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |','| ' + ' | '.join('---' for _ in headers) + ' |',
                      *('| ' + ' | '.join(map(str, row)) + ' |' for row in entries)])


def main():
    fits = json.loads((OUT / 'run.json').read_text())['fits']
    pair_order = list(dict.fromkeys(s.rsplit('-',1)[0] for s in fits))
    assert len(fits)==9 and len(pair_order)==3
    policy = rows('policy/summary.csv')
    size = {(r['pair'],r['batch'],r['condition']):r for r in rows('size-match/summary.csv')}
    availability = rows('size-match/availability.csv')
    partial = rows('replacements/summary.csv', 'k', '1')
    exact = rows('one-swap/summary.csv')
    stats = rows('ablation/intervals.csv',None)
    audits = rows('size-match/verification.csv',None)
    one_audits = rows('one-swap/verification.csv',None)
    assert all(int(r['decision_mismatches'])==0 for r in audits)
    complete = sum(int(r['decisions']) for r in audits)
    exact_swaps = sum(int(r['id_legal_swaps'])+int(r['ood_legal_swaps']) for r in exact)
    false = sum(int(r[f'{arm}_{metric}']) for r in exact for arm in ('id','ood')
                for metric in ('false_certificates','false_blind_certificates'))
    assert false==0
    blocks = ['# H200 HGOOD follow-ups',
      'Nine independent H200 fits cover AIDS–DHFR, BZR–COX2 and ENZYMES–PROTEINS at seeds 17, 41 and 73. '
      'Each target has twelve draws. Intervals resample original graph IDs separately within ID and OOD and retain '
      'all appearances across seeds. They condition on these fits, cutoffs, peer pools and observed draws. '
      '[Frozen protocol](PROTOCOL.md) · [SHA-256 inventory](results/SHA256SUMS).',
      '## Graph-only ablation at batch size 16',
      'Each detector uses its own ID calibration cutoff. Excess is the cross-source flip rate minus the ID-redraw '
      'flip rate in percentage points. The ROC supplement records the false-positive rate at 80% recall for each '
      'model, draw and peer source. [Matched recall](results/ablation/matched-recall-both-models.csv) · '
      '[Per-target data](results/ablation/by-target.csv).',
      table(('Pair','Model','Cross / trials','ID redraw / trials','Excess pp [95% interval]'),
            [(r['pair'],r['model'],r['source_flips']+'/'+r['trials'],r['id_redraw_flips']+'/'+r['trials'],
              interval(r,'excess_pp','lo95','hi95')) for r in stats]),
      '## Calibration-split policies at batch size 16',
      'Each row uses a cutoff from the held-out two-thirds of the calibration sample. The finite screen requires '
      'fewer source-induced new errors than live and recall within 2 percentage points of live for each peer source. '
      'The signed changes use that method’s live baseline for the same pair and draws. '
      '[Policy outcomes](results/policy/summary.csv) · [Target-bootstrap intervals](results/policy/intervals.csv) · '
      '[Calibration rows](results/policy/calibration.csv).',
      table(('Pair','Policy','New errors / trials','Corrections','Δ ID-peer recall, pp','Δ OOD-peer recall, pp','Screen'),
            [(r['pair'],r['method'],r['introduced']+'/'+r['trials'],r['corrected'],
              f(r,'id_delta_recall_pp'),f(r,'ood_delta_recall_pp'),
              {'True':'pass','False':'fail','':'baseline'}[r['meets_finite_screen']]) for r in policy]),
      '## Exact node-count matching',
      'The same peer-size histogram is used in all four arms. The strict design additionally requires disjoint '
      'ID graph identities between its first and second arms. Infeasible settings have fewer available peer slots '
      'than the batch requires. The ranges below are percentile intervals for cross-source minus ID-redraw flips. '
      '[Every seed and its capacity](results/size-match/availability.csv) · [Full-pool and permuted-template '
      'controls](results/size-match/summary.csv) · [Independent redraw on strict support](results/size-match/additional-redraw-difference.csv).']
    matched_table=[]
    for r in availability:
        key = r['pair'],r['batch'],r['condition']
        hit=size.get(key)
        matched_table.append([*key, r['feasible_seeds'] or 'none',hit['trials'] if hit else '0 eligible',
                              interval(hit,'excess_pp','excess_lo','excess_hi') if hit else 'unavailable'])
    blocks.append(table(('Pair','B','Design','Eligible seeds','Trials','Excess pp [95% interval]'),matched_table))
    blocks += ['## Partial and exhaustive replacements at batch size 16',
      'The sampled comparison removes the first graph in each 15-ID base panel and admits either a fresh ID '
      'or OOD peer. Exhaustive susceptibility counts panels with at least one crossing among all legal swaps. '
      'Finite certificates use separate directional kernel bounds. Coverage is the fraction of all base panels '
      'certified stable. [Counts at k = 0, 1, 3, 7 and 15](results/replacements/summary.csv) · '
      '[One-swap target-bootstrap intervals](results/one-swap/intervals.csv) · [Actual witnesses](results/one-swap/witnesses.json).',
      table(('Pair','Panels','Sampled OOD / ID flips','Excess pp [95% interval]','ID / OOD susceptible, %',
             'ID / OOD certified, %'),
            [(p, (s:=next(r for r in exact if r['pair']==p))['panels'],
              (r:=next(r for r in partial if r['pair']==p))['switch_flips']+' / '+r['redraw_flips'],
              interval(r,'excess_pp','excess_lo','excess_hi'),f(s,'id_susceptible_pct')+' / '+f(s,'ood_susceptible_pct'),
              f(s,'id_finite_certified_pct')+' / '+f(s,'ood_finite_certified_pct')) for p in pair_order]),
      f'The size audit reconstructed {complete:,} decisions with zero mismatches across {len(audits)} feasible designs. '
      f'The exhaustive audit evaluated {exact_swaps:,} legal single swaps. Both certificate rules produced zero false '
      f'certificates. An independent direct summation checked {sum(int(r["direct_swaps"]) for r in one_audits):,} '
      'swaps on prespecified panels. [Size verification](results/size-match/verification.csv) · '
      '[Exact verification](results/one-swap/verification.csv).',
      '## Reproduction',
      'From the project root run the following with Python, NumPy and GNU patch available. The runner reads the nine '
      'H200 exports under hgood/full and uses a private staging directory. Existing archived source files are read '
      'throughout. The input hash manifest tracks score replays, fit exports and original analysis code. '
      '[Input provenance](results/run.json) · [A100 regression comparison](archive-regression.json).',
      '```bash\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/h200-nvl/hgood/followup/run_followups.py\n'
      'cd experiments/h200-nvl/hgood/followup/results\nsha256sum -c SHA256SUMS\n```']
    (HERE/'README.md').write_text('\n\n'.join(blocks)+'\n')


if __name__ == '__main__':
    main()
