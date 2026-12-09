"""Independently verify cohort membership, window coverage and a stratified raw sample."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import heapq
from io import TextIOWrapper
import itertools
from pathlib import Path
import re
import subprocess
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit'
DERIVED = ROOT / 'derived'
ZIP = ROOT / 'raw/HDFS_v1.zip'
CLASSES = {'Normal': '0', 'Anomaly': '1'}
BLOCK = re.compile(rb'blk_-?\d+')


def save(name, header, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def median(hist):
    total = sum(hist.values())
    middle_ranks = ((total - 1) // 2, total // 2)
    result = []
    before = 0
    for val, count in sorted(hist.items()):
        result.extend(val for rank in middle_ranks if before <= rank < before + count)
        before += count
    assert len(result) == 2
    return sum(result) / 2


def select_cohorts():
    with (DERIVED / 'intake.csv').open() as f:
        meta = {r['key']: int(r['value']) for r in csv.DictReader(f)}
    end = meta['end_exclusive']
    duration = end - meta['first_ts']
    cut50 = meta['first_ts'] + duration // 2
    cut70 = meta['first_ts'] + 7 * duration // 10
    assert (cut50, cut70) == (meta['cal_start'], meta['test_start'])
    windows = defaultdict(Counter)
    lifetimes = defaultdict(Counter)
    chosen = defaultdict(list)
    hours = Counter()
    hourly_classes = defaultdict(Counter)
    with ZipFile(ZIP) as z, z.open('preprocessed/anomaly_label.csv') as raw, \
            TextIOWrapper(raw, newline='') as label_file, \
            gzip.open(DERIVED / 'block-audit.csv.gz', 'rt', newline='') as f:
        for label, r in itertools.zip_longest(csv.DictReader(label_file), csv.DictReader(f)):
            assert label is not None and r is not None
            assert r['block_id'] == label['BlockId'] and r['label'] == CLASSES[label['Label']]
            if not r['first_ts']:
                assert r['status'] == 'label_without_events'
                continue
            first, last = int(r['first_ts']), int(r['last_ts'])
            ready = first + 60
            n = int(r['window_events'])
            assert 1 <= n <= int(r['lifetime_events']) and last >= first
            if first < cut50:
                split, limit = 'train', cut50
            elif first < cut70:
                split, limit = 'cal', cut70
            else:
                split, limit = 'test', end
            status = 'eligible'
            if ready >= limit:
                status = 'window_crosses_end'
            elif split in ('cal', 'train') and last >= limit:
                status = 'lifetime_crosses_end'
            expected = split if status == 'eligible' else f'{split}_{status}'
            assert r['status'] == expected
            key = split, label['Label'], status
            windows[key][n] += 1
            lifetimes[key][last - first] += 1
            if split == 'test' and status == 'eligible':
                hours[ready // 3600] += 1
                hourly_classes[ready // 3600][label['Label']] += 1
            # Take up to eight fixed pseudo-random IDs per split, class and status.
            h = int.from_bytes(hashlib.blake2s(r['block_id'].encode(), digest_size=8).digest(), 'big')
            sample = chosen[key]
            item = -h, r['block_id'], first, last, int(r['lifetime_events']), n
            if len(sample) < 8:
                heapq.heappush(sample, item)
            elif item > sample[0]:
                heapq.heapreplace(sample, item)
    rows = []
    for key in sorted(windows):
        w = windows[key]
        population = sum(sum(hist.values()) for k, hist in windows.items() if k[:2] == key[:2])
        count = sum(w.values())
        rows.append([*key, count, population, count/population, median(w), median(lifetimes[key])])
    save('cohort-selection.csv', ['split','label','status','blocks','all_arrivals_in_split_class',
         'share_of_arrivals','median_window_events','median_observed_lifespan_s'], rows)
    # Frozen within-hour permutations retain the true global batch slots at hour boundaries.
    n_test = sum(hours.values())
    remainder = n_test % 16
    remaining = remainder
    membership = dict(hours)
    for hour in sorted(hours, reverse=True):
        remove = min(remaining, hours[hour]); membership[hour] -= remove; remaining -= remove
    assert sum(membership.values()) % 16 == 0 and remaining == 0
    pos = 0; hourly = []
    for hour in sorted(membership):
        num = membership[hour]
        hourly.append([datetime.fromtimestamp(hour*3600, timezone.utc).isoformat(), hours[hour], hourly_classes[hour]['Normal'], hourly_classes[hour]['Anomaly'], num,
                       pos % 16, (pos+num)%16])
        pos += num
    save('hour-batch-boundaries.csv', ['clock_hour_utc','eligible','eligible_normal','eligible_anomaly','retained',
         'start_offset_in_global_batch','end_offset_in_global_batch'], hourly)
    return chosen


def check_raw_sample(chosen):
    expected = {row[1]: (key, row[2:]) for key, records in chosen.items() for row in records}
    seen = defaultdict(list)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        patterns = Path(tmp) / 'ids'; patterns.write_text('\n'.join(expected) + '\n')
        matches_path = Path(tmp) / 'matching-raw-lines'
        with ZipFile(ZIP) as archive, archive.open('HDFS.log') as log, matches_path.open('wb') as output:
            with subprocess.Popen(['rg','-a','-F','-f',str(patterns)], stdin=subprocess.PIPE, stdout=output) as matches:
                shutil.copyfileobj(log, matches.stdin, 1024*1024)
                matches.stdin.close()
                assert matches.wait() == 0
        with matches_path.open('rb') as matched:
            for line in matched:
                timestamp = int(datetime.strptime(line[:13].decode(), '%y%m%d %H%M%S').replace(tzinfo=timezone.utc).timestamp())
                for raw_id in set(BLOCK.findall(line)):
                    ident = raw_id.decode()
                    if ident in expected:
                        seen[ident].append(timestamp)
    rows = []
    for ident, (key, values) in sorted(expected.items()):
        ts = sorted(seen[ident]); first, last = ts[0], ts[-1]
        n60 = sum(t <= first + 60 for t in ts)
        actual = first, last, len(ts), n60
        assert actual == values, (ident, actual, values)
        rows.append([ident,*key,*actual])
    save('source-sample.csv', ['block_id','split','label','status','min_ts','max_ts','lifetime_events','window_events'], rows)
    print(f'{len(rows)} independently sampled records matched original log')


if __name__ == '__main__':
    check_raw_sample(select_cohorts())
