"""Count per-graph window coverage by split and label, including all exclusions."""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from math import floor

OUT = Path(__file__).resolve().parents[1] / "derived"
def q(hist, prob):
    n=sum(hist.values())
    index=floor((n-1)*prob)
    seen=0
    for value, count in sorted(hist.items()):
        seen+=count
        if seen>index:
            return value

def save(name, fields, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

if __name__ == "__main__":
    excluded=Counter()
    with gzip.open(OUT/"block-audit.csv.gz","rt",newline="") as f:
        for row in csv.DictReader(f):
            excluded[row["status"],int(row["label"])]+=1
    save("eligibility.csv", ["status","label","blocks"],
         ((key[0],key[1],value) for key,value in sorted(excluded.items())))
    event_counts=defaultdict(Counter)
    ready_counts=defaultdict(Counter)
    n_unknown=Counter()
    unk_graphs=Counter()
    with gzip.open(OUT/"blocks.csv.gz","rt",newline="") as f:
        old=None
        for row in csv.DictReader(f):
            t=int(row["ready_ts"])
            if old is not None and t<old:
                raise ValueError("Graphs not in event-time order")
            old=t
            key=(row["split"],int(row["label"]))
            events=row["events"].split()
            unk=events.count("0")
            n_unknown[key]+=unk
            unk_graphs[key]+=int(unk>0)
            event_counts[key][len(events)]+=1
            ready_counts[row["split"]][t]+=1
    rows=[]
    all_windows=[]
    for key,hist in sorted(event_counts.items()):
        n=sum(hist.values())
        if n!=excluded[key]:
            raise ValueError("Label/status counts differ")
        total=sum(x*y for x,y in hist.items())
        rows.append([*key,n,min(hist),q(hist,.1),q(hist,.25),q(hist,.5),q(hist,.75),
                     q(hist,.9),max(hist),round(total/n,5),hist[1],n_unknown[key],unk_graphs[key]])
        all_windows += [[*key,count,freq] for count,freq in sorted(hist.items())]
    save("window-summary.csv",["split","label","blocks","min","p10","p25","median","p75",
                "p90","max","mean","single_event_blocks","unknown_events","graphs_with_unknown"],rows)
    save("window-counts.csv",["split","label","window_events","blocks"],all_windows)
    save("ready-time-ties.csv", ["split","distinct_seconds","blocks","blocks_in_tied_seconds","max_same_second"],
         ([name,len(times),sum(times.values()),sum(i for i in times.values() if i>1),max(times.values())]
          for name,times in sorted(ready_counts.items())))
