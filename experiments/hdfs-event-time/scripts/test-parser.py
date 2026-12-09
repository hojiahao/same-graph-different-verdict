"""Regression: block IDs, inclusive 60s cutoff, late labels, train-only vocabulary, ties."""
from pathlib import Path
import csv
import io
import subprocess
import tempfile

here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as temp:
    d=Path(temp)
    subprocess.run(["g++","-std=c++17","-O2",str(here/"parse.cpp"),"-o",str(d/"parse")],check=True)
    labels=d/"labels.csv"
    labels.write_text("BlockId,Label\nblk_1,Normal\nblk_2,Anomaly\nblk_-3,Normal\nblk_4,Normal\nblk_6,Normal\nblk_7,Normal\n")
    rows=[
        ("000000","Received block blk_1"),
        ("000100","Done blk_1"),
        ("000100","Second blk_1"),
        ("000101","Later blk_1"),
        ("000820","Received block blk_2"),
        ("000830","Received block blk_-3 blk_-3"),
        ("000622","Received block blk_4"),
        ("001250","OtherES blk_6 and blk_7"),
        ("001640","Last line blk_4"),
    ]
    logs="".join(f"081109 {at} 10 INFO dfs.Test: {msg}\r\n" for at,msg in rows)
    proc=subprocess.run([str(d/"parse"),str(labels),temp],input=logs,text=True,
                        stdout=subprocess.PIPE,check=True)
    data={r["block_id"]:r for r in csv.DictReader(io.StringIO(proc.stdout))}
    assert set(data)=={"blk_1","blk_2","blk_-3","blk_6","blk_7"},data
    assert data["blk_1"]["split"]=="train"
    assert len(data["blk_1"]["events"].split())==3
    assert len(data["blk_-3"]["events"].split())==1
    assert data["blk_6"]["events"]==data["blk_7"]["events"]=="0"
    with (d/"block-audit.csv").open() as f:
        audit={r["block_id"]:r for r in csv.DictReader(f)}
    assert audit["blk_4"]["status"]=="train_lifetime_crosses_end"
    with (d/"intake.csv").open() as f:
        counts={r["key"]:int(r["value"]) for r in csv.DictReader(f)}
    assert counts["multiblock_rows"]==counts["repeat_mentions_in_row"]==1
print("Synthetic event-time parser regression passed")
