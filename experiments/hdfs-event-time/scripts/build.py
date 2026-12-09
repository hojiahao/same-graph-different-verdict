"""Build graph input by streaming the checked archive; no full log unpack on disk."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/HDFS_v1.zip"
OUT = ROOT / "derived"

def run():
    OUT.mkdir(exist_ok=True)
    with RAW.open("rb") as src:
        actual = hashlib.file_digest(src, "md5").hexdigest()
    if actual != "76a24b4d9a6164d543fb275f89773260":
        raise ValueError("Unexpected Zenodo HDFS_v1.zip digest")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, zipfile.ZipFile(RAW) as archive:
        tmp = Path(tmp)
        executable = tmp / "parse"
        subprocess.run(["g++", "-O2", "-Wall", "-Wextra", "-pedantic", "-std=c++17",
                        str(ROOT / "scripts/parse.cpp"), "-o", str(executable)], check=True)
        labels = tmp / "labels.csv"
        with archive.open("preprocessed/anomaly_label.csv") as src, labels.open("wb") as out:
            shutil.copyfileobj(src, out)
        # First-1000 source validation is independent of the main parser.
        with archive.open("HDFS.log") as src:
            lines = b"".join(src.readline() for _ in range(1000))
        if lines.splitlines() != (ROOT / "raw/HDFS-first-1000.log").read_bytes().splitlines():
            raise ValueError("Full ZIP and previously retained sample disagree")
        with (tmp / "blocks.csv.gz").open("wb") as out:
            gz = subprocess.Popen(["gzip", "-1", "-n"], stdin=subprocess.PIPE, stdout=out)
            parser = subprocess.Popen([str(executable), str(labels), str(tmp)], stdin=subprocess.PIPE,
                                      stdout=gz.stdin)
            gz.stdin.close()
            try:
                with archive.open("HDFS.log") as data:
                    shutil.copyfileobj(data, parser.stdin, 1024*1024)
            finally:
                parser.stdin.close()
            if parser.wait() != 0 or gz.wait() != 0:
                raise RuntimeError("Archive parser / gzip failed")
        with (tmp / "block-audit.csv.gz").open("wb") as compressed:
            subprocess.run(["gzip", "-1", "-n", "-c", str(tmp / "block-audit.csv")],
                           stdout=compressed, check=True)
        for name in ["block-audit.csv.gz", "intake.csv", "window-order-ties.csv", "vocabulary.csv", "blocks.csv.gz"]:
            (tmp / name).replace(OUT / name)
    subprocess.run(["python3", str(ROOT / "scripts/summarize.py")], check=True)
if __name__ == "__main__":
    run()
