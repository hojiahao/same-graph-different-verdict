"""Resume range downloads from the Loghub Zenodo record; publish only after MD5."""
import concurrent.futures
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
SIZE = 186645559
MD5 = "76a24b4d9a6164d543fb275f89773260"
CHUNK = 2 * 1024 * 1024
raw = ROOT / "raw"
raw.mkdir(exist_ok=True)
destination = raw / "HDFS_v1.zip"
chunkdir = raw / ".zenodo-ranges"
chunkdir.mkdir(exist_ok=True)

def get(start):
    end = min(start + CHUNK, SIZE) - 1
    saved = chunkdir / str(start)
    if saved.is_file() and saved.stat().st_size == end - start + 1:
        return
    for attempt in range(5):
        with tempfile.TemporaryDirectory(dir=chunkdir) as tmp:
            headers = Path(tmp) / "headers"
            data = Path(tmp) / "response"
            response = subprocess.run(["curl", "-fsS", "--connect-timeout", "10", "--max-time", "360",
                                       "-r", f"{start}-{end}", "-D", str(headers), "-o", str(data), URL])
            if response.returncode == 0 and headers.is_file() and data.stat().st_size == end - start + 1:
                expected = f"bytes {start}-{end}/{SIZE}"
                if re.search(r"^content-range:\s*"+re.escape(expected)+r"\s*$", headers.read_text(), re.I|re.M):
                    data.replace(saved)
                    return
        time.sleep(min(60, 3 ** (attempt + 1)))
    raise RuntimeError(f"Could not fetch {start}-{end}")

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()

if __name__ == "__main__":
    if destination.is_file() and digest(destination) == MD5:
        raise SystemExit(0)
    starts = range(0, SIZE, CHUNK)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for _ in pool.map(get, starts):
            pass
    target = raw / ".assembled"
    with target.open("wb") as dst:
        for start in starts:
            dst.write((chunkdir / str(start)).read_bytes())
    if digest(target) != MD5:
        raise RuntimeError("Archive mismatch")
    target.replace(destination)
    for start in starts:
        (chunkdir / str(start)).unlink()
    chunkdir.rmdir()
    print(f"{MD5}  {destination}", flush=True)
