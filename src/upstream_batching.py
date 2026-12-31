"""Check pinned source excerpts for the AIDS/DHFR graph OOD batching audit."""

import argparse
import csv
import hashlib
from itertools import groupby
from pathlib import Path
import re
import shlex
import sys
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "upstream-batching"
LINK = re.compile(r"https://github.com/([\w.-]+/[\w.-]+)/blob/([a-f0-9]{40})/([^#]+)#L(\d+)(?:-L(\d+))?")


def read_sources(repo, commit, paths, checkouts):
    if checkouts:
        directory = checkouts / repo.split("/")[1]
        return {path: (directory / path).read_bytes() for path in paths}

    # Read only the pinned text files. Never unpack or execute upstream code.
    inputs = {}
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    with urlopen(url, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = member.name.partition("/")[2]
            if path in paths and member.isfile():
                inputs[path] = archive.extractfile(member).read()
                if inputs.keys() == paths:
                    break
    return inputs


def snippets(records, checkouts):
    refs = {r["evidence"]: LINK.fullmatch(r["source_url"]).groups() for r in records}
    (repo, commit), = {(r[0], r[1]) for r in refs.values()}
    files = read_sources(repo, commit, {r[2] for r in refs.values()}, checkouts)
    result = {}
    for r in records:
        key = r["evidence"]
        _, _, path, start, end = refs[key]
        raw = files[path]
        if hashlib.sha256(raw).hexdigest() != r["file_sha256"]:
            raise ValueError(f"{repo}/{path} differs from the audited source")
        lines = raw.decode("utf-8").splitlines()
        if not 1 <= int(start) <= int(end or start) <= len(lines):
            raise ValueError(r["source_url"])
        result[key] = "\n".join(lines[int(start) - 1:int(end or start)])
    return result


def graph_count(name):
    filename = name + ".zip"
    data = ROOT / "data"
    hashes = dict(reversed(row.split()) for row in (data / "SHA256SUMS").read_text().splitlines())
    if hashlib.sha256((data / filename).read_bytes()).hexdigest() != hashes[filename]:
        raise ValueError(f"Unexpected archive for {name}")
    with ZipFile(data / filename) as archive:
        return len(archive.read(f"{name}/{name}_graph_labels.txt").splitlines())


def audit(project, code, n_id, n_ood):
    loader = code["loader"]
    function, fraction = re.search(r"def (\w+)\(args, train_per=([\d.]+)", loader).groups()
    if function + "(args" not in code["call"] or "dataset_ood[: len(dataset_test)]" not in loader:
        raise ValueError(f"Recheck the split function for {project}")
    test_id = n_id - int(n_id * float(fraction))
    test_ood = min(test_id, n_ood)
    line, = [s for s in loader.splitlines() if "dataloader_test = DataLoader(data_list_test" in s]
    if "drop_last" in line or loader.count("data_list_test.append(data)") != 2:
        raise ValueError(f"Recheck the test pool for {project}")
    shuffled = "shuffle=True" in line or ("shuffle=shuffle" in line and "shuffle=True" in loader.splitlines()[0])
    field = re.search(r"batch_size=args\.(\w+)", line)[1]
    defaults = dict(re.findall(r"""['"]-(batch_size(?:_test)?)['"].*?default=(\d+)""", code["parser"]))
    cmd = shlex.split(code["launch"])
    flag = "-" + field
    selected = cmd[cmd.index(flag) + 1] if flag in cmd else defaults[field]
    if not selected.isdecimal():
        size, batches, last = "invalid", "", ""
    else:
        size = int(selected)
        full, tail = divmod(test_id + test_ood, size)
        batches, last = full + bool(tail), tail or size

    # The audit follows the score consumed by the test loop. In RedOUT the
    # returned contrast is the tree term, not the unused graph term.
    kernel = code["kernel"]
    if "def IBLoss" in kernel and "learn_graph" in code["test"]:
        dependence = "adaptation_unresolved"
    else:
        fn = re.search(r"def (calc_loss_\w+)\(", kernel)[1]
        if not all(f"sim_matrix.sum(dim={d}) - pos_sim" in kernel for d in (0, 1)):
            raise ValueError(f"Recheck the cross-graph comparison for {project}")
        if fn + "(" not in code["test"] + code.get("detail", ""):
            raise ValueError(f"Recheck the test score for {project}")
        dependence = fn
    return [project, test_id, test_ood, defaults["batch_size_test"], field, size,
            shuffled, False, batches, last, dependence]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkouts", type=Path, help="Offline parent of checkouts named as on GitHub")
    args = parser.parse_args()
    n_id, n_ood = graph_count("AIDS"), graph_count("DHFR")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["project", "test_id", "test_ood", "batch_size_test_default",
                     "loader_argument", "example_batch_size", "shuffle", "drop_last",
                     "num_batches", "last_size", "peer_term"])
    with (AUDIT / "sources.tsv").open(newline="") as f:
        for project, group in groupby(csv.DictReader(f, delimiter="\t"), key=lambda r: r["project"]):
            code = snippets(list(group), args.checkouts)
            writer.writerow(audit(project, code, n_id, n_ood))


if __name__ == "__main__":
    main()
