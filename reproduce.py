"""Verify the frozen snapshot and reproduce outputs on a temporary CPU copy."""

import hashlib
import json
from pathlib import Path
import math
import csv
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent


def require(test, message):
    if not test:
        raise RuntimeError(message)


def equivalent(a, b, k="root"):
    if isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), k)
        for key in a:
            equivalent(a[key], b[key], k + "." + key)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), k)
        for i, (l, r) in enumerate(zip(a, b, strict=True)):
            equivalent(l, r, k + f"[{i}]")
    elif isinstance(a, float):
        require(math.isclose(a, b, rel_tol=0, abs_tol=1e-10), k)
    else:
        require(type(a) == type(b) and a == b, k)


def main():
    require(__debug__ and sys.version_info >= (3, 11), "Use Python 3.11+ with assertions enabled")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        paths = set()
        for row in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            sha, name = row.split("  ", 1)
            path = root / name
            require(
                path.resolve().is_relative_to(root)
                and not path.is_symlink()
                and path.is_file()
                and name not in paths,
                "Invalid path " + name,
            )
            require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "Changed input " + name)
            paths.add(name)
            (base / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, base / name)
        print("Verified", len(paths), "files", flush=True)
        for output in [
            "statistics.json",
            "by_item.csv",
            "figures/crossings.pdf",
            "figures/winrates.pdf",
        ]:
            (base / output).unlink()
        for name in [
            "check_panel.py",
            "verify_inputs.py",
            "replay.py",
            "check_crossings.py",
            "figures.py",
        ]:
            subprocess.run([sys.executable, "-B", name], cwd=base, check=True)

        def summary(path):
            return json.loads((path / "statistics.json").read_text("utf-8"))

        equivalent(summary(root), summary(base))

        def items(path):
            with (path / "by_item.csv").open(encoding="utf-8", newline="") as f:
                return list(csv.reader(f))

        require(items(root) == items(base), "Per-item results differ")
        for file in ("winrates.pdf", "crossings.pdf"):
            fresh = (base / "figures" / file).read_bytes()
            require(fresh.startswith(b"%PDF-") and len(fresh) > 5000, "Invalid figure")
            print(
                file,
                (
                    "exact file match"
                    if fresh == (root / "figures" / file).read_bytes()
                    else "rendered with different PDF bytes, check rendering environment"
                ),
            )
        print("REPLAY PASS. All numerical outputs and all 1,040 item rows agree.")


if __name__ == "__main__":
    main()
