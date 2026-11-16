#!/usr/bin/env python3
"""Run `du -h` at several depths under a root directory and print results sorted by size.

Usage:
    python disk_usage.py                      # depths 1,2,3 under /umbc/rs/pi_donengel/
    python disk_usage.py --depths 1 2         # custom depths
    python disk_usage.py --root /some/dir --top 30 --out du_report.txt
"""
import argparse
import subprocess
import sys

DEFAULT_ROOT = "/umbc/rs/pi_donengel/users/jbaker15"

UNITS = {"K": 1, "M": 1024, "G": 1024**2, "T": 1024**3, "P": 1024**4}


def to_kb(size: str) -> float:
    """Convert a du -h size string like '1.5G' to KB for sorting."""
    size = size.strip()
    if size[-1].upper() in UNITS:
        return float(size[:-1]) * UNITS[size[-1].upper()]
    return float(size) / 1024  # plain bytes


def run_du(root: str, depth: int):
    cmd = ["du", "-h", f"--max-depth={depth}", root]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and proc.stderr:
        # du returns nonzero on permission errors but still prints usable output
        n_err = len(proc.stderr.strip().splitlines())
        print(f"  (du reported {n_err} errors, e.g. permission denied; results may be partial)",
              file=sys.stderr)
    rows = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        size, path = parts
        try:
            rows.append((to_kb(size), size, path))
        except ValueError:
            continue
    rows.sort(reverse=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--top", type=int, default=50, help="show only the N largest entries per depth (0 = all)")
    parser.add_argument("--out", default=None, help="also write the report to this file")
    args = parser.parse_args()

    lines = []
    for depth in args.depths:
        header = f"===== du -h --max-depth={depth} {args.root} ====="
        print(header, flush=True)
        lines.append(header)
        rows = run_du(args.root, depth)
        if args.top > 0:
            rows = rows[: args.top]
        for _, size, path in rows:
            line = f"{size:>8}  {path}"
            print(line)
            lines.append(line)
        print()
        lines.append("")

    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
