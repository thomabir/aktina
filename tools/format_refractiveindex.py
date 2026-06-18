"""Convert a refractiveindex.info CSV export into aktina's material table format.

refractiveindex.info exports one CSV holding consecutive blocks, each introduced
by a `wl,<col>` header (an `n` block, and usually a `k` block) with wavelength in
micrometers. This emits a single `wavelength_m,n,k` table in SI meters, sorted by
wavelength, ready to ship under aktina/data/.

Usage:
    python tools/format_refractiveindex.py input.csv output.csv [--wl-unit um]
"""

import argparse
import sys

import numpy as np

WL_UNITS = {"um": 1e-6, "nm": 1e-9, "m": 1.0}


def parse_blocks(path):
    """Return {column_name: (wl, values)} for each `wl,<col>` block in the file."""
    blocks = {}
    col, wl, vals = None, [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            head, _, rest = line.partition(",")
            if head == "wl":
                if col is not None:
                    blocks[col] = (np.array(wl), np.array(vals))
                col, wl, vals = rest, [], []
            else:
                wl.append(float(head))
                vals.append(float(rest))
    if col is not None:
        blocks[col] = (np.array(wl), np.array(vals))
    return blocks


def to_table(blocks, wl_scale):
    """Merge n (required) and k (optional) blocks onto n's wavelength grid in meters."""
    if "n" not in blocks:
        raise ValueError("input has no `n` block")
    wl_n, n = blocks["n"]
    if "k" in blocks:
        wl_k, k = blocks["k"]
        k = k if np.array_equal(wl_n, wl_k) else np.interp(wl_n, wl_k, k)
    else:
        k = np.zeros_like(n)
    order = np.argsort(wl_n)
    return wl_n[order] * wl_scale, n[order], k[order]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--wl-unit", choices=WL_UNITS, default="um")
    args = ap.parse_args(argv)

    wl_m, n, k = to_table(parse_blocks(args.input), WL_UNITS[args.wl_unit])
    np.savetxt(args.output, np.column_stack([wl_m, n, k]),
               delimiter=",", header="wavelength_m,n,k", comments="",
               fmt=["%.6e", "%.6e", "%.6e"])
    print(f"wrote {len(wl_m)} rows to {args.output} "
          f"({wl_m[0]:.3e}-{wl_m[-1]:.3e} m)", file=sys.stderr)


if __name__ == "__main__":
    main()
