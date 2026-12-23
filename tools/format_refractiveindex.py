"""Convert a refractiveindex.info CSV export into aktina's ``wavelength_m,n,k`` table format.

Usage:
    python tools/format_refractiveindex.py input.csv output.csv [--wl-unit um]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

WL_UNITS = {"um": 1e-6, "nm": 1e-9, "m": 1.0}


def parse_blocks(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Parse consecutive ``wl,<col>`` blocks from a refractiveindex.info CSV."""
    blocks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    col: str | None = None
    wl: list[float] = []
    vals: list[float] = []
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


def to_table(
    blocks: dict[str, tuple[np.ndarray, np.ndarray]],
    wl_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge ``n`` (required) and ``k`` (optional) onto ``n``'s sorted wavelength grid in meters."""
    if "n" not in blocks:
        raise ValueError("Input CSV has no 'n' block")
    wl_n, n = blocks["n"]
    if "k" in blocks:
        wl_k, k = blocks["k"]
        k = k if np.array_equal(wl_n, wl_k) else np.interp(wl_n, wl_k, k)
    else:
        k = np.zeros_like(n)
    order = np.argsort(wl_n)
    return wl_n[order] * wl_scale, n[order], k[order]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--wl-unit", choices=WL_UNITS, default="um")
    args = parser.parse_args(argv)

    wl_m, n, k = to_table(parse_blocks(args.input), WL_UNITS[args.wl_unit])
    np.savetxt(
        args.output,
        np.column_stack([wl_m, n, k]),
        delimiter=",",
        header="wavelength_m,n,k",
        comments="",
        fmt=["%.6e", "%.6e", "%.6e"],
    )
    print(
        f"wrote {len(wl_m)} rows to {args.output} ({wl_m[0]:.3e}-{wl_m[-1]:.3e} m)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
