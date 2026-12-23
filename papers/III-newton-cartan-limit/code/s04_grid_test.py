"""s04_grid_test — Four-grid test of Table II of paper III.

Each entry of Table II, eps(c) of test (A) of s04_schwarzschild_resolvent.py, is computed with 20, 40,
80 and 160 points per wavelength, with the cap on the step in the tortoise coordinate scaled alike,
0.08/npw, so that the grid is refined also where the cap governs (small c).  The table uses 160 points
per wavelength.  For each partial wave and each z the script prints the entries on the four grids and
the local exponent of the last row; at the end, for each coarser grid, the largest relative deviation
from the 160-point entries (Appendix C).  The rows are those of the table, c = 1/alpha = 12,
..., 768.

Units hbar = m = G = M = 1, as in s04.  Usage: python3 s04_grid_test.py > s04_grid_test.out
"""
import math
import sys
import time

import numpy as np

import s04_schwarzschild_resolvent as s04

CS = (12.0, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0)
NPW = (20, 40, 80, 160)
COLS = ((0, -0.3 + 0.1j), (0, 1.0j), (1, -0.3 + 0.1j), (1, 1.0j))


def eps(c, z, l, npw, rh, chi, gn):
    """The computation of test (A) of s04, on the grid (npw, 0.08/npw)."""
    S = s04.solve_resolvent(c, z, l, npts_per_wave=npw, dx_cap=0.08 / npw)
    chi_x = np.interp(S["r"], rh, chi.real) + 1j * np.interp(S["r"], rh, chi.imag)
    diff2 = np.trapezoid(np.abs(S["psi"] - S["N"] * chi_x) ** 2, dx=S["dx"]) + S["tail2"]
    rs = S["G"]["rs"]
    inner = np.trapezoid(np.abs(chi[rh < rs]) ** 2, rh[rh < rs]) if np.any(rh < rs) else 0.0
    return math.sqrt(diff2 + inner) / gn


def main():
    t0 = time.time()
    print("Four-grid test of Table II (npw = 20, 40, 80, 160; step cap 0.08/npw); the table uses npw = 160")
    dev = {n: 0.0 for n in NPW[:-1]}
    for l, z in COLS:
        rh, chi = s04.hydrogen_resolvent(z, l)
        gn = math.sqrt(np.trapezoid((rh * s04.bump(rh)) ** 2, rh))
        print("\n  l=%d  z=%s" % (l, z))
        print("     c      " + "  ".join("npw=%-9d" % n for n in NPW))
        vals = {}
        for c in CS:
            row = [eps(c, z, l, n, rh, chi, gn) for n in NPW]
            vals[c] = row
            ref = row[-1]
            for n, v in zip(NPW[:-1], row[:-1]):
                dev[n] = max(dev[n], abs(v - ref) / ref)
            print("     %5.0f  " % c + "  ".join("%.6e" % v for v in row))
            sys.stdout.flush()
        exps = [math.log(vals[CS[-1]][k] / vals[CS[-2]][k]) / math.log(2) for k in range(len(NPW))]
        print("     local exponent %g-%g: " % (CS[-2], CS[-1]) + "  ".join("%.3f" % e for e in exps))
    print("\nlargest relative deviation from the npw = 160 entries:")
    for n in NPW[:-1]:
        print("  npw = %3d: %.1e" % (n, dev[n]))
    print("time: %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
