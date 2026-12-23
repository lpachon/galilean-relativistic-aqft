# Supports: Sec. IV B (last paragraph), Sec. IV C (comparison of the Lorentzians, with and
# without the dispersive term, with the (1,0) poles), Appendix C (spectral density, its grid, the
# fit and its residuals) and
# Fig. 6, panels (a) and (b), whose data files are written here (the .tex carries them inline, rounded)

"""s07_spectral_density_fit -- spectral density of J_c g for S_c near E_1 on the grid of Table II,
Lorentzian fits that do not use the continued fraction, their residuals, and the data of Fig. 6.

Units hbar = m = G = M = 1 (energies in m c^2 alpha^2, c = 1/alpha), s-wave, g the bump of s04.
  rho_c(E) = (1/pi) Im < J_c g, (S_c - E - i0)^{-1} J_c g >,
computed with s04.solve_resolvent at real E (ingoing solution at the horizon, decaying solution at
infinity; requires E < V(x_max) ~ -1/80, enforced below).
Grid: 160 points per local wavelength, step <= 5e-4 (the grid of Table II).  The default grid of s04,
part (B), 40 points and step <= 2e-3, is used for comparison only.
Fit: A gam/pi/((E-E0)^2+gam^2) + B + C (E-E0), least squares (scipy curve_fit), on the windows of s04 (B).
Start values come from the data alone: E0 = position of the largest computed value, gam = half of the
half-height width, A = pi gam max(rho), B = C = 0.
Checks printed: residuals; fits from displaced start values; fit on half the window; fit with an
additional dispersive term D (E-E0)/pi/((E-E0)^2+gam^2), and its distance from the poles; fit without
background; the default grid of s04.
The (1,0) poles of s03e are used ONLY after the fit, for the comparison quoted in the paper.  They enter as
w/mu with all the digits printed by s03e --mp (30-digit refinement) and are converted here with
z_P = c^2 (w/mu - 1), s = z_P + z_P^2/(2 c^2), as in s03e; the six decimals of s03e's Re s are not used,
because rounding them changes the shift from E_1 at c = 20 (2.2e-4 instead of 1.9e-4).

Files written (whitespace-separated, '#' lines are comments, first other line = column names):
  s07_density_c10.dat, s07_density_c20.dat            columns  E dens fit res xi
       res = (dens - fit)/max(dens),  xi = (E - E0)/gam
  s07_density_wide_c10.dat, s07_density_wide_c20.dat  columns  E dens
       76 points on [-0.60, -0.45] and every 10th point of the fit window
Usage: python3 s07_spectral_density_fit.py [--quick] [--outdir=DIR]   (--quick skips the default grid of s04)
Run time: a few hundred calls of s04.solve_resolvent per value of c; of the order of ten minutes.
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

import s04_schwarzschild_resolvent as s04

E1 = -0.5
WINDOWS = {10.0: (-0.62, -0.47, 301), 20.0: (-0.5160, -0.5052, 271)}   # as in s04, part (B)
WIDE = (-0.60, -0.45, 76)                                              # figure only
GRID_TABLE = (160, 5.0e-4)                                             # grid of Table II
GRID_S04 = (40, 2.0e-3)                                                # defaults of s04.solve_resolvent
TEXT = {10.0: (-0.546304, 1.5265e-02, 0.273), 20.0: (-0.510618, 1.2367e-03, 0.292)}   # numbers in the paper
POLE_W = {10.0: 0.99451833607842 - 1.53410961E-04j,   # s03e --mp: w/mu at alpha = 0.10 and 0.05;
          20.0: 0.99872263499731 - 3.09577315E-06j}   # comparison only


def pole_s(c):
    """Re s and |Im s| of the (1,0) resonance of S_c, from w/mu of s03e, without rounding."""
    zP = c * c * (POLE_W[c] - 1.0)
    s = zP + zP * zP / (2.0 * c * c)
    return s.real, abs(s.imag)


def density(c, E, grid):
    if E >= -0.02:
        raise ValueError("E = %g: the decaying solution at infinity is not available (E >= V(x_max))" % E)
    S = s04.solve_resolvent(c, E + 0j, 0, npts_per_wave=grid[0], dx_cap=grid[1])
    val = np.trapezoid(np.conj(S["f"]) * S["psi"], dx=S["dx"])
    return val.imag / math.pi


def lor(E, A, E0, gam, B, C):
    return A * gam / math.pi / ((E - E0) ** 2 + gam ** 2) + B + C * (E - E0)


def lor_nobg(E, A, E0, gam):
    return lor(E, A, E0, gam, 0.0, 0.0)


def lor_disp(E, A, E0, gam, B, C, D):
    return (A * gam + D * (E - E0)) / math.pi / ((E - E0) ** 2 + gam ** 2) + B + C * (E - E0)


def start_values(Es, dens):
    i0 = int(np.argmax(dens))
    peak = dens[i0]
    above = np.where(dens >= 0.5 * peak)[0]
    gam0 = max(0.5 * (Es[above[-1]] - Es[above[0]]), Es[1] - Es[0])
    return [math.pi * gam0 * peak, Es[i0], gam0, 0.0, 0.0]


def fit(model, Es, dens, p0):
    popt, _ = curve_fit(model, Es, dens, p0=p0, maxfev=20000)
    popt = [float(v) for v in popt]
    if popt[2] < 0:                      # (A, gam) -> (-A, -gam) leaves the models unchanged
        popt[0], popt[2] = -popt[0], -popt[2]
    return popt


def resid_stats(dens, model):
    res = dens - model
    peak = dens.max()
    return np.max(np.abs(res)) / peak, math.sqrt(np.mean(res ** 2)) / peak, np.max(np.abs(res / dens))


def main():
    quick = "--quick" in sys.argv
    outdir = "."
    for a in sys.argv[1:]:
        if a.startswith("--outdir="):
            outdir = a.split("=", 1)[1]
    rh = np.arange(1, 400000) * 2e-4
    gb = s04.bump(rh)
    gn2 = np.trapezoid((rh * gb) ** 2, rh)
    ov2 = np.trapezoid(rh * gb * 2 * rh * np.exp(-rh), rh) ** 2
    print("s07: spectral density of J_c g for S_c near E_1 (s-wave); ||g||^2 = %.6f, |<u_1s,g>|^2 = %.6f" % (gn2, ov2))
    print("grid of Table II: %d points per wavelength, step <= %.0e;  default grid of s04 (B): %d, %.0e" % (
        GRID_TABLE + GRID_S04))
    ok_all = True
    for c in (10.0, 20.0):
        a, b, npt = WINDOWS[c]
        Es = np.linspace(a, b, npt)
        dens = np.array([density(c, E, GRID_TABLE) for E in Es])
        peak = dens.max()
        p0 = start_values(Es, dens)
        p = fit(lor, Es, dens, p0)
        model = lor(Es, *p)
        rmax, rrms, rrel = resid_stats(dens, model)
        print("\nc = %g (alpha = %g): window [%g, %g], %d points, step %.1e = %.3f half-widths" % (
            c, 1 / c, a, b, npt, Es[1] - Es[0], (Es[1] - Es[0]) / p[2]))
        print("  start values from the data: E0 = %.6f, gam = %.4e, A = %.4e, B = C = 0" % (p0[1], p0[2], p0[0]))
        print("  FIT (Table-II grid):  centre %.6f   HWHM %.4e   weight %.4e   B %.3e   C %.3e" % tuple(
            [p[1], p[2], p[0], p[3], p[4]]))
        print("  RESIDUALS: max|res|/peak = %.2e   rms/peak = %.2e   max|res|/density = %.2e   (min density %.3e)" % (
            rmax, rrms, rrel, dens.min()))
        # displaced start values
        spread_c = spread_g = 0.0
        for dE, fg in ((1.0, 1.0), (-1.0, 1.0), (0.0, 2.0), (0.0, 0.5), (2.0, 3.0)):
            q0 = [p0[0] * fg, p0[1] + dE * p0[2], p0[2] * fg, 0.0, 0.0]
            try:
                q = fit(lor, Es, dens, q0)
                spread_c = max(spread_c, abs(q[1] - p[1]))
                spread_g = max(spread_g, abs(q[2] - p[2]) / p[2])
            except RuntimeError:
                spread_c = spread_g = float("inf")
        print("  START VALUES displaced by one or two half-widths, widths x0.5, x2, x3: max |d centre| = %.1e, "
              "max |d HWHM|/HWHM = %.1e" % (spread_c, spread_g))
        # half window
        half = 0.5 * min(p[1] - a, b - p[1])
        m = np.abs(Es - p[1]) <= half
        ph = fit(lor, Es[m], dens[m], p)
        print("  HALF WINDOW (%d points): centre %.6f   HWHM %.4e   weight %.4e" % (m.sum(), ph[1], ph[2], ph[0]))
        # other models (diagnostics)
        pn = fit(lor_nobg, Es, dens, p[:3])
        print("  NO BACKGROUND: centre %.6f   HWHM %.4e   weight %.4e   max|res|/peak %.2e" % (
            pn[1], pn[2], pn[0], resid_stats(dens, lor_nobg(Es, *pn))[0]))
        pd = fit(lor_disp, Es, dens, p + [0.0])
        print("  WITH DISPERSIVE TERM: centre %.6f   HWHM %.4e   weight %.4e   D/A %.3e   max|res|/peak %.2e" % (
            pd[1], pd[2], pd[0], pd[5] / pd[0], resid_stats(dens, lor_disp(Es, *pd))[0]))
        sdr, sdi = pole_s(c)                     # after the fit, as below
        print("  WITH DISPERSIVE TERM vs POLE (s03e, unrounded): relative differences: position %.1e, width %.1e, "
              "shift from E_1 %.1e" % (abs(pd[1] - sdr) / abs(sdr), abs(pd[2] - sdi) / sdi, abs(pd[1] - sdr) / abs(sdr - E1)))
        # default grid of s04
        if not quick:
            d40 = np.array([density(c, E, GRID_S04) for E in Es])
            po = fit(lor, Es, d40, start_values(Es, d40))
            print("  DEFAULT GRID OF s04 (40, 2e-3): max |rho_40 - rho_160|/peak = %.1e, max relative = %.1e; fit: centre %.6f   "
                  "HWHM %.4e   weight %.4e" % (np.max(np.abs(d40 - dens)) / peak, np.max(np.abs(d40 / dens - 1.0)),
                                               po[1], po[2], po[0]))
        # comparison with the paper and with the poles (after the fit)
        tc, tg, tw = TEXT[c]
        sr, si = pole_s(c)
        same = abs(p[1] - tc) < 5.1e-7 and abs(p[2] / tg - 1.0) < 5e-5 and abs(p[0] - tw) < 5e-4
        dpos, dwid = abs(p[1] - sr) / abs(sr), abs(p[2] - si) / si
        dshift = abs(p[1] - sr) / abs(sr - E1)
        print("  PAPER: centre %.6f, HWHM %.4e, weight %.3f  ->  %s" % (
            tc, tg, tw, "reproduced to the printed digits" if same else "NOT reproduced: replace the numbers of the text"))
        print("  POLE (s03e, unrounded): Re s %.10f, |Im s| %.8e;  relative differences: position %.2e, width %.2e, "
              "shift from E_1 %.2e" % (sr, si, dpos, dwid, dshift))
        lim = 8e-3 if c == 10.0 else 2e-4           # bound on the shift from E_1; not quoted in the paper
        agree = dpos < 1e-3 and dwid < 1e-3 and dshift < lim
        print("  -> '0.1%%' of the paper, in position and width, and the shift from E_1 to %s: %s" % (
            "0.8%" if c == 10.0 else "2e-4", "CONFIRMED" if agree else "REFUTED"))
        ok_all = ok_all and same and agree and spread_g < 1e-6
        # files for Fig. 6
        tag = "c%d" % int(round(c))
        with open(os.path.join(outdir, "s07_density_%s.dat" % tag), "w") as fh:
            fh.write("# s07: c = %g, grid %d/%.0e, fit: A = %.6e E0 = %.8f gam = %.6e B = %.4e C = %.4e\n" % (
                c, GRID_TABLE[0], GRID_TABLE[1], p[0], p[1], p[2], p[3], p[4]))
            fh.write("E dens fit res xi\n")
            for E, d, mo in zip(Es, dens, model):
                fh.write("%.8f %.10e %.10e %.6e %.6f\n" % (E, d, mo, (d - mo) / peak, (E - p[1]) / p[2]))
        Ew = np.linspace(*WIDE)
        dw = np.array([density(c, E, GRID_TABLE) for E in Ew])
        Eall = np.concatenate([Ew, Es[::10]])
        dall = np.concatenate([dw, dens[::10]])
        order = np.argsort(Eall)
        with open(os.path.join(outdir, "s07_density_wide_%s.dat" % tag), "w") as fh:
            fh.write("# s07: c = %g, computed density on [%g, %g] and every 10th point of the fit window\n" % (
                c, WIDE[0], WIDE[1]))
            fh.write("E dens\n")
            for i in order:
                fh.write("%.8f %.10e\n" % (Eall[i], dall[i]))
        sys.stdout.flush()
    print("\nOVERALL: %s" % ("the numbers of Sec. IV B and Sec. IV C are reproduced without input "
                             "from the continued fraction" if ok_all else "at least one check failed: see above"))


if __name__ == "__main__":
    main()
