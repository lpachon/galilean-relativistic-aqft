# Supports: Appendix C, the error of the hydrogen reference of Table II at its grid
# points, measured against a solution by Green's formula, and its contribution to the entries at
# alpha^-1 = 384 and 768

"""s04_hydrogen_reference_test -- the hydrogen reference of Table II of paper III against a solution by
Green's formula that uses no finite differences.

Test (A) of s04_schwarzschild_resolvent.py compares the exterior resolvent with chi = r v,
v = (H_S - z)^{-1} g in the partial wave l (Friedrichs realization), computed by second-order finite
differences on [0, 80] with step h = 2e-4 (s04.hydrogen_resolvent).  Here chi is computed independently,
by Green's formula of the partial wave,
  chi'' - q chi = F,  q = l(l+1)/r^2 - 2/r - 2z,  F = -2 r b(r)   (the equation of s04, times -2),
  chi(r) = [u2(r) int_0^r u1 F + u1(r) int_r^inf u2 F] / W,   W = u1 u2' - u1' u2,
with u1 = u_reg (power series at r0 = 1e-3, then DOP853 outwards to r = 3) and u2 the solution that
decays at infinity (DOP853 from r = 80 inwards to r0, WKB data at r = 80); the two integrals are
integrated together with the solutions, at relative tolerance 1e-12.

For each column of Table II the script prints
  1. the relative L2(dr) error of the finite-difference reference at its grid points in [r_s, 79.9],
     r_s = 2/768^2, against the Green's-formula solution, and the same error for the reference as test (A)
     uses it (linearly interpolated, and equal to its first value on [r_s, h), which matters for l = 0);
  2. the entries eps(c) of Table II at c = 384 and 768, computed as in test (A) of s04 (160 points per
     wavelength, step <= 5e-4) with the finite-difference reference, as in the table, and with the
     Green's-formula one, and their relative change.
At the end it compares the largest of these numbers with Appendix C.
Units hbar = m = G = M = 1, as in s04.
Usage: python3 -B s04_hydrogen_reference_test.py > s04_hydrogen_reference_test.out   (about a minute)
"""
import cmath
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import s04_schwarzschild_resolvent as s04

COLS = ((0, -0.3 + 0.1j), (0, 1.0j), (1, -0.3 + 0.1j), (1, 1.0j))
CS = (384.0, 768.0)
R0, RMAX, RTOL = 1e-3, 80.0, 1e-12


def bump_s(r):
    t = (r - 1.75) / 1.25
    return math.exp(-1.0 / (1.0 - t * t)) if abs(t) < 1.0 else 0.0


def ureg_series(r, l, kap2, nterms=80):
    """r^(l+1) sum a_j r^j, a_0 = 1, j(j+2l+1) a_j = -2 a_{j-1} + kap2 a_{j-2}, and its derivative."""
    am2, am1 = 0.0, 1.0
    u, du = am1 * r ** (l + 1), (l + 1) * am1 * r**l
    for j in range(1, nterms):
        a = (-2.0 * am1 + kap2 * am2) / (j * (j + 2 * l + 1))
        u = u + a * r ** (l + 1 + j)
        du = du + (l + 1 + j) * a * r ** (l + j)
        am2, am1 = am1, a
    return u, du


class GreenReference:
    """chi = r (H_S - z)^{-1} g in the partial wave l, by Green's formula (no finite differences)."""

    def __init__(self, z, l):
        self.l = l
        L, kap2 = l * (l + 1), -2.0 * z
        self.kap2 = kap2

        def q(r):
            return L / (r * r) - 2.0 / r + kap2

        def rhs1(r, y):  # (u1, u1', I1), I1(r) = int_0^r u1 F
            return [y[1], q(r) * y[0], y[0] * (-2.0 * r * bump_s(r))]

        def rhs2(r, y):  # (u2, u2', I2), I2(r) = int_r^RMAX u2 F
            return [y[1], q(r) * y[0], -y[0] * (-2.0 * r * bump_s(r))]

        u, du = ureg_series(R0, l, kap2)
        self.s1 = solve_ivp(rhs1, (R0, 3.0), np.array([u, du, 0.0], dtype=complex), method="DOP853",
                            rtol=RTOL, atol=1e-30, max_step=0.005, dense_output=True)
        kinf = cmath.sqrt(q(RMAX))
        if kinf.real < 0:
            kinf = -kinf
        self.s2 = solve_ivp(rhs2, (RMAX, R0), np.array([1.0, -kinf, 0.0], dtype=complex), method="DOP853",
                            rtol=RTOL, atol=1e-300, max_step=0.005, dense_output=True)
        y1, y2 = self.s1.sol(1.0), self.s2.sol(1.0)
        self.W = y1[0] * y2[1] - y1[1] * y2[0]
        self.I1_3 = self.s1.sol(3.0)[2]      # F = 0 for r > 3
        self.I2_0 = self.s2.sol(0.5)[2]      # F = 0 for r < 0.5

    def __call__(self, r):
        r = np.asarray(r, dtype=float)
        out = np.zeros(r.shape, dtype=complex)
        a = r <= R0
        if np.any(a):
            u, _ = ureg_series(r[a], self.l, self.kap2)
            out[a] = u * self.I2_0 / self.W
        b = (r > R0) & (r < 3.0)
        if np.any(b):
            y1, y2 = self.s1.sol(r[b]), self.s2.sol(r[b])
            out[b] = (y2[0] * y1[2] + y1[0] * y2[2]) / self.W
        cc = r >= 3.0
        if np.any(cc):
            out[cc] = self.s2.sol(r[cc])[0] * self.I1_3 / self.W
        return out


def eps_pair(c, z, l, rh, chi, ref, gn):
    """eps(c) of test (A) of s04, with the finite-difference reference (exactly as in s04) and with ref."""
    S = s04.solve_resolvent(c, z, l, npts_per_wave=160, dx_cap=5e-4)
    rs = S["G"]["rs"]
    chi_x = np.interp(S["r"], rh, chi.real) + 1j * np.interp(S["r"], rh, chi.imag)
    diff2 = np.trapezoid(np.abs(S["psi"] - S["N"] * chi_x) ** 2, dx=S["dx"]) + S["tail2"]
    inner = np.trapezoid(np.abs(chi[rh < rs]) ** 2, rh[rh < rs]) if np.any(rh < rs) else 0.0
    e_fd = math.sqrt(diff2 + inner) / gn
    diff2 = np.trapezoid(np.abs(S["psi"] - S["N"] * ref(S["r"])) ** 2, dx=S["dx"]) + S["tail2"]
    rr = np.linspace(0.0, rs, 2001)[1:]
    inner = np.trapezoid(np.abs(ref(rr)) ** 2, rr)
    e_gr = math.sqrt(diff2 + inner) / gn
    return e_fd, e_gr


def main():
    t0 = time.time()
    rs768 = 2.0 / 768.0**2
    rf = np.arange(rs768, 79.9, 2.5e-5)
    print("Hydrogen reference of Table II (finite differences, step 2e-4, s04) against Green's formula (ODE)")
    print("L2(dr) norms on [r_s(768) = %.3e, 79.9]; the Green's-formula solution on a grid of step 2.5e-5" % rs768)
    worst_node = (0.0, None)
    worst_change = (0.0, None)
    digits_same = True
    for l, z in COLS:
        ref = GreenReference(z, l)
        chi_ref = ref(rf)
        nchi = math.sqrt(np.trapezoid(np.abs(chi_ref) ** 2, rf))
        rh, chi = s04.hydrogen_resolvent(z, l)
        gn = math.sqrt(np.trapezoid((rh * s04.bump(rh)) ** 2, rh))
        m = (rh > rs768) & (rh < 79.9)
        d_node = math.sqrt(np.trapezoid(np.abs(chi[m] - ref(rh[m])) ** 2, rh[m])) / nchi
        ci = np.interp(rf, rh, chi.real) + 1j * np.interp(rf, rh, chi.imag)
        d_used = math.sqrt(np.trapezoid(np.abs(ci - chi_ref) ** 2, rf)) / nchi
        if d_node > worst_node[0]:
            worst_node = (d_node, (l, z))
        print("\n  l=%d  z=%s   ||g|| = %.6f   ||chi|| = %.6f   chi(1) by Green's formula %.10f%+.10fi" % (
            l, z, gn, nchi, ref(np.array([1.0]))[0].real, ref(np.array([1.0]))[0].imag))
        print("     relative error of the reference at its grid points: %.2e" % d_node)
        print("     relative error as used by test (A) (interpolated, constant on [r_s, h)): %.2e" % d_used)
        for c in CS:
            e_fd, e_gr = eps_pair(c, z, l, rh, chi, ref, gn)
            change = abs(e_fd - e_gr) / e_gr
            same = ("%.2e" % e_fd) == ("%.2e" % e_gr)
            digits_same = digits_same and same
            if change > worst_change[0]:
                worst_change = (change, (l, z, c))
            print("     c=%3.0f  eps with the reference of the table %.6e   with Green's formula %.6e   "
                  "relative change %.2e   (printed %.2e and %.2e)" % (c, e_fd, e_gr, change, e_fd, e_gr))
            sys.stdout.flush()
    print("\nlargest relative error of the reference at its grid points: %.1e (l = %d, z = %s)"
          "  ->  'below 3e-8' of Appendix C: %s" % (
              worst_node[0], worst_node[1][0], worst_node[1][1], "CONFIRMED" if worst_node[0] < 3e-8 else "REFUTED"))
    print("largest relative change of the entries at alpha^-1 = 384 and 768: %.1e (l = %d, z = %s, c = %g)"
          "  ->  'up to 1e-3' of Appendix C: %s" % (
              worst_change[0], worst_change[1][0], worst_change[1][1], worst_change[1][2],
              "CONFIRMED" if worst_change[0] < 1e-3 else "REFUTED"))
    print("the three printed digits of these entries of Table II do not change: %s" % ("yes" if digits_same else "NO"))
    print("time: %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
