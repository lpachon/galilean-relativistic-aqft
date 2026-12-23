"""s02b — Table I recomputed on a c-independent footing.

s02 discretized S_c in the Liouville variable rho(r), which depends on c; the stellar surface r = R
moves relative to the rho grid as c changes, so the discretization errors of E(c) and E do not
cancel in E(c) - E, and c^2 [E(c) - E] inherits them multiplied by c^2 (about 3e-3 at c = 128 for
the compact star).  Here both E(c) and E are computed by shooting in r, with an eighth-order
Runge-Kutta method at relative tolerance 1e-13, integrating separately on each side of r = R where
the coefficients are smooth.  The eigenvalue error is ~1e-12, i.e. ~2e-8 in c^2 [E(c) - E] at
c = 128.  As an independent check, a cell-centred finite-difference scheme in r with the grid
aligned at r = R (the same grid for every c), extrapolated in the mesh size, is also printed.

Radial problem (hbar = m = G = M = 1, u = f(r) Y_lm), from the form of S_c on K_c:
  -(1/2) (p f')' + Q f = s w f,   p = N e^{-lam} r^2,  w = r^2 / (N e^{-lam}),
  Q = w [ N^2 l(l+1) / (2 r^2) + Phi_c ],   Phi_c = (N^2 - 1) c^2 / 2,
with the uniform-density star of s02:
  r <= R: N = 3/2 sqrt(1-a) - 1/2 sqrt(1 - a r^2/R^2),  e^{-lam} = sqrt(1 - a r^2/R^2),  a = 2/(c^2 R);
  r >= R: N = e^{-lam} = sqrt(1 - 2/(c^2 r))   (Phi_c = -1/r exactly).
E(c) = F_c(s) = c^2 (sqrt(1 + 2 s / c^2) - 1), evaluated as 2 s / (1 + sqrt(1 + 2 s / c^2)): the first
form loses digits by cancellation (up to ~2e-8 in c^2 [E(c) - E] at c = 128), the second does not; and
c^2 [E(c) - E] is evaluated as c^2 (s_c - s_0) - 2 s_c^2 / (1 + sqrt(1 + 2 s_c / c^2))^2.
The eigenvalue error delta_s is measured, not assumed: each s_c is recomputed with another matching
point and with relative tolerance 1e-11, and the largest change is printed with 2 c^2 delta_s.  The
error of E = s(inf) is measured in the same way and printed too; it does not exceed delta_s, so that
2 c^2 delta_s bounds the effect of both errors on c^2 [E(c) - E].
"""
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def _sqrt1m_minus1(x):
    """sqrt(1 - x) - 1 without cancellation."""
    return -x / (1.0 + math.sqrt(1.0 - x))


def coeffs(r, eps, R, L):
    if eps == 0.0:
        Phic = -(3 * R * R - r * r) / (2 * R**3) if r <= R else -1.0 / r
        return r * r, r * r, r * r * (L / (2 * r * r) + Phic)
    if r <= R:
        a = 2 * eps / R
        x = a * r * r / (R * R)
        eml = math.sqrt(1.0 - x)
        Nm1 = 1.5 * _sqrt1m_minus1(a) - 0.5 * _sqrt1m_minus1(x)
        N = 1.0 + Nm1
        Phic = Nm1 * (N + 1.0) / (2 * eps)
    else:
        N = eml = math.sqrt(1.0 - 2 * eps / r)
        Phic = -1.0 / r
    g = N * eml
    p, w = g * r * r, r * r / g
    return p, w, w * (N * N * L / (2 * r * r) + Phic)


def integrate(y0, a, b, s, eps, R, L, rtol=1e-13):
    """Integrate y = (f, p f') from a to b, splitting at r = R."""
    def rhs(r, y):
        p, w, Q = coeffs(r, eps, R, L)
        return [y[1] / p, 2.0 * (Q - s * w) * y[0]]
    pts = [a] + ([R] if min(a, b) < R < max(a, b) else []) + [b]
    y = list(y0)
    for u, v in zip(pts, pts[1:]):
        sol = solve_ivp(rhs, (u, v), y, method="DOP853", rtol=rtol, atol=1e-30)
        y = sol.y[:, -1]
    return y


def mismatch(s, eps, R, l, rm, rtol=1e-13):
    L = l * (l + 1)
    r0 = 1e-7
    p0, _, _ = coeffs(r0, eps, R, L)
    yl = integrate([r0**l, p0 * l * r0 ** (l - 1) if l > 0 else 0.0], r0, rm, s, eps, R, L, rtol)
    kap = math.sqrt(-2.0 * s)
    rmax = rm + 45.0 / kap
    pmx, _, _ = coeffs(rmax, eps, R, L)
    yr = integrate([1.0, -kap * pmx], rmax, rm, s, eps, R, L, rtol)
    return (yl[0] * yr[1] - yl[1] * yr[0]) / (math.hypot(*yl) * math.hypot(*yr))


def shoot(s_guess, eps, R, l, rm, half=2e-4, rtol=1e-13):
    a, b = s_guess - half, s_guess + half
    fa, fb = mismatch(a, eps, R, l, rm, rtol), mismatch(b, eps, R, l, rm, rtol)
    if fa * fb > 0:
        raise RuntimeError("no sign change in [%g, %g]" % (a, b))
    return brentq(mismatch, a, b, args=(eps, R, l, rm, rtol), xtol=1e-15, rtol=1e-15, maxiter=200)


def fd_levels(eps, R, l, h, rmax=110.0, nlev=2):
    """Cell-centred finite differences in r; faces at k h, R on a face, zero flux at r = 0."""
    L = l * (l + 1)
    M = int(round(rmax / h))
    faces = np.arange(M + 1) * h
    cent = (np.arange(M) + 0.5) * h
    pf = np.array([coeffs(max(x, 1e-300), eps, R, L)[0] if x > 0 else 0.0 for x in faces])
    cw = np.array([coeffs(x, eps, R, L) for x in cent])
    w, Q = cw[:, 1], cw[:, 2]
    diag = ((pf[1:] + pf[:-1]) / (2 * h * h) + Q) / w
    off = -pf[1:-1] / (2 * h * h) / np.sqrt(w[1:] * w[:-1])
    return eigh_tridiagonal(diag, off, select="i", select_range=(0, nlev - 1), eigvals_only=True)


def Fc(s, c):
    """c^2 (sqrt(1 + 2 s / c^2) - 1) without cancellation."""
    return 2.0 * s / (1.0 + math.sqrt(1.0 + 2.0 * s / (c * c)))


if __name__ == "__main__":
    cs = [16.0, 32.0, 64.0, 128.0]
    delta = {c: 0.0 for c in [math.inf] + cs}
    fd_h = [2e-3, 1e-3]
    print("# R l n_r  E=s(inf)  then c^2[E(c)-E] for c = " + " ".join("%g" % c for c in cs)
          + "   (shooting; FD-Richardson in brackets)")
    for R in (0.5, 2.0):
        for l in (0, 1):
            rm = 1.0 if l == 0 else 3.0
            fd = {}
            for c in [math.inf] + cs:
                eps = 0.0 if math.isinf(c) else 1.0 / (c * c)
                lv = [fd_levels(eps, R, l, h) for h in fd_h]
                fd[c] = (4 * lv[1] - lv[0]) / 3
            for n in (0, 1):
                s0 = shoot(fd[math.inf][n], 0.0, R, l, rm)
                out = ["%.1f %d %d  %.10f" % (R, l, n, s0)]
                for s_alt in (shoot(fd[math.inf][n], 0.0, R, l, 0.8 if l == 0 else 2.5),
                              shoot(fd[math.inf][n], 0.0, R, l, rm, rtol=1e-11)):
                    delta[math.inf] = max(delta[math.inf], abs(s_alt - s0))
                for c in cs:
                    sc = shoot(fd[c][n], 1.0 / (c * c), R, l, rm)
                    co = c * c * (sc - s0) - 2.0 * sc * sc / (1.0 + math.sqrt(1.0 + 2.0 * sc / (c * c))) ** 2
                    eps_c = 1.0 / (c * c)
                    for s_alt in (shoot(fd[c][n], eps_c, R, l, 0.8 if l == 0 else 2.5),
                                  shoot(fd[c][n], eps_c, R, l, rm, rtol=1e-11)):
                        delta[c] = max(delta[c], abs(s_alt - sc))
                    co_fd = c * c * (Fc(fd[c][n], c) - fd[math.inf][n])
                    out.append("%+.8f [%+.6f]" % (co, co_fd))
                print("  ".join(out))
                sys.stdout.flush()

    print("# eigenvalue error delta_s = max |s_c(other matching point, or rtol 1e-11) - s_c| over the rows")
    for c in cs:
        print("c = %3g:  delta_s = %.1e   2 c^2 delta_s = %.1e" % (c, delta[c], 2 * c * c * delta[c]))
    print("E = s(inf), changed in the same way:  %.1e" % delta[math.inf])
