"""s03c — Leaver's continued fraction (coefficients from s03_leaver_recurrence.py), solved for
q = -sqrt(mu^2 - w^2) instead of w,
which removes the cancellation mu^2 - w^2 ~ alpha^2 mu^2 and lets double precision resolve
Im(w)/mu down to ~1e-18 relative.  Used to reach the asymptotic regime for l = 1, 2, where the
width scales as alpha^{4l+5} only for small alpha.

Checks: ratio Im(w)/Gamma_Baumann(a=0) -> 1 and local exponent of Im(w)/mu in alpha -> 4l+5, as printed
(the last column of Table III; Im w itself, in M = 1 units, is ∝ alpha^{4l+6}).

Limitation: the resolution refers to Im(w)/mu; what the root search resolves is Im(q)/|q|, which is
larger by n^2/alpha^2.  For (3,2) at alpha = 0.06 and 0.08, Im(q)/|q| ~ 3e-17 and 7e-16, at the
rounding level, and the widths printed here are off by 11% and 1.3%.  s03d redoes those points
with 40 significant digits; Table III of the paper uses s03d for (3,2).
"""
import math
import sys

import numpy as np
import sympy as sp

coef = {}
with open("s03_leaver_coeffs.txt") as f:
    for line in f:
        s_, ex = line.strip().split("|")
        coef[int(s_)] = ex
k_, q_, w_, l_ = sp.symbols("k q w l")
fa_np = sp.lambdify((k_, q_, w_, l_), sp.sympify(coef[1]) / q_**2, "numpy")
fb_np = sp.lambdify((k_, q_, w_, l_), sp.sympify(coef[0]) / q_**2, "numpy")
fg_np = sp.lambdify((k_, q_, w_, l_), sp.sympify(coef[-1]) / q_**2, "numpy")


def resid_q(q, mu, l, N):
    q = complex(q)
    w = np.sqrt(complex(mu * mu - q * q))
    ks = np.arange(1, N + 1, dtype=float)
    A, B, Cg = fa_np(ks, q, w, l), fb_np(ks, q, w, l), fg_np(ks, q, w, l)
    R = 0j
    for kk in range(N - 1, -1, -1):
        R = -Cg[kk] / (B[kk] + A[kk] * R)
    return complex(fb_np(0.0, q, w, l) + fa_np(0.0, q, w, l) * R)


def solve_q(alpha, n, l, N, q0):
    mu = alpha
    qa = complex(q0)
    qb = qa * (1 + 1e-6) + 1e-12j * abs(qa)
    fa, fb = resid_q(qa, mu, l, N), resid_q(qb, mu, l, N)
    for _ in range(200):
        if fb == fa:
            break
        qc = qb - fb * (qb - qa) / (fb - fa)
        qa, fa = qb, fb
        qb, fb = qc, resid_q(qc, mu, l, N)
        if abs(qb - qa) < 1e-16 * abs(qb):
            break
    return qb, np.sqrt(complex(mu * mu - qb * qb))


def C_nl(n, l):
    return (2 ** (4 * l + 1) * math.factorial(n + l) / (n ** (2 * l + 4) * math.factorial(n - l - 1))
            * (math.factorial(l) / (math.factorial(2 * l) * math.factorial(2 * l + 1))) ** 2)


def gamma_baumann(alpha, n, l, w):
    g = 1.0
    for kk in range(1, l + 1):
        g *= kk * kk + (4.0 * w) ** 2
    return 4.0 * C_nl(n, l) * g * (-w) * alpha ** (4 * l + 5)


if __name__ == "__main__":
    scan = {(1, 0): [0.01, 0.02, 0.04], (2, 1): [0.02, 0.03, 0.04, 0.06, 0.08],
            (3, 1): [0.03, 0.04, 0.06], (3, 2): [0.06, 0.08, 0.1, 0.12, 0.15]}
    print("# (n,l) alpha N  Re(w)/mu  Im(w)/mu  Im/Gamma_Baumann  local_exponent(Im w/mu)  E=(Re w/mu-1)/a^2  FS_num  FS_pred  |dq(2N)|/|q|")
    for (n, l), als in scan.items():
        prev = None
        for a in als:
            mu = a
            N = int(min(3.0e6, max(4.0e4, 60.0 * n / a**2)))
            q0 = -mu * a / n
            q, w = solve_q(a, n, l, N, q0)
            q2, w2 = solve_q(a, n, l, 2 * N, q)
            E = (w.real / mu - 1) / a**2
            fsn = (E + 1 / (2 * n * n)) / a**2
            fsp = -1 / (8 * n**4) + (-6 / (2 * l + 1) + 2 / n) / n**3
            gb = gamma_baumann(a, n, l, w.real)
            loc = float("nan")
            if prev is not None:
                loc = math.log(abs(w.imag / mu) / prev[1]) / math.log(a / prev[0])
            prev = (a, abs(w.imag / mu))
            print("(%d,%d) %.3f %7d %.14f %+.6e %.4f %s %+.7f %+.5f %+.5f %.1e" % (
                n, l, a, N, w.real / mu, w.imag / mu, w.imag / gb,
                ("%.3f" % loc) if loc == loc else "  -  ", E, fsn, fsp, abs(q2 - q) / abs(q)))
            sys.stdout.flush()
        print("   expected local exponent of Im(w)/mu:", 4 * l + 5)
