"""s03d — The continued fraction of s03c in arbitrary precision (mpmath).

For (n,l) = (3,2) at alpha = 0.06 the width gives Im(q)/|q| ~ 3e-17, below double-precision
epsilon, and the secant iteration of s03c stops on |dq| < 1e-16 |q| before Im(q) has converged.
This script redoes the root search at 40 significant digits, starting from the real part of the
s03c root, and stops on |dq| < 1e-32 |q|.  It also recomputes points that double precision
resolves, as a cross-check of s03c.

The recurrence coefficients of s03_leaver_coeffs.txt, divided by q^2, are quadratic in k:
  alpha_k = (k+1)(k+1-4iw),
  beta_k  = -2k^2 + k(6q + 8iw - 2 - 2w^2/q) + [-l(l+1) - 4q^2 - 12iqw + 3q + 12w^2 + 4iw - 1 + 4iw^3/q - w^2/q],
  gamma_k = k^2 + k(-2q - 4iw + 2w^2/q) + [q^2 + 4iqw - 6w^2 - 4iw^3/q + w^4/q^2].
"""
import sys
import time

import mpmath as mp

mp.mp.dps = 40
I = mp.mpc(0, 1)


def resid_q(q, mu, l, N):
    w = mp.sqrt(mu * mu - q * q)
    b1 = 6 * q + 8 * I * w - 2 - 2 * w * w / q
    b0 = -l * (l + 1) - 4 * q * q - 12 * I * q * w + 3 * q + 12 * w * w + 4 * I * w - 1 + 4 * I * w**3 / q - w * w / q
    g1 = -2 * q - 4 * I * w + 2 * w * w / q
    g0 = q * q + 4 * I * q * w - 6 * w * w - 4 * I * w**3 / q + w**4 / (q * q)
    a1 = -4 * I * w
    R = mp.mpc(0)
    for k in range(N, 0, -1):
        A = (k + 1) * (k + 1 + a1)
        B = (-2 * k + b1) * k + b0
        C = (k + g1) * k + g0
        R = -C / (B + A * R)
    return b0 + (1 + a1) * R


def solve_q(alpha, n, l, N, q0, tol=mp.mpf("1e-32")):
    mu = mp.mpf(alpha)
    qa = mp.mpc(q0)
    qb = qa * (1 + mp.mpf("1e-8")) + I * mp.mpf("1e-22") * abs(qa)
    fa, fb = resid_q(qa, mu, l, N), resid_q(qb, mu, l, N)
    for _ in range(60):
        qc = qb - fb * (qb - qa) / (fb - fa)
        qa, fa = qb, fb
        qb, fb = qc, resid_q(qc, mu, l, N)
        if abs(qb - qa) < tol * abs(qb):
            break
    return qb, mp.sqrt(mu * mu - qb * qb)


def C_nl(n, l):
    f = mp.factorial
    return (mp.mpf(2) ** (4 * l + 1) * f(n + l) / (mp.mpf(n) ** (2 * l + 4) * f(n - l - 1))
            * (f(l) / (f(2 * l) * f(2 * l + 1))) ** 2)


def gamma_baumann(alpha, n, l, w):
    g = mp.mpf(1)
    for kk in range(1, l + 1):
        g *= kk * kk + (4 * w) ** 2
    return 4 * C_nl(n, l) * g * (-w) * mp.mpf(alpha) ** (4 * l + 5)


if __name__ == "__main__":
    # start values: real parts of the s03c roots, q = -sqrt(mu^2 - w^2)
    scan = [((2, 1), 0.02, 0.99994997872957), ((3, 2), 0.06, 0.99979972319813),
            ((3, 2), 0.08, 0.99964356762839), ((3, 2), 0.10, 0.99944229750243)]
    only = sys.argv[1:]
    print("# (n,l) alpha N  Re(w)/mu  Im(w)/mu  Im/Gamma_Baumann  E=(Re w/mu-1)/a^2  |dq(2N)|/|q|  seconds")
    for (n, l), a, rew in scan:
        if only and "%d%d_%g" % (n, l, a) not in only:
            continue
        t0 = time.time()
        mu = mp.mpf(a)
        N = int(min(3.0e6, max(4.0e4, 60.0 * n / a**2)))
        q0 = -mp.sqrt(mu * mu - (mu * mp.mpf(rew)) ** 2)
        q, w = solve_q(a, n, l, N, q0)
        q2, w2 = solve_q(a, n, l, 2 * N, q)
        E = (w.real / mu - 1) / mp.mpf(a) ** 2
        gb = gamma_baumann(a, n, l, w.real)
        print("(%d,%d) %.3f %7d %s %s %s %s %s %.0f" % (
            n, l, a, N, mp.nstr(w.real / mu, 16), mp.nstr(w.imag / mu, 10), mp.nstr(w.imag / gb, 6),
            mp.nstr(E, 9), mp.nstr(abs(q2 - q) / abs(q), 2), time.time() - t0))
        sys.stdout.flush()
