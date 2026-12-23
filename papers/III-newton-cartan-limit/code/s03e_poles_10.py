# Supports: Sec. IV B, last paragraph: "the (1,0) resonances at these values of c,
# computed with the continued fraction of the next subsection ... give -0.546665 and 1.5257e-2 at c = 10, and
# -0.510620 and 1.2367e-3 at c = 20"; Sec. IV C: the Lorentzians "agree in position and width
# with the (1,0) poles ... to 0.1%"; and the values of w/mu embedded
# in s04_schwarzschild_resolvent.py (dict 'leaver'); Sec. IV B also quotes the pole at c = 5 (alpha = 0.2):
# Re s = -0.608, |Im s| = 0.181, the reason why no fit is made there.  The Lorentzian fits at c = 10 and 20
# are those of s07_spectral_density_fit.py; the c = 5 fit of s04 (part B) is not used in the paper.

"""s03e_poles_10 -- (n,l) = (1,0) quasi-bound poles at alpha = 0.05, 0.1 (and 0.2) by Leaver's continued
fraction solved for q = -sqrt(mu^2 - w^2), as in s03c, by continuation in alpha from alpha = 0.04
(a row of Table III, used as an in-script check).

Units G = c = hbar = 1, M = 1, mu = alpha.  Recurrence (s03_leaver_coeffs.txt divided by q^2):
  alpha_k = (k+1)(k+1-4iw),
  beta_k  = -2k^2 + k(6q+8iw-2-2w^2/q) - l(l+1) - 4q^2 - 12iqw + 3q + 12w^2 + 4iw - 1 + 4iw^3/q - w^2/q,
  gamma_k = (k - (q+iw)^2/q)^2.
Root condition: beta_0 + alpha_0 R_1 = 0, R_k = -gamma_k / (beta_k + alpha_k R_{k+1}); gamma_0 is not used.
Conversion (energies in units m c^2 alpha^2, c = 1/alpha): z_P = c^2 (w/mu - 1), s = z_P + z_P^2/(2 c^2).
Option --mp: refine the roots with mpmath at 30 digits.
"""
import cmath
import math
import sys

import numpy as np

LEAVER_IN_S04 = {5: 0.975404196253 - 7.4360e-03j, 10: 0.994518336078 - 1.5341e-04j,
                 20: 0.998722634997 - 3.0958e-06j}
LORENTZ = {5: (-0.396943, 5.1641e-01), 10: (-0.546304, 1.5265e-02), 20: (-0.510618, 1.2367e-03)}
LORENTZ_SOURCE = {5: "s04, part B (recorded; not used in the paper)", 10: "s07", 20: "s07"}
TABLE_III_004 = 0.99918899638328 - 9.476398E-07j   # s03c, (1,0), alpha = 0.04


def resid_q(q, mu, l, N):
    q = complex(q)
    w = cmath.sqrt(mu * mu - q * q)
    k = np.arange(0, N + 1, dtype=float)
    a = ((k + 1.0) * (k + 1.0 - 4j * w)).tolist()
    b = (-2.0 * k * k + k * (6.0 * q + 8j * w - 2.0 - 2.0 * w * w / q)
         - l * (l + 1) - 4.0 * q * q - 12j * q * w + 3.0 * q + 12.0 * w * w + 4j * w - 1.0
         + 4j * w**3 / q - w * w / q).tolist()
    g = ((k - (q + 1j * w) ** 2 / q) ** 2).tolist()
    R = 0j
    for j in range(N, 0, -1):
        R = -g[j] / (b[j] + a[j] * R)
    return b[0] + a[0] * R


def solve_q(mu, l, N, q0):
    qa = complex(q0)
    qb = qa * (1 + 1e-6) + 1e-12j * abs(qa)
    fa, fb = resid_q(qa, mu, l, N), resid_q(qb, mu, l, N)
    for _ in range(200):
        if fb == fa:
            break
        qc = qb - fb * (qb - qa) / (fb - fa)
        qa, fa = qb, fb
        qb, fb = qc, resid_q(qc, mu, l, N)
        if abs(qb - qa) < 1e-15 * abs(qb):
            break
    return qb, cmath.sqrt(mu * mu - qb * qb)


def refine_mp(a, l, N, q_start, dps=30):
    import mpmath as mp
    mp.mp.dps = dps
    I, mu = mp.mpc(0, 1), mp.mpf(a)

    def resid(q):
        w = mp.sqrt(mu * mu - q * q)
        d = (q + I * w) ** 2 / q
        b1 = 6 * q + 8 * I * w - 2 - 2 * w * w / q
        b0 = (-l * (l + 1) - 4 * q * q - 12 * I * q * w + 3 * q + 12 * w * w + 4 * I * w - 1
              + 4 * I * w**3 / q - w * w / q)
        R = mp.mpc(0)
        for k in range(N, 0, -1):
            R = -((k - d) ** 2) / ((-2 * k + b1) * k + b0 + (k + 1) * (k + 1 - 4 * I * w) * R)
        return b0 + (1 - 4 * I * w) * R

    qa = mp.mpc(q_start)
    qb = qa * (1 + mp.mpf("1e-10"))
    fa, fb = resid(qa), resid(qb)
    for _ in range(40):
        qc = qb - fb * (qb - qa) / (fb - fa)
        qa, fa = qb, fb
        qb, fb = qc, resid(qc)
        if abs(qb - qa) < mp.mpf("1e-25") * abs(qb):
            break
    return complex(mp.sqrt(mu * mu - qb * qb) / mu)


def main():
    n, l = 1, 0
    print("(1,0) quasi-bound poles of the massive scalar field on Schwarzschild, continued fraction in q")
    print("# alpha  N  Re(w)/mu  Im(w)/mu  |dq(2N)|/|q|  -Im(w)/Gamma")
    q, prev, res = None, None, {}
    for a in (0.04, 0.05, 0.07, 0.10, 0.14, 0.20):
        mu = a
        N = int(min(3.0e6, max(4.0e4, 60.0 * n / a**2)))
        q0 = -mu * a / n if q is None else q * (a / prev) ** 2
        q, w = solve_q(mu, l, N, q0)
        q2, _ = solve_q(mu, l, 2 * N, q)
        gam = 8.0 * w.real * a**5                      # 4 C_10 Re(w) alpha^5, C_10 = 2
        res[a] = (q, w / mu, N)
        prev = a
        print("  %.2f %6d  %.12f  %+.6e  %.1e  %.4f" % (a, N, (w / mu).real, (w / mu).imag,
                                                       abs(q2 - q) / abs(q), -w.imag / gam))
        sys.stdout.flush()
    d = res[0.04][1] - TABLE_III_004
    print("check against Table III, (1,0), alpha = 0.04: |d Re| = %.1e, |d Im|/|Im| = %.1e  (expected < 1e-13, < 1e-6)"
          % (abs(d.real), abs(d.imag) / abs(TABLE_III_004.imag)))
    for a in (0.20, 0.10, 0.05):
        c = int(round(1.0 / a))
        q, wm, N = res[a]
        if "--mp" in sys.argv:
            wmp = refine_mp(a, l, N, q)
            print("alpha = %.2f: mpmath (30 digits) w/mu = %.14f %+.8e i ; double differs by %.1e"
                  % (a, wmp.real, wmp.imag, abs(wmp - wm)))
        zP = c * c * (wm - 1.0)
        s = zP + zP * zP / (2.0 * c * c)
        emb = LEAVER_IN_S04[c]
        cen, hw = LORENTZ[c]
        print("alpha = %.2f (c = %d):" % (a, c))
        print("   w/mu = %.12f %+.4e i   [embedded in s04: %.12f %+.4e i ; |d Re| = %.1e, |d Im|/|Im| = %.1e]"
              % (wm.real, wm.imag, emb.real, emb.imag, abs(wm.real - emb.real),
                 abs(wm.imag - emb.imag) / abs(emb.imag)))
        print("   resonance of P_c: z = %.9f %+.6e i ;  of S_c: Re s = %.6f, |Im s| = %.4e" % (
            zP.real, zP.imag, s.real, abs(s.imag)))
        print("   Lorentzian fit of %s: centre %.6f, HWHM %.4e ;  relative differences: "
              "position %.1e, width %.1e, shift from E_1 = -1/2 %.1e" % (
                  LORENTZ_SOURCE[c], cen, hw, abs(cen - s.real) / abs(s.real), abs(hw - abs(s.imag)) / abs(s.imag),
                  abs((cen + 0.5) - (s.real + 0.5)) / abs(s.real + 0.5)))
    q, wm, _ = res[0.10]
    w = wm * 0.10
    print("controls replacing the last line of s03: alpha_{-1} = %s (must be 0);  gamma_0 = %.4f%+.4fi (not 0, unused);"
          "  |gamma_1| = %.4f  vs 4 alpha^2 = %.4f (near-termination at the hydrogenic level)" % (
              abs((-1.0 + 1.0) * (-1.0 + 1.0 - 4j * w)), (((q + 1j * w) ** 2 / q) ** 2).real,
              (((q + 1j * w) ** 2 / q) ** 2).imag, abs((1.0 - (q + 1j * w) ** 2 / q) ** 2), 4 * 0.10**2))
    print("Statements of paper III supported: Re s, |Im s| = -0.546665, 1.5257e-2 (c = 10) and -0.510620, 1.2367e-3"
          " (c = 20); agreement with the Lorentzians to 0.1% in position and width.")


if __name__ == "__main__":
    main()
