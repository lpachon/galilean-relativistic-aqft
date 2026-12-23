# Supports: Table I, last column, by direct evaluation of the closed form D_1(u) of
# Proposition 1; Sec. III C (agreement of the closed form with the column "to 5e-6"; Richardson
# extrapolation "to all its printed digits" of the column and "to 7e-7" of the closed form; "at most 5.3e-4")
# and the stars paragraph of Appendix C

"""s02c_D1_closed_form -- D_1(u) of Proposition 1 for the uniform-density star, from the closed forms
of Phi, k and Psi, independently of the symbolic expansion used by s02.

Units hbar = m = G = M = 1.  Spherical metric N_c^2 = 1 + 2 eps Phi + eps^2 Psi_c, h_c = delta + eps kap_c xhat xhat:
  r <= R:  Phi = -(3R^2 - r^2)/(2R^3),  kap = tr k = 2 r^2/R^3,  Psi = 3 (R^2 - r^2)^2/(4 R^6);
  r >= R:  Phi = -1/r,                  kap = 2/r,              Psi = 0.
For u = f(r) Y_lm, int f^2 r^2 dr = 1, L = l(l+1):
  D_1 = (1/2) int [ (Phi - kap/2) f'^2 + (Phi + kap/2) L f^2/r^2 ] r^2 dr        (gradient term)
        + int [ Psi/2 - Phi^2 + Phi kap/2 ] f^2 r^2 dr                           (potential term)
        - E int ( kap/2 - Phi ) f^2 r^2 dr                                       (measure term).
The Newtonian eigenvalue E is found by shooting (s02b.shoot at eps = 0); f and the integrals are obtained by
integrating the radial equation together with the integrands (DOP853), separately on each side of r = R,
from r = 1e-7 and from r_max to a matching point.
Checks: (1) the closed forms against the exact metric (differences must be O(eps));
        (2) the integrand on hydrogen (point mass): D_1 - E^2/2 must be the bracket of Eq. (27);
        (3) the eight coefficients against Table I, against s02 (6 decimals) and against the Richardson
            extrapolation (4 f(128) - f(64))/3 of the recorded output of s02b; and the Richardson
            extrapolation, rounded to the five decimals of Table I, against the column.
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp

import s02b_star_spectrum_shooting as s02b

ROWS = [(0.5, 0, 0), (0.5, 0, 1), (0.5, 1, 0), (0.5, 1, 1), (2.0, 0, 0), (2.0, 0, 1), (2.0, 1, 0), (2.0, 1, 1)]
TABLE_I = [-1.69701, -0.32051, -0.13189, -0.05059, -0.27641, -0.08970, -0.10076, -0.03953]      # last column
S02 = [-1.697008, -0.320509, -0.131886, -0.050592, -0.276410, -0.089702, -0.100755, -0.039529]  # s02 output
S02B_64 = [-1.69913574, -0.32087822, -0.13195991, -0.05061915, -0.27646515, -0.08972568, -0.10078775, -0.03954174]
S02B_128 = [-1.69753839, -0.32060122, -0.13190428, -0.05059853, -0.27642366, -0.08970775, -0.10076329, -0.03953254]


def Phi(r, R):
    return -(3 * R * R - r * r) / (2 * R**3) if r <= R else -1.0 / r


def kap(r, R):                       # tr k ;  k = kap xhat xhat
    return 2 * r * r / R**3 if r <= R else 2.0 / r


def Psi(r, R):
    return 0.75 * (R * R - r * r) ** 2 / R**6 if r <= R else 0.0


def integrands(r, f, fp, E, R, L):
    ph, ka, ps = Phi(r, R), kap(r, R), Psi(r, R)
    return [f * f * r * r,
            0.5 * (ph - 0.5 * ka) * fp * fp * r * r,
            0.5 * (ph + 0.5 * ka) * L * f * f,
            (0.5 * ps - ph * ph + 0.5 * ph * ka) * f * f * r * r,
            (0.5 * ka - ph) * f * f * r * r]


def rhs(r, y, E, R, L):              # y = (f, r^2 f', five integrals)
    f, fp = y[0], y[1] / (r * r)
    return [fp, (L + 2.0 * r * r * (Phi(r, R) - E)) * f] + integrands(r, f, fp, E, R, L)


def integrate(y0, a, b, E, R, L, rtol=1e-12):
    pts = [a] + ([R] if min(a, b) < R < max(a, b) else []) + [b]
    y = np.array(y0, dtype=float)
    atol = np.array([1e-30, 1e-30] + [1e-25] * 5)
    for u, v in zip(pts, pts[1:]):
        y = solve_ivp(rhs, (u, v), y, method="DOP853", rtol=rtol, atol=atol, args=(E, R, L)).y[:, -1]
    return y


def d1_closed_form(R, l, n):
    L = l * (l + 1)
    rm = 1.0 if l == 0 else 3.0
    lv = [s02b.fd_levels(0.0, R, l, h) for h in (2e-3, 1e-3)]
    E = s02b.shoot((4 * lv[1][n] - lv[0][n]) / 3, 0.0, R, l, rm)
    r0 = 1e-7
    yl = integrate([r0**l, l * r0 ** (l + 1)] + [0.0] * 5, r0, rm, E, R, L)
    kp = math.sqrt(-2.0 * E)
    rmax = rm + 45.0 / kp
    yr = integrate([1.0, -kp * rmax * rmax] + [0.0] * 5, rmax, rm, E, R, L)
    sc = yl[0] / yr[0] if abs(yl[0]) >= abs(yl[1]) else yl[1] / yr[1]
    mism = (yl[0] * yr[1] - yl[1] * yr[0]) / (math.hypot(yl[0], yl[1]) * math.hypot(yr[0], yr[1]))
    I = yl[2:] - sc * sc * yr[2:]            # the inward integration accumulates minus the integrals
    nrm, g1, g2, bb, cc = I
    grad, pot, meas = (g1 + g2) / nrm, bb / nrm, -E * cc / nrm
    return E, grad, pot, meas, grad + pot + meas, mism


def check_metric():
    print("(1) closed forms against the exact interior metric: max |Psi_c - Psi| / eps and max |kap_c - kap| / eps")
    for R in (0.5, 2.0):
        for eps in (1e-2, 1e-3):
            a = 2 * eps / R
            dpsi = dk = 0.0
            for r in np.linspace(0.02 * R, R, 50):
                x = a * r * r / (R * R)
                Nm1 = 1.5 * s02b._sqrt1m_minus1(a) - 0.5 * s02b._sqrt1m_minus1(x)
                Phic = Nm1 * (2.0 + Nm1) / (2 * eps)
                dpsi = max(dpsi, abs(2 * (Phic - Phi(r, R)) / eps - Psi(r, R)))
                dk = max(dk, abs(x / (1.0 - x) / eps - kap(r, R)))
            print("    R = %.1f  eps = %.0e:  %.4f   %.4f" % (R, eps, dpsi / eps, dk / eps))
    print("    (confirmed if the two values of eps give nearly the same numbers for each R)")


def check_hydrogen():
    print("(2) integrand on hydrogen (Phi = -1/r, kap = 2/r, Psi = 0): D_1 - E^2/2 against the bracket of Eq. (27)")
    s2, s6 = math.sqrt(2.0), math.sqrt(6.0)
    cases = {(1, 0): (lambda r: 2 * math.exp(-r), lambda r: -2 * math.exp(-r)),
             (2, 0): (lambda r: (2 - r) * math.exp(-r / 2) / (2 * s2), lambda r: (r - 4) * math.exp(-r / 2) / (4 * s2)),
             (2, 1): (lambda r: r * math.exp(-r / 2) / (2 * s6), lambda r: (1 - r / 2) * math.exp(-r / 2) / (2 * s6))}
    worst = 0.0
    for (n, l), (f, fp) in cases.items():
        E, L = -0.5 / n**2, l * (l + 1)
        vals = [quad(lambda r, j=j: integrands(r, f(r), fp(r), E, 0.0, L)[j], 0.0, 80.0 * n, epsabs=1e-13,
                     epsrel=1e-12, limit=400)[0] for j in range(5)]
        D1 = (vals[1] + vals[2] + vals[3] - E * vals[4]) / vals[0]
        exact = -1.0 / (8 * n**4) + (2.0 / n - 6.0 / (2 * l + 1)) / n**3
        worst = max(worst, abs(D1 - E * E / 2 - exact))
        print("    (n,l) = (%d,%d): norm %.10f   D_1 - E^2/2 = %+.10f   bracket = %+.10f" % (
            n, l, vals[0], D1 - E * E / 2, exact))
    print("    largest difference %.1e  (confirmed if < 1e-9)" % worst)


def main():
    check_metric()
    check_hydrogen()
    print("(3) closed form D_1(u) for the uniform-density star")
    print("# R l n_r  E  gradient  potential  measure  D_1  D_1-E^2/2 | Table I  diff | s02  diff | Richardson  diff"
          " | f(128)-coef | mismatch")
    dT = dS = dR = d128 = dRT = 0.0
    same_digits = 0
    for i, (R, l, n) in enumerate(ROWS):
        E, grad, pot, meas, D1, mism = d1_closed_form(R, l, n)
        coef = D1 - E * E / 2
        rich = (4 * S02B_128[i] - S02B_64[i]) / 3
        dT, dS = max(dT, abs(coef - TABLE_I[i])), max(dS, abs(coef - S02[i]))
        dR, d128 = max(dR, abs(coef - rich)), max(d128, abs(S02B_128[i] - coef))
        dRT = max(dRT, abs(rich - TABLE_I[i]))
        same_digits += abs(round(rich, 5) - TABLE_I[i]) < 1e-9
        print("%.1f %d %d  %.10f  %+.8f %+.8f %+.8f  %+.8f  %+.8f | %+.5f %.1e | %+.6f %.1e | %+.8f %.1e | %.1e | %.0e" % (
            R, l, n, E, grad, pot, meas, D1, coef, TABLE_I[i], abs(coef - TABLE_I[i]), S02[i], abs(coef - S02[i]),
            rich, abs(coef - rich), abs(S02B_128[i] - coef), abs(mism)))
    verdict = lambda ok: "CONFIRMED" if ok else "REFUTED"
    print("max |closed form - Table I column|      = %.1e   (text: 'to 5e-6'; CONFIRMED if <= 5e-6): %s" % (
        dT, verdict(dT <= 5e-6)))
    print("max |closed form - s02 (6 decimals)|    = %.1e" % dS)
    print("max |closed form - Richardson(64,128)|  = %.1e   (text: 'to 7e-7'; CONFIRMED if < 7e-7): %s" % (
        dR, verdict(dR < 7e-7)))
    print("Richardson(64,128) rounded to 5 decimals equals the Table I column in %d of %d rows; "
          "max |Richardson - Table I column| = %.1e   (text: 'to all its printed digits'): %s" % (
              same_digits, len(ROWS), dRT, verdict(same_digits == len(ROWS))))
    print("max |c^2(E(c)-E) at c=128 - closed form| = %.1e   (text: 'at most 5.3e-4')" % d128)


if __name__ == "__main__":
    main()
