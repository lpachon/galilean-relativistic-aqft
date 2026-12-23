# Supports: Lemma 3 and Appendix A of paper IV: closed form of A(xi),
# origin of the drift of the ratios in part (d) of s05, and the short-time diffracted term of K1.
"""s05b — checks of the closed form A(xi) = (4 pi/rho) ln((xi_>+1)/(xi_>-1)), xi_> = max(xi, xi0).

Run in the folder of s05_coulomb_diffraction.py:   python s05b_coulomb_closed_form.py [--skip-v0]
(A) closed form against the recorded output of s05 (values, jump, emulated one-sided fits);
(B) independent adaptive quadrature of A(xi) at six values of xi away from xi0;
(C) part (d) of s05 recomputed: V0 = tabulated A (as s05), V1 = closed-form A on the same Simpson grid,
    V2 = closed-form A with the integration split at xi0;
(D) the diffracted term of the first-order propagator K1 against its leading short-time form.
Units hbar = m = 1, Z = 1.
"""
import argparse
import numpy as np
from scipy import integrate

import s05_coulomb_diffraction as s05

SIGMA = 0.05
REC = dict(  # recorded output of s05 (s05_coulomb_diffraction.out)
    A_left=12.952565, A_right=12.952563, dA_left=-0.00134, dA_right=-4.06709, jump_fit=-4.06575,
    jump_pred=-4.06897, amp=11.6480,
    k=[20.0, 40.0, 80.0, 160.0],
    k2F_C=[22.9896, 12.4806, 10.9402, 11.5162],
    k2F_reg=[20.5928, 3.6294, 3.1652, 0.1450],
    k2diff=[6.9671, 11.3243, 11.5880, 11.4199],
    pred=[6.9719, 11.3454, 11.6480, 11.6480],
)


def Q(xi):
    xi = np.asarray(xi, dtype=float)
    return np.log((xi + 1.0) / (xi - 1.0))


def A_closed(xi, rho, xi0):
    return 4.0 * np.pi / rho * Q(np.maximum(np.asarray(xi, dtype=float), xi0))


def smoothstep(t):  # identical to the one in s05
    t = np.clip(t, 0.0, 1.0)
    a = np.where(t > 0, np.exp(-1.0 / np.maximum(t, 1e-300)), 0.0)
    b = np.where(t < 1, np.exp(-1.0 / np.maximum(1 - t, 1e-300)), 0.0)
    return a / (a + b)


def window(xs, xi0, Xi):  # identical to the windows of s05, part (b)
    w_on = smoothstep((xs - (1.0 + 0.1 * (xi0 - 1))) / (0.4 * (xi0 - 1)))
    w_off = 1.0 - smoothstep((xs - (Xi - 1.5)) / 1.5)
    return w_on * w_off


def A_direct(xi, x, y):
    """Adaptive quadrature of int d eta d phi 1/|z|, independent of the rule used in s05."""
    rho, ctr, e1, e2, e3, eta0, phi0 = s05.frame(x, y)
    a = rho / 2.0

    def f(phi, eta):
        s = np.sqrt(max(xi * xi - 1.0, 0.0) * max(1.0 - eta * eta, 0.0))
        z = ctr + a * xi * eta * e3 + a * s * (np.cos(phi) * e1 + np.sin(phi) * e2)
        return 1.0 / np.sqrt(z @ z)

    tot, err = 0.0, 0.0
    for lo, hi in ((-1.0, eta0), (eta0, 1.0)):
        v, e = integrate.dblquad(f, lo, hi, lambda _e: phi0 - np.pi, lambda _e: phi0 + np.pi,
                                 epsabs=1e-10, epsrel=1e-10)
        tot += v
        err += e
    return tot, err


def F_split(k, rho, xi0, Xi, n=40001):
    """Windowed integral of the closed-form A, Simpson on two fine grids that meet at xi0."""
    tot = 0j
    for lo, hi in ((1.0, xi0), (xi0, Xi)):
        xf = np.linspace(lo, hi, n)
        g = A_closed(xf, rho, xi0) * window(xf, xi0, Xi) * np.exp(1j * k * rho * xf)
        tot += integrate.simpson(g, x=xf)
    return tot


def I_rot(lam, xi0):
    """exp(-i lam xi0^2) * int_{xi0}^inf exp(i lam xi^2)/(xi^2-1) dxi, contour rotated by pi/4 at xi0."""
    c = np.exp(1j * np.pi / 4)

    def g(u):
        xi = xi0 + c * u
        return c * np.exp(1j * lam * 2 * xi0 * c * u - lam * u * u) / (xi * xi - 1.0)

    U = 60.0 / (lam * np.sqrt(2.0) * xi0)
    re = integrate.quad(lambda u: g(u).real, 0.0, U, epsabs=1e-15, epsrel=1e-12, limit=400)[0]
    im = integrate.quad(lambda u: g(u).imag, 0.0, U, epsabs=1e-15, epsrel=1e-12, limit=400)[0]
    return re + 1j * im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-v0", action="store_true",
                    help="do not re-tabulate the Coulomb A by the 2-D quadrature of s05 (variant V0)")
    args = ap.parse_args()

    x, y = s05.geometry()
    rho = np.linalg.norm(x - y)
    ell = np.linalg.norm(x) + np.linalg.norm(y)
    Lam = ell**2 - rho**2
    xi0 = ell / rho
    print("geometry: rho=%.6f  xi0=%.6f  ell=%.6f  Lambda=%.6f" % (rho, xi0, ell, Lam))

    # ---------------- (A) closed form against the recorded output ----------------
    A0 = float(A_closed(xi0, rho, xi0))
    J1 = -8 * np.pi / (rho * (xi0**2 - 1))
    J1b = -8 * np.pi * rho / Lam
    J1c = s05.predicted_jump(x, y)
    print("(A) closed form: A(xi0) = %.6f   jump: %.6f (xi0 form)  %.6f (Lambda form)  %.6f (local plane model)"
          % (A0, J1, J1b, J1c))
    print("    recorded fits: A(xi0-) = %.6f  A(xi0+) = %.6f  A'(xi0-) = %.5f  A'(xi0+) = %.5f  jump = %.5f"
          % (REC["A_left"], REC["A_right"], REC["dA_left"], REC["dA_right"], REC["jump_fit"]))
    hs = np.linspace(0.004, 0.04, 10)
    pl = np.polyfit(-hs, A_closed(xi0 - hs, rho, xi0), 2)
    pr = np.polyfit(hs, A_closed(xi0 + hs, rho, xi0), 2)
    print("    same fits applied to the closed form: A(xi0-) = %.6f  A(xi0+) = %.6f  A'(xi0-) = %.5f  A'(xi0+) = %.5f"
          "  jump = %.5f" % (pl[2], pr[2], pl[1], pr[1], pr[1] - pl[1]))
    print("    recorded minus closed-form fit (= quadrature error of s05): dA = %.1e, %.1e   dA' = %.1e, %.1e"
          % (REC["A_left"] - pl[2], REC["A_right"] - pr[2], REC["dA_left"] - pl[1], REC["dA_right"] - pr[1]))
    okA = (abs(J1 - J1b) < 1e-10 and abs(J1 - J1c) < 1e-10 and abs(J1 - REC["jump_pred"]) < 1e-5
           and abs(REC["A_left"] - pl[2]) < 3e-4 and abs(REC["dA_right"] - pr[1]) < 5e-3
           and abs(REC["dA_left"] - pl[1]) < 5e-3)
    print("    (A) %s" % ("PASS" if okA else "FAIL"))

    # ---------------- (B) independent quadrature away from xi0 ----------------
    print("(B) adaptive quadrature of A(xi) against the closed form")
    worst = 0.0
    for xi in (1.5, 2.5, 3.0, 3.8, 4.5, 6.0):
        val, err = A_direct(xi, x, y)
        ex = float(A_closed(xi, rho, xi0))
        worst = max(worst, abs(val - ex))
        print("    xi = %.2f  quadrature = %.10f (+- %.1e)  closed form = %.10f  difference = %.2e"
              % (xi, val, err, ex, val - ex))
    print("    (B) %s  (max |difference| = %.2e; PASS if < 1e-7)" % ("PASS" if worst < 1e-7 else "FAIL", worst))

    # ---------------- (C) part (d) of s05 recomputed ----------------
    print("(C) k^2 |F_C - F_reg| : V0 tabulated A (as s05), V1 closed-form A on the same grid, V2 closed form, split at xi0")
    Xi = xi0 + 3.0
    xs = np.linspace(1.0, Xi, 4001)
    w = window(xs, xi0, Xi)
    A_reg = np.array([s05.A_of_xi(v, x, y, reg=SIGMA, fine=160) for v in xs])
    A_tab = None if args.skip_v0 else np.array([s05.A_of_xi(v, x, y, reg=None, fine=160) for v in xs])
    A_cf = A_closed(xs, rho, xi0)
    cos_half = np.linalg.norm(x / np.linalg.norm(x) + y / np.linalg.norm(y)) / 2
    r2 = -2 * xi0 / (xi0**2 - 1)                 # A''/A' at xi0+
    r3 = (6 * xi0**2 + 2) / (xi0**2 - 1) ** 2    # A'''/A' at xi0+
    okC = True
    for i, kk in enumerate(REC["k"]):
        ph = np.exp(1j * kk * rho * xs)
        F_reg = integrate.simpson(A_reg * w * ph, x=xs)
        F_cf = integrate.simpson(A_cf * w * ph, x=xs)
        F_sp = F_split(kk, rho, xi0, Xi)
        q = kk * rho
        pred = abs(J1) / rho**2 * (1 - np.exp(-(kk * SIGMA * cos_half) ** 2))
        asym = abs(1 + 1j * r2 / q - r3 / q**2)
        line = "    k=%6.1f  predicted %.4f  (asymptotic factor %.6f)" % (kk, pred, asym)
        if A_tab is not None:
            F_tab = integrate.simpson(A_tab * w * ph, x=xs)
            v0 = kk**2 * abs(F_tab - F_reg)
            line += "  V0 %.4f [recorded %.4f] ratio %.4f" % (v0, REC["k2diff"][i], v0 / pred)
            line += "  (k^2|F_C| %.4f [rec %.4f], k^2|F_reg| %.4f [rec %.4f])" % (
                kk**2 * abs(F_tab), REC["k2F_C"][i], kk**2 * abs(F_reg), REC["k2F_reg"][i])
        v1 = kk**2 * abs(F_cf - F_reg)
        v2 = kk**2 * abs(F_sp - F_reg)
        line += "  V1 %.4f ratio %.4f  V2 %.4f ratio %.4f" % (v1, v1 / pred, v2, v2 / pred)
        print(line)
        if kk >= 80.0 and abs(v2 / (pred * asym) - 1) > 2e-3:
            okC = False
    print("    (C) %s  (PASS if |V2/(predicted*asymptotic factor) - 1| < 2e-3 at k = 80 and 160)"
          % ("PASS" if okC else "FAIL"))

    # ---------------- (D) diffracted term of K1 at short times ----------------
    print("(D) coefficient of t^2 e^{i ell^2/2t} (2 pi i t)^(-3/2) in K1, against 2/(ell*Lambda) = %.6f" % (2 / (ell * Lam)))
    okD = True
    for t in (0.05, 0.02, 0.01, 0.005):
        lam = rho**2 / (2 * t)
        I = I_rot(lam, xi0)
        coef = -2 * (1j * t / rho) * I / t**2
        lead = 1j / (2 * lam * xi0 * (xi0**2 - 1))
        bound = (3 * xi0**2 - 1) / (lam * xi0**2 * (xi0**2 - 1))
        dev = abs(I / lead - 1)
        okD = okD and dev <= bound
        print("    t=%.3f  coefficient = %.6f %+.6fi   |I/leading - 1| = %.3e   bound of the lemma = %.3e"
              % (t, coef.real, coef.imag, dev, bound))
    print("    (D) %s" % ("PASS" if okD else "FAIL"))
