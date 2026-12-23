# Supports: Sec. IV B: the flux formula |v(0)| (Re varpi r_s / 2 Im z)^{1/2} (1+o(1))
# (units hbar = m = 1) for the norm of the part of the s-wave solution absorbed at the horizon; its
# agreement "to 2% for c >= 48 and both values of z (for z = i and c = 192, 7.50e-4 against 7.51e-4)";
# and "for p-waves the same balance gives an absorbed part proportional to c^{-7/2}".

"""s06_flux_formula -- flux prediction for the absorbed part of (S_c - z)^{-1} J_c g (Proposition B8).

Units hbar = m = G = M = 1, r_s = 2/c^2.  Partial wave l, g = b(r) Y_lm with the bump b of s04.
Hydrogen side:  (H_S - z)^{-1} g = v(r) Y_lm,  beta := lim r^{-l} v(r)  (beta = v(0) for l = 0).  Two methods:
  (ODE)       beta = -2 I / W(u_reg, u_dec),  I = int u_dec r b dr,  u_reg from its power series;
  (Whittaker) beta = 2 I / ((2l+1) d_l),  u_dec = W_{1/kappa, l+1/2}(2 kappa r),  kappa = sqrt(-2z),
              d_l = (2l)! / (Gamma(l+1-1/kappa) (2 kappa)^l).
Schwarzschild side: w = (h_l - z)^{-1} F, F = r N b, equals A f on the left of supp F, f ~ exp(-i k x),
  k = sqrt(c^2 + 2z);  A = -2 int psi_+ F dx / W(f, psi_+).  Absorbed part (the 'horizon tail' of s04):
  T^2 = int_{x < x_min} |w|^2 dx = |A|^2 exp(2 Im k x_min) / (2 Im k),  x_min = r_s (1 + ln 1e-12).
Prediction:  T^2 = |beta|^2 ((l!)^2/(2l)!)^2 Re(k) r_s^(2l+2) / (2 Im z) (1 + o(1)).
Printed: both sides divided by ||g|| (the units of Table II), their ratio, the tail share recorded in
s04_schwarzschild_resolvent_A.out, and |lambda_c/beta - 1| with lambda_c = A e^{-i k r_s} a_c / r_s -> beta.
Option --s04: also recompute the tail share with s04_schwarzschild_resolvent.solve_resolvent.
"""
import cmath
import math
import sys

import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp

R_A, R_B, R_MAX, Y_MIN = 0.5, 3.0, 80.0, 1e-12
CS = (12.0, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0)
COLS = ((0, -0.3 + 0.1j), (0, 1.0j), (1, -0.3 + 0.1j), (1, 1.0j))
RECORDED = {  # 'horizon tail share' of s04_schwarzschild_resolvent_A.out, c = 12 ... 768
    (0, -0.3 + 0.1j): (9.76e-1, 3.17e-1, 1.08e-1, 3.78e-2, 1.33e-2, 4.70e-3, 1.66e-3),
    (0, 1.0j): (5.54e-2, 1.80e-2, 6.12e-3, 2.13e-3, 7.51e-4, 2.65e-4, 9.37e-5),
    (1, -0.3 + 0.1j): (1.20e-3, 9.45e-5, 8.08e-6, 7.08e-7, 6.24e-8, 5.51e-9, 4.87e-10),
    (1, 1.0j): (1.73e-4, 1.41e-5, 1.21e-6, 1.06e-7, 9.36e-9, 8.27e-10, 7.31e-11),
}


def bump(r):
    t = (r - 0.5 * (R_A + R_B)) / (0.5 * (R_B - R_A))
    return math.exp(-1.0 / (1.0 - t * t)) if abs(t) < 1.0 else 0.0


def ureg_series(r, l, kap2, nterms=80):
    """u_reg = r^(l+1) sum_j a_j r^j, a_0 = 1, j (j+2l+1) a_j = -2 a_{j-1} + kappa^2 a_{j-2}; returns (u, u')."""
    am2, am1 = 0.0, 1.0
    u, du = am1 * r ** (l + 1), (l + 1) * am1 * r**l
    for j in range(1, nterms):
        a = (-2.0 * am1 + kap2 * am2) / (j * (j + 2 * l + 1))
        u += a * r ** (l + 1 + j)
        du += (l + 1 + j) * a * r ** (l + j)
        am2, am1 = am1, a
    return u, du


def beta_ode(z, l, rtol=1e-12):
    kap2 = -2.0 * z
    L = l * (l + 1)

    def rhs(r, y):  # y = (u_dec, u_dec', I),  I(r) = int_r^{R_B} u_dec r' b dr'
        return [y[1], (L / (r * r) - 2.0 / r + kap2) * y[0], -y[0] * r * bump(r)]

    kinf = cmath.sqrt(L / R_MAX**2 - 2.0 / R_MAX + kap2)
    if kinf.real < 0:
        kinf = -kinf
    y = np.array([1.0, -kinf, 0.0], dtype=complex)
    y = solve_ivp(rhs, (R_MAX, R_B), y, method="DOP853", rtol=rtol, atol=1e-30).y[:, -1]
    y = y / y[0]
    y[2] = 0.0
    y = solve_ivp(rhs, (R_B, R_A), y, method="DOP853", rtol=rtol, atol=1e-14, max_step=0.02).y[:, -1]
    u, du = ureg_series(R_A, l, kap2)
    W = u * y[1] - du * y[0]
    return -2.0 * y[2] / W


def beta_whittaker(z, l, dps=20):
    mp.mp.dps = dps
    kap = mp.sqrt(-2 * mp.mpc(z))
    if kap.real < 0:
        kap = -kap
    nu = 1 / kap
    d_l = mp.factorial(2 * l) / (mp.gamma(l + 1 - nu) * (2 * kap) ** l)
    mid, half = mp.mpf("1.75"), mp.mpf("1.25")

    def integrand(r):
        t = (r - mid) / half
        if abs(t) >= 1:
            return mp.mpc(0)
        return mp.whitw(nu, l + mp.mpf(1) / 2, 2 * kap * r) * r * mp.exp(-1 / (1 - t * t))

    I = mp.quad(integrand, [mp.mpf("0.5"), mid, mp.mpf(3)])
    return complex(2 * I / ((2 * l + 1) * d_l))


def geometry(x, rs):
    """(r, N^2) at tortoise coordinate x = r + rs ln(r/rs - 1); N^2 = y/(1+y), y = r/rs - 1, no cancellation."""
    t = x / rs - 1.0
    s = t if t < 1.0 else math.log(t - math.log(t))
    for _ in range(100):
        es = math.exp(s)
        ds = (es + s - t) / (es + 1.0)
        s -= ds
        if abs(ds) < 1e-15 * (1.0 + abs(s)):
            break
    y = math.exp(s)
    return rs * (1.0 + y), y / (1.0 + y)


def absorbed_part(c, z, l, rtol=1e-11):
    rs = 2.0 / (c * c)
    L = l * (l + 1)
    k = cmath.sqrt(c * c + 2.0 * z)  # Re k > 0, Im k > 0 for Im z > 0

    def pot(x):
        r, N2 = geometry(x, rs)
        return 0.5 * N2 * (L / r**2 + rs / r**3) - 1.0 / r, r, N2

    def rhs_m(x, y):
        return [y[1], 2.0 * (pot(x)[0] - z) * y[0]]

    def rhs_p(x, y):  # y = (psi_+, psi_+', I),  I(x) = int_x^{x_b} psi_+ F dx',  F = r N b
        v, r, N2 = pot(x)
        return [y[1], 2.0 * (v - z) * y[0], -y[0] * r * math.sqrt(N2) * bump(r)]

    def x_of_r(r):
        return r + rs * math.log(r / rs - 1.0)

    x_min = rs * (1.0 + math.log(Y_MIN))
    x_a, x_b, x_max = x_of_r(R_A), x_of_r(R_B), x_of_r(R_MAX)
    e0 = cmath.exp(-1j * k * x_min)
    ym = solve_ivp(rhs_m, (x_min, x_a), np.array([e0, -1j * k * e0], dtype=complex),
                   method="DOP853", rtol=rtol, atol=1e-14).y[:, -1]
    kinf = cmath.sqrt(2.0 * (pot(x_max)[0] - z))
    if kinf.real < 0:
        kinf = -kinf
    yp = np.array([1.0, -kinf, 0.0], dtype=complex)
    yp = solve_ivp(rhs_p, (x_max, x_b), yp, method="DOP853", rtol=rtol, atol=1e-30).y[:, -1]
    yp = yp / yp[0]
    yp[2] = 0.0
    yp = solve_ivp(rhs_p, (x_b, x_a), yp, method="DOP853", rtol=rtol, atol=1e-14, max_step=0.02).y[:, -1]
    W = ym[0] * yp[1] - ym[1] * yp[0]
    A = -2.0 * yp[2] / W
    tail2 = abs(A) ** 2 * math.exp(2.0 * k.imag * x_min) / (2.0 * k.imag)
    return rs, k, A, tail2


def main():
    use_s04 = "--s04" in sys.argv
    if use_s04:
        import s04_schwarzschild_resolvent as s04
    gn = math.sqrt(quad(lambda r: (r * bump(r)) ** 2, R_A, R_B, epsabs=1e-14, epsrel=1e-12)[0])
    print("Flux formula of Sec. IV B of paper III (Proposition B8); units hbar = m = G = M = 1")
    print("||g||^2 = %.6f   (paper: 0.539)" % gn**2)
    worst = 0.0
    for l, z in COLS:
        b_ode, b_mp = beta_ode(z, l), beta_whittaker(z, l)
        fac = math.factorial(l) ** 2 / math.factorial(2 * l)
        print("\n l=%d  z=%s   beta = lim r^-l v(r):  ODE %.8f%+.8fi   Whittaker %.8f%+.8fi   |beta| = %.6f"
              "   |difference| = %.1e" % (l, z, b_ode.real, b_ode.imag, b_mp.real, b_mp.imag, abs(b_ode),
                                          abs(b_ode - b_mp)))
        print("     c     r_s        absorbed/||g||   flux formula/||g||   ratio     s04 recorded   |lambda_c/beta-1|")
        for c, rec in zip(CS, RECORDED[(l, z)]):
            rs, k, A, tail2 = absorbed_part(c, z, l)
            pred2 = abs(b_ode) ** 2 * fac**2 * rs ** (2 * l + 2) * k.real / (2.0 * z.imag)
            lam = A * cmath.exp(-1j * k * rs) / (fac * rs ** (l + 1))
            share, pshare = math.sqrt(tail2) / gn, math.sqrt(pred2) / gn
            extra = ""
            if use_s04:
                S = s04.solve_resolvent(c, z, l, npts_per_wave=160, dx_cap=5e-4)
                extra = "   s04 recomputed %.4e" % (math.sqrt(S["tail2"]) / gn)
            if l == 0 and c >= 48.0:
                worst = max(worst, abs(share / pshare - 1.0))
            print("  %5.0f  %.2e   %.4e       %.4e           %.4f    %.2e       %.1e%s" % (
                c, rs, share, pshare, share / pshare, rec, abs(lam / b_ode - 1.0), extra))
            sys.stdout.flush()
    print("\nl = 0, c >= 48, both z: largest |absorbed/formula - 1| = %.3f   (paper: 'to 2%%')" % worst)
    print("l = 0, z = i, c = 192: paper quotes 7.50e-4 (formula/||g||) against 7.51e-4 (absorbed/||g||).")
    print("l = 1: the absorbed part scales as c^-3.5 (ratio 2^3.5 = 11.31 between consecutive rows).")


if __name__ == "__main__":
    main()
