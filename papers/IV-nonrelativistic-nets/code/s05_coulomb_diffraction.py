# Supports: Lemma 3(i),(ii) and Appendix A of paper IV: the kink of A(xi) (part (a)) and the k^(-2) decay of the diffracted component with amplitude |jump|/rho^2, seen in the difference F_Coulomb - F_reg (part (d)). The closed form of A(xi) and the origin of the drift of the ratios in (d) are checked by s05b_coulomb_closed_form.py.

"""s05 — Numerical check of the first Born term of the Coulomb kernel (paper IV, Lemma 3).

Conventions (those of the manuscript; units hbar = m = 1): H = -Delta/2 - Z/r, E = k^2/2, and G denotes
the kernel of (H - E - i0)^(-1). Free kernel G0(x,y) = +exp(i k |x-y|)/(2 pi |x-y|). First order in Z:
   G1(x,y;k) = +Z int d^3z G0(x,z) |z|^(-1) G0(z,y) = +(Z rho/(8 pi^2)) int_1^inf dxi e^{i k rho xi} A(xi),
   A(xi) = int_{-1}^{1} d eta int_0^{2 pi} d phi  1/|z(xi,eta,phi)|,
in prolate spheroidal coordinates with foci x, y (rho = |x-y|, |x-z| + |z-y| = rho*xi).

Closed form (Lemma 3(i), proved in the manuscript; checked independently by s05b):
   A(xi) = (4 pi/rho) ln((xi_> + 1)/(xi_> - 1)),  xi_> = max(xi, xi0),  xi0 = (|x|+|y|)/rho.
A is constant below xi0, where the ellipsoid does not yet contain the origin, and A' jumps at xi0 by
   jump = -8 pi/(rho (xi0^2 - 1)) = -8 pi rho/(2|x||y| + 2 x.y).
predicted_jump() below evaluates this jump from the local plane model (kink -(2 pi/J)|s|, s = normal
distance); the two expressions are algebraically equal (s05b prints both). Consequences:
   G1 = (i Z ln((xi0+1)/(xi0-1))/(2 pi k rho)) e^{i k rho} + (Z/(pi k^2)) e^{i k (|x|+|y|)}/(2|x||y| + 2 x.y) + O(k^-3),
   K1(t) = (2 pi i t)^(-3/2) [ (i Z ln(..)/rho) t e^{i rho^2/2t} + (2 Z t^2/((|x|+|y|)(2|x||y|+2x.y))) e^{i(|x|+|y|)^2/2t} + O(t^3) ],
the second term of K1 being of relative size O(t^2) with a phase different from the free one.

What the script prints.
(a) One-sided quadratic fits of the 2-D quadrature of A near xi0, for the Coulomb potential and for the
    regularized potential erf(r/sigma)/r (the potential of a Gaussian charge, sigma = 0.05). Closed form for
    the geometry used: A(xi0) = 12.95264, A'(xi0-) = 0, A'(xi0+) = jump = -4.06897. The quadrature of the nearly
    singular 1/|z| limits the agreement to about 1e-4 in A and 3e-3 in A'.
(b) The windowed integrals F(k) = int e^{i k rho xi} A(xi) w(xi) dxi for both potentials. Besides the diffracted
    component at frequency rho*xi0 they contain the leakage of the C-infinity window, which is not diffraction
    and is the same for both potentials. The 'fitted power' printed in (b) is therefore NOT a test of the k^-2
    law for the Coulomb potential, nor of a decay faster than any power for the regularized one: in the recorded
    output the fitted powers are -2.32 and -4.16 and k^2 |F_reg| is not monotone. (The text of the print
    statement is kept unchanged so that the recorded output remains valid.)
(d) The test: the difference F_C - F_reg, in which the leakage cancels, against the local-plane prediction
    k^2 |F_C - F_reg| -> (|jump|/rho^2) (1 - exp(-k^2 sigma^2 cos^2(theta/2))), theta the angle between x and y.
    By the closed form, the higher jumps of A at xi0 change this by the factor 1 - 0.438/(k rho)^2 only. The
    recorded ratios drift from 0.9993 (k = 20) to 0.9804 (k = 160), a deficit growing like k^2; s05b recomputes
    (d) with the closed form of A and with the integration split at xi0, to separate the discretization of the
    kink in this script (tabulated A near xi0, Simpson rule across xi0) from the asymptotics.
"""
import numpy as np
from scipy import integrate


def geometry():
    x = np.array([1.0, 0.0, 0.0])
    y = np.array([np.cos(0.6), np.sin(0.6), 0.0])     # |x| = |y| = 1, both away from the origin
    return x, y


def frame(x, y):
    rho = np.linalg.norm(x - y)
    ctr = 0.5 * (x + y)
    e3 = (y - x) / rho
    tmp = np.array([0.0, 0.0, 1.0]) if abs(e3[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(e3, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    # prolate-spheroidal angles of the singular point z = 0
    eta0 = (np.linalg.norm(x) - np.linalg.norm(y)) / rho
    d = -ctr
    phi0 = np.arctan2(d @ e2, d @ e1)
    return rho, ctr, e1, e2, e3, eta0, phi0


def _rect(xi, fr, reg, a_, b_, c_, d_, n1, n2):
    rho, ctr, e1, e2, e3, eta0, phi0 = fr
    t1, w1 = np.polynomial.legendre.leggauss(n1)
    t2, w2 = np.polynomial.legendre.leggauss(n2)
    eta = 0.5 * (b_ - a_) * t1 + 0.5 * (b_ + a_)
    phi = 0.5 * (d_ - c_) * t2 + 0.5 * (d_ + c_)
    W = np.outer(w1 * 0.5 * (b_ - a_), w2 * 0.5 * (d_ - c_))
    E, P = np.meshgrid(eta, phi, indexing="ij")
    a = rho / 2
    s = np.sqrt(max(xi * xi - 1, 0.0)) * np.sqrt(np.maximum(1 - E * E, 0.0))
    z = (ctr[None, None, :] + a * (xi * E)[..., None] * e3[None, None, :]
         + a * (s * np.cos(P))[..., None] * e1[None, None, :] + a * (s * np.sin(P))[..., None] * e2[None, None, :])
    rz = np.linalg.norm(z, axis=-1)
    if reg is None:
        f = 1.0 / rz
    else:
        from scipy.special import erf
        f = erf(rz / reg) / rz
    return np.sum(W * f)


def A_of_xi(xi, x, y, reg=None, fine=240):
    """A(xi) = int d eta d phi 1/|z|, with a finely resolved patch around the singular point."""
    fr = frame(x, y)
    eta0, phi0 = fr[5], fr[6]
    de, dp = 0.06, 0.12
    tot = 0.0
    tot += _rect(xi, fr, reg, -1.0, eta0 - de, phi0 - np.pi, phi0 + np.pi, 160, 160)
    tot += _rect(xi, fr, reg, eta0 + de, 1.0, phi0 - np.pi, phi0 + np.pi, 160, 160)
    tot += _rect(xi, fr, reg, eta0 - de, eta0 + de, phi0 + dp, phi0 + 2 * np.pi - dp, 60, 200)
    tot += _rect(xi, fr, reg, eta0 - de, eta0 + de, phi0 - dp, phi0 + dp, fine, fine)
    return tot


def predicted_jump(x, y):
    """Jump of A'(xi) at xi0 from the local plane model: kink -(2 pi/J)|s|, s = normal distance."""
    rho = np.linalg.norm(x - y)
    xi0 = (np.linalg.norm(x) + np.linalg.norm(y)) / rho
    eta0 = (np.linalg.norm(x) - np.linalg.norm(y)) / rho
    J = (rho / 2) ** 2 * np.sqrt((xi0**2 - eta0**2) * (xi0**2 - 1))   # |dS/(d eta d phi)| at the crossing
    gradF = np.linalg.norm(-x / np.linalg.norm(x) - y / np.linalg.norm(y))
    ds_dxi = rho / gradF
    return -4 * np.pi / J * ds_dxi


if __name__ == "__main__":
    x, y = geometry()
    rho = np.linalg.norm(x - y)
    xi0 = (np.linalg.norm(x) + np.linalg.norm(y)) / rho
    print("geometry: |x|=|y|=1, angle 0.6 rad, rho=|x-y|=%.6f, xi0=(|x|+|y|)/rho=%.6f" % (rho, xi0))
    print("(a) kink of A(xi) at xi0: one-sided quadratic fits on |xi - xi0| in [0.004, 0.04]")
    hs = np.linspace(0.004, 0.04, 10)
    for reg, lab in ((None, "Coulomb"), (0.05, "erf-regularized (core 0.05)")):
        L = np.array([A_of_xi(xi0 - h, x, y, reg=reg) for h in hs])
        R = np.array([A_of_xi(xi0 + h, x, y, reg=reg) for h in hs])
        pl = np.polyfit(-hs, L, 2); pr = np.polyfit(hs, R, 2)
        print("   %s: A(xi0-)=%.6f A(xi0+)=%.6f  A'(xi0-)=%.5f A'(xi0+)=%.5f  jump=%.5f" % (
            lab, pl[2], pr[2], pl[1], pr[1], pr[1] - pl[1]))
    Delta = predicted_jump(x, y)
    print("   predicted jump (local plane model, point singularity 1/|z|): %.5f" % Delta)
    print("   => predicted diffracted amplitude  k^2 |F_diffr| -> |jump|/rho^2 = %.4f" % (abs(Delta) / rho**2))

    print("(b) diffracted component of F(k) = int_1^Xi e^{i k rho xi} A(xi) dxi at frequency rho*xi0")
    # tabulate A on a fine grid, smooth taper at the far end to avoid a spurious endpoint
    Xi = xi0 + 3.0
    FS = {}
    xs = np.linspace(1.0, Xi, 4001)
    for reg, lab in ((None, "Coulomb"), (0.05, "erf-regularized")):
        Av = np.array([A_of_xi(v, x, y, reg=reg, fine=160) for v in xs])
        def smoothstep(t):
            t = np.clip(t, 0.0, 1.0)
            a = np.where(t > 0, np.exp(-1.0 / np.maximum(t, 1e-300)), 0.0)
            b = np.where(t < 1, np.exp(-1.0 / np.maximum(1 - t, 1e-300)), 0.0)
            return a / (a + b)
        # C-infinity windows: switch on between xi=1+0.1(xi0-1) and 1+0.5(xi0-1); switch off on [Xi-1.5, Xi]
        w_on = smoothstep((xs - (1.0 + 0.1 * (xi0 - 1))) / (0.4 * (xi0 - 1)))
        w_off = 1.0 - smoothstep((xs - (Xi - 1.5)) / 1.5)
        g = Av * w_on * w_off
        print("  %s:" % lab)
        amps = []
        ks = [20.0, 40.0, 80.0, 160.0]
        FS[lab] = []
        for kk in ks:
            F = integrate.simpson(g * np.exp(1j * kk * rho * xs), x=xs)
            amps.append(abs(F))
            FS[lab].append(F)
            print("     k=%6.1f  |F_diffr(k)| = %.3e   k^2 |F| = %.4f" % (kk, abs(F), kk**2 * abs(F)))
        p = np.polyfit(np.log(ks), np.log(amps), 1)[0]
        print("     fitted power: |F_diffr| ~ k^%.2f  (Coulomb prediction: -2; smooth potential: faster than any power)" % p)

    print("(d) difference of the two windowed integrals (no window background) against the prediction")
    sigma = 0.05
    cos_half = np.linalg.norm(x / np.linalg.norm(x) + y / np.linalg.norm(y)) / 2
    for kk, F_c, F_r in zip(ks, FS["Coulomb"], FS["erf-regularized"]):
        pred = abs(Delta) / rho**2 * (1 - np.exp(-(kk * sigma * cos_half) ** 2))
        print("     k=%6.1f  k^2 |F_C - F_reg| = %.4f   predicted %.4f   ratio %.4f" % (
            kk, kk**2 * abs(F_c - F_r), pred, kk**2 * abs(F_c - F_r) / pred))
