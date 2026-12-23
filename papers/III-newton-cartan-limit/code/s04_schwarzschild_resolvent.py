"""s04 — Schwarzschild exterior: strong-resolvent convergence of the (rest-energy-subtracted)
Boulware one-particle operator to the hydrogen Hamiltonian in its Friedrichs realization, and
spectral concentration at the hydrogenic levels (Table II and Sec. IV B of paper III).

Units hbar = m = G = M = 1: r_s = 2/c^2, alpha = 1/c, H_S = -Delta/2 - 1/r, E_n = -1/(2n^2).
Exterior one-particle space H_c = L^2(r > r_s, N^-2 r^2 dr dOmega) (Boulware), identification
  J_c : L^2(R^3) -> H_c,  J_c g = N g|_{r>r_s}   (co-isometry: J_c J_c^* = 1, J_c^* J_c = 1_{r>r_s}).
Reduction: P_c = F_c(S_c), ||(P_c - z)^-1 - (S_c - z)^-1|| <= C(z)/c^2, so it suffices to study S_c.
Partial wave l, psi = r u, tortoise x (dx = dr/N^2): H_c ~ L^2(dx) and
  S_c = (1/2)[-d^2/dx^2 + N^2 (l(l+1)/r^2 + r_s/r^3)] - 1/r .
Near the horizon S_c -> -(1/2) d^2/dx^2 - c^2/2  (continuum [-c^2/2, inf): no norm-resolvent limit).
Tests:
 (A) eps(c) = || J_c^*(S_c - z)^-1 J_c g - (H_S - z)^-1 g || / ||g||  -> 0 as c -> inf  (s-wave and p-wave),
     g a smooth bump supported in 0.5 <= r <= 3 (so J_c g is c-independent up to the factor N).
     The comparison operator is the Friedrichs (standard) hydrogen: regular solution chi ~ r at r = 0.
 (B) Spectral density of J_c g for S_c near E_1 (limiting absorption, ingoing at the horizon):
       rho_c(E) = (1/pi) Im < J_c g, (S_c - E - i0)^-1 J_c g >,
     a Lorentzian at the resonance; its half-width must equal |Im s| with s = z + z^2/(2c^2),
     z = c^2 (w/mu - 1) from the continued fraction (s03e_poles_10.py; the values embedded below are
     also the start values p0 of the fit here, so the two are not independent in this script: see s07).

Green's formula: to the right of the support of g, I_+ = 0 exactly, and psi_- is used only where it
was integrated.  The list of c in test (A) goes up to 768.  The four-grid test s04_grid_test.py (20,
40, 80 and 160 points per wavelength, with the cap dx_cap on the step scaled alike) shows that the
error of the quadrature is of second order.  Test (A) therefore uses 160 points per wavelength and a
step of at most 5e-4, whose relative error is about 1e-4; its output is Table II of paper III.
"""
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded


def r_of_x(x, rs):
    """Invert x = r + rs ln(r/rs - 1): with y = r/rs - 1, y + ln y = x/rs - 1."""
    t = np.asarray(x, dtype=float) / rs - 1.0
    s = np.where(t < 1.0, t, np.log(np.maximum(t, 1.0)))   # s = ln y
    s = np.where(t > 1.0, np.log(np.maximum(t - np.log(np.maximum(t, 1.0)), 1e-300)), s)
    for _ in range(60):
        es = np.exp(s)
        s = s - (es + s - t) / (es + 1.0)
    return rs * (1.0 + np.exp(s))


def x_of_r(r, rs):
    return r + rs * np.log(r / rs - 1.0)


def bump(r, a=0.5, b=3.0):
    t = (r - 0.5 * (a + b)) / (0.5 * (b - a))
    out = np.zeros_like(r, dtype=float)
    m = np.abs(t) < 1
    out[m] = np.exp(-1.0 / (1.0 - t[m] ** 2))
    return out


def hydrogen_resolvent(z, l, rmax=80.0, h=2.0e-4):
    """chi = r v, v = (H_S - z)^-1 g (partial wave l), Friedrichs realization chi(0) = 0."""
    r = np.arange(1, int(rmax / h)) * h
    diag = 1.0 / h**2 + l * (l + 1) / (2 * r**2) - 1.0 / r - z
    off = -0.5 / h**2 * np.ones(len(r) - 1)
    ab = np.zeros((3, len(r)), dtype=complex)
    ab[0, 1:] = off
    ab[1, :] = diag
    ab[2, :-1] = off
    rhs = r * bump(r)
    chi = solve_banded((1, 1), ab, rhs.astype(complex))
    return r, chi


def exterior_green(c, z, l, rmax=80.0, rtol=1e-10, atol=1e-14):
    rs = 2.0 / c**2
    L = l * (l + 1)

    def V(x):
        r = r_of_x(x, rs)
        N2 = 1.0 - rs / r
        return 0.5 * N2 * (L / r**2 + rs / r**3) - 1.0 / r

    def rhs(x, y):
        return [y[1], 2.0 * (V(x) - z) * y[0]]

    x_min = rs * (1.0 + math.log(1e-12))          # r - r_s ~ 1e-12 r_s
    x_max = x_of_r(rmax, rs)
    kap = np.sqrt(2.0 * (z + 1.0 / rs + 0j))      # horizon: V -> -1/r_s = -c^2/2
    if kap.imag < 0 or (abs(kap.imag) < 1e-300 and kap.real < 0):
        kap = -kap
    # psi_minus ~ exp(-i kap x): L^2 at x -> -inf for Im z > 0; ingoing for real z (limiting absorption)
    y0m = [np.exp(-1j * kap * x_min), -1j * kap * np.exp(-1j * kap * x_min)]
    kinf = np.sqrt(2.0 * (V(np.array([x_max]))[0] - z) + 0j)
    if kinf.real < 0:
        kinf = -kinf
    y0p = [1.0 + 0j, -kinf]
    x_s0, x_s1 = x_of_r(0.5, rs), x_of_r(3.0, rs)
    x_match = 0.5 * (x_s0 + x_s1)
    solm = solve_ivp(rhs, (x_min, x_match), y0m, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    solp = solve_ivp(rhs, (x_max, x_match), y0p, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    pm, dpm = solm.sol(x_match)
    pp, dpp = solp.sol(x_match)
    W = pm * dpp - dpm * pp
    return dict(rs=rs, kap=kap, x_min=x_min, x_max=x_max, x_match=x_match, solm=solm, solp=solp, W=W)


def solve_resolvent(c, z, l, npts_per_wave=40, dx_cap=2e-3):
    G = exterior_green(c, z, l)
    rs = G["rs"]
    # extend psi_- beyond x_match and psi_+ below x_match with fresh integrations (for Green's formula)
    L = l * (l + 1)

    def V(x):
        r = r_of_x(x, rs)
        return 0.5 * (1.0 - rs / r) * (L / r**2 + rs / r**3) - 1.0 / r

    def rhs(x, y):
        return [y[1], 2.0 * (V(x) - z) * y[0]]

    x_s0, x_s1 = x_of_r(0.5, rs), x_of_r(3.0, rs)
    # psi_- on [x_min, x_s1] and psi_+ on [x_s0, x_max] are what Green's formula needs
    pm_m, dpm_m = G["solm"].sol(G["x_match"])
    ext_m = solve_ivp(rhs, (G["x_match"], x_s1), [pm_m, dpm_m], method="DOP853", rtol=1e-10, atol=1e-14,
                      dense_output=True)
    pp_m, dpp_m = G["solp"].sol(G["x_match"])
    ext_p = solve_ivp(rhs, (G["x_match"], G["x_min"]), [pp_m, dpp_m], method="DOP853", rtol=1e-10,
                      atol=1e-14, dense_output=True)

    def psi_minus(x):
        out = np.empty(len(x), dtype=complex)
        a = x <= G["x_match"]
        out[a] = G["solm"].sol(x[a])[0]
        out[~a] = ext_m.sol(x[~a])[0]
        return out

    def psi_plus(x):
        out = np.empty(len(x), dtype=complex)
        a = x >= G["x_match"]
        out[a] = G["solp"].sol(x[a])[0]
        out[~a] = ext_p.sol(x[~a])[0]
        return out

    # grid: fine enough for the local wavelength
    kmax = abs(G["kap"]) + 1.0
    dx = min(2 * math.pi / kmax / npts_per_wave, dx_cap)
    xs = np.arange(G["x_min"], G["x_max"], dx)
    rr = r_of_x(xs, rs)
    N = np.sqrt(1.0 - rs / rr)
    f = rr * N * bump(rr)                        # psi-form of J_c g
    inside = xs <= x_s1                          # psi_- is only integrated up to x_s1
    pm = np.zeros(len(xs), dtype=complex)
    pm[inside] = psi_minus(xs[inside])
    pp = psi_plus(xs)
    Im = np.concatenate([[0], np.cumsum(0.5 * (pm[1:] * f[1:] + pm[:-1] * f[:-1]) * dx)])
    Ip_tot = np.trapezoid(pp * f, dx=dx)
    Ip = Ip_tot - np.concatenate([[0], np.cumsum(0.5 * (pp[1:] * f[1:] + pp[:-1] * f[:-1]) * dx)])
    Ip[~inside] = 0.0                            # f = 0 there: I_+ vanishes exactly, not up to rounding
    psi = -(2.0 / G["W"]) * (pp * Im + pm * Ip)
    # analytic tail x < x_min: psi = coef * exp(-i kap x); |.|^2 integral = |coef|^2 e^{2 Im kap x_min}/(2 Im kap)
    coef = -(2.0 / G["W"]) * Ip[0]
    kap = G["kap"]
    tail2 = (abs(coef) ** 2 * math.exp(2 * kap.imag * G["x_min"]) / (2 * kap.imag)) if kap.imag > 0 else float("inf")
    return dict(xs=xs, r=rr, N=N, psi=psi, f=f, dx=dx, tail2=tail2, G=G)


def test_A():
    print("(A) eps(c) = ||J_c^*(S_c - z)^-1 J_c g - (H_S - z)^-1 g|| / ||g||   (Friedrichs H_S)")
    for l in (0, 1):
        for z in (-0.3 + 0.1j, 0.0 + 1.0j):
            rh, chi = hydrogen_resolvent(z, l)
            gn = math.sqrt(np.trapezoid((rh * bump(rh)) ** 2, rh))
            print("  l=%d  z=%s" % (l, z))
            prev = None
            for c in (3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0):
                S = solve_resolvent(c, z, l, npts_per_wave=160, dx_cap=5e-4)
                chi_x = np.interp(S["r"], rh, chi.real) + 1j * np.interp(S["r"], rh, chi.imag)
                diff2 = np.trapezoid(np.abs(S["psi"] - S["N"] * chi_x) ** 2, dx=S["dx"]) + S["tail2"]
                inner = np.trapezoid(np.abs(chi[rh < S["G"]["rs"]]) ** 2, rh[rh < S["G"]["rs"]]) if np.any(rh < S["G"]["rs"]) else 0.0
                eps = math.sqrt(diff2 + inner) / gn
                rate = "" if prev is None else "  local rate c^-%.3f" % (math.log(prev / eps) / math.log(2))
                prev = eps
                print("     c=%5.1f  r_s=%.2e  eps=%.4e  (horizon tail share %.2e)%s" % (
                    c, S["G"]["rs"], eps, math.sqrt(S["tail2"]) / gn, rate))
                sys.stdout.flush()


def test_B():
    print("(B) spectral density of J_c g for S_c near E_1 = -1/2 (s-wave), limiting absorption")
    from scipy.optimize import curve_fit
    rh = np.arange(1, 400000) * 2e-4
    g = bump(rh)
    ov = np.trapezoid(rh * g * 2 * rh * np.exp(-rh), rh)
    print("  |<u_1s, g>|^2 (weight expected in the Lorentzian, c -> inf) = %.6e" % ov**2)
    # resonance of P_c from the continued fraction (s03, same units): w/mu at alpha = 1/c
    leaver = {5.0: 0.975404196253 - 7.4360e-03j, 10.0: 0.994518336078 - 1.5341e-04j,
              20.0: 0.998722634997 - 3.0958e-06j}
    windows = {5.0: (-1.3, 0.1, 281), 10.0: (-0.62, -0.47, 301), 20.0: (-0.5160, -0.5052, 271)}
    def lor(E, A, E0, gam, B, C):
        return A * gam / math.pi / ((E - E0) ** 2 + gam ** 2) + B + C * (E - E0)
    for c in (5.0, 10.0, 20.0):
        a, b, npt = windows[c]
        Es = np.linspace(a, b, npt)
        dens = []
        for E in Es:
            S = solve_resolvent(c, E + 0j, 0)
            val = np.trapezoid(np.conj(S["f"]) * S["psi"], dx=S["dx"])
            dens.append(val.imag / math.pi)
        dens = np.array(dens)
        zP = c**2 * (leaver[c] - 1.0)                 # resonance of P_c = hbar w - m c^2
        sS = zP + zP**2 / (2 * c**2)                  # corresponding resonance of S_c
        p0 = [ov**2, sS.real, abs(sS.imag), 0.0, 0.0]
        popt, _ = curve_fit(lor, Es, dens, p0=p0, maxfev=20000)
        print("  c=%4.1f alpha=%.2f | Lorentzian fit: centre %.6f  HWHM %.4e  weight %.4e | "
              "continued fraction: Re s %.6f  |Im s| %.4e | hydrogen E_1 = -0.5" % (
                  c, 1 / c, popt[1], abs(popt[2]), popt[0], sS.real, abs(sS.imag)))
        sys.stdout.flush()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "AB"
    if "A" in which:
        test_A()
    if "B" in which:
        test_B()
