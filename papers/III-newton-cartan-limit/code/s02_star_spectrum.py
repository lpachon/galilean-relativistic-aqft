"""s02 — Regular static star (Schwarzschild interior of uniform density glued C^1 to the exterior):
bound states of the Klein-Gordon field at finite c vs the Newtonian Schroedinger operator:
norm-resolvent convergence, eigenvalue convergence O(c^-2) and the explicit first post-Newtonian
coefficient (Table I of paper III, last column).

Units: hbar = m = G = M = 1  (gravitational Bohr radius a = hbar^2/(G M m^2) = 1, Rydberg 1/2).
Metric: ds^2 = -N^2 c^2 dt^2 + e^{2 lam} dr^2 + r^2 dOmega^2,
  r <= R: N = 3/2 sqrt(1-a) - 1/2 sqrt(1 - a r^2/R^2), e^{-2 lam} = 1 - a r^2/R^2,  a = 2/(c^2 R);
  r >= R: N^2 = e^{-2 lam} = 1 - 2/(c^2 r).
Finite c: KG bound states hbar w_n < m c^2 <-> eigenvalues s_n of the Schroedinger-type operator
  S_c = (1/2) A_N + Phi_c,  Phi_c = (N^2-1) c^2/2,  and  E_n(c) := hbar w_n - m c^2 = F_c(s_n).
In the Liouville variable rho (d rho = e^lam dr / N) and psi = r u:
  S_c ~ (1/2)[-d^2/drho^2 + (d^2 r/drho^2)/r + N^2 l(l+1)/r^2] + Phi_c    on L^2(d rho), psi(0)=0.
Limit: H_S = -(1/2)Delta + Phi,  Phi = -(3R^2-r^2)/(2R^3) (r<=R), -1/r (r>=R).
Prediction (first order, Hellmann-Feynman for the generalized problem in the fixed r variable):
  E_n(c) = E_n + c^-2 [ ds_n - E_n^2/2 ] + o(c^-2),
  ds_n = ( int (1/2) p1 u'^2 + Q1 u^2 - E_n w1 u^2 dr ) / int w0 u^2 dr,
  with p = N e^{-lam} r^2, w = N^{-1} e^{lam} r^2, Q = w [ N^2 l(l+1)/(2 r^2) + Phi_c ], X = X0 + c^-2 X1.

Limitation: the rho grid depends on c, and the surface r = R
moves relative to it as c changes, so the discretization errors of E(c) and E do not cancel in
c^2 [E(c) - E]; for the compact star the printed coefficients are off by up to 3e-3 (at c = 128).
The first-order predictions are correct.  Table I of the paper uses s02b, which shoots in r.
"""
import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal

r_, eps_, R_, L_ = sp.symbols("r epsilon R L", positive=True)   # eps = 1/c^2 ; L = l(l+1)
a_ = 2 * eps_ / R_
N_in = sp.Rational(3, 2) * sp.sqrt(1 - a_) - sp.Rational(1, 2) * sp.sqrt(1 - a_ * r_**2 / R_**2)
eml_in = sp.sqrt(1 - a_ * r_**2 / R_**2)          # e^{-lam}
N_out = sp.sqrt(1 - 2 * eps_ / r_)
eml_out = N_out


def pieces(N, eml):
    Phic = (N**2 - 1) / (2 * eps_)
    g = N * eml                                    # d r / d rho
    Vg = g * sp.diff(g, r_) / r_                   # (d^2 r / d rho^2)/r
    p = N * eml * r_**2
    w = r_**2 / (N * eml)
    Q = w * (N**2 * L_ / (2 * r_**2) + Phic)
    return Phic, g, Vg, p, w, Q


num = {}
for tag, (N, eml) in {"in": (N_in, eml_in), "out": (N_out, eml_out)}.items():
    Phic, g, Vg, p, w, Q = pieces(N, eml)
    num[tag] = {k: sp.lambdify((r_, eps_, R_, L_), v, "numpy") for k, v in
                dict(Phic=Phic, g=g, Vg=Vg).items()}
    # first-order coefficients in eps for the Hellmann-Feynman prediction
    for k, v in dict(p=p, w=w, Q=Q).items():
        ser = sp.series(v, eps_, 0, 2).removeO()
        v0 = sp.simplify(ser.coeff(eps_, 0))
        v1 = sp.simplify(ser.coeff(eps_, 1))
        num[tag][k + "0"] = sp.lambdify((r_, R_, L_), v0, "numpy")
        num[tag][k + "1"] = sp.lambdify((r_, R_, L_), v1, "numpy")
    num[tag]["Phi0"] = sp.lambdify((r_, R_), sp.simplify(sp.limit(Phic, eps_, 0)), "numpy")


def f(tag, key, *args):
    out = num[tag][key](*args)
    return np.broadcast_to(out, np.shape(args[0])).astype(float) if np.ndim(out) == 0 else out


def piecewise(key, r, *extra):
    R = extra[1] if key not in ("Phi0",) else extra[0]
    out = np.empty_like(r)
    m_in = r <= R
    out[m_in] = f("in", key, r[m_in], *extra)
    out[~m_in] = f("out", key, r[~m_in], *extra)
    return out


def star_levels(c, R, l, nlev=3, rmax=70.0, h=2.0e-3):
    """Eigenvalues s_n of S_c (finite c) or of H_S (c = inf), Liouville variable rho."""
    L = l * (l + 1)
    if np.isinf(c):
        rho = np.arange(1, int(rmax / h)) * h
        r = rho.copy()
        V = L / (2 * r**2) + piecewise("Phi0", r, R)
    else:
        eps = 1.0 / c**2
        # rho(r) = int_0^r dr'/g(r'),  g = N e^{-lam}
        rf = np.linspace(0.0, rmax * 1.02, 400001)
        gf = piecewise("g", np.maximum(rf, 1e-12), eps, R, L)
        rhof = np.concatenate([[0.0], np.cumsum(0.5 * (1 / gf[1:] + 1 / gf[:-1]) * np.diff(rf))])
        rho = np.arange(1, int(rhof[-1] / h) - 1) * h
        rho = rho[rho < rmax]
        r = np.interp(rho, rhof, rf)
        Nsq = 1 + 2 * eps * piecewise("Phic", r, eps, R, L)
        V = 0.5 * piecewise("Vg", r, eps, R, L) + Nsq * L / (2 * r**2) + piecewise("Phic", r, eps, R, L)
    d = 1.0 / h**2 + V
    e = -0.5 / h**2 * np.ones(len(rho) - 1)
    vals = eigh_tridiagonal(d, e, select="i", select_range=(0, nlev - 1), eigvals_only=True)
    return vals


def newton_eigfun(R, l, n_index, rmax=70.0, h=1.0e-3):
    L = l * (l + 1)
    r = np.arange(1, int(rmax / h)) * h
    V = L / (2 * r**2) + piecewise("Phi0", r, R)
    d = 1.0 / h**2 + V
    e = -0.5 / h**2 * np.ones(len(r) - 1)
    vals, vecs = eigh_tridiagonal(d, e, select="i", select_range=(n_index, n_index))
    psi = vecs[:, 0] / np.sqrt(h)
    return r, vals[0], psi / r      # u = psi / r


def hf_prediction(R, l, n_index):
    L = l * (l + 1)
    r, E0, u = newton_eigfun(R, l, n_index)
    up = np.gradient(u, r)
    tags = np.where(r <= R, "in", "out")
    def pw(key):
        out = np.empty_like(r)
        m = r <= R
        out[m] = f("in", key, r[m], R, L)
        out[~m] = f("out", key, r[~m], R, L)
        return out
    p1, w0, w1, Q1 = pw("p1"), pw("w0"), pw("w1"), pw("Q1")
    numr = np.trapezoid(0.5 * p1 * up**2 + Q1 * u**2 - E0 * w1 * u**2, r)
    den = np.trapezoid(w0 * u**2, r)
    ds = numr / den
    return E0, ds, ds - E0**2 / 2


if __name__ == "__main__":
    for R in (0.5, 2.0):
        print("=" * 78)
        print("Uniform-density star, radius R = %.2f (Bohr units); Buchdahl requires c^2 > 9/(4R) = %.3f" % (R, 9 / (4 * R)))
        for l in (0, 1):
            Einf = star_levels(np.inf, R, l)
            print(" l = %d   Newtonian levels E_n(inf) =" % l, np.array2string(Einf, precision=8))
            print("   c      E_1(c)        E_2(c)        c^2[E_1(c)-E_1]  c^2[E_2(c)-E_2]")
            for c in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
                s = star_levels(c, R, l)
                Ec = c**2 * (np.sqrt(1 + 2 * s / c**2) - 1)       # E = F_c(s), m = 1
                d = c**2 * (Ec - Einf)
                print("  %5.0f  %.9f  %.9f   %+.6f       %+.6f" % (c, Ec[0], Ec[1], d[0], d[1]))
            for ni in (0, 1):
                E0, ds, pred = hf_prediction(R, l, ni)
                print("   first-order prediction n_index=%d: E0=%.8f  ds=%+.6f  -E0^2/2=%+.6f  => coefficient %+.6f" % (
                    ni, E0, ds, -E0**2 / 2, pred))
