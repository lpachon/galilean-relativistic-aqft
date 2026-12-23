#!/usr/bin/env python3
# Illustrates Proposition 4(a): values of the kernel K_t(r) of the proof beyond the cone r > v_chi t, against the distance-independent unfiltered kernel (2 pi t)^(-3/2); parts (b) and (c) have no script
"""Locality at bounded energy: illustration of the kernel in the proof of Proposition 4(a).

Units hbar = m0 = 1.  The kernel of chi(h0)^2 e^{i t h0} in three dimensions,
    K_t(r) = (2 pi^2 r)^{-1} int_0^oo psi(k) e^{i t k^2/2} k sin(k r) dk,
    psi(k) = chi(k^2/2)^2,
with chi smooth, chi = 1 on [0, E/2] and chi = 0 on [E, oo), so that E is E_chi of the manuscript;
only its values on [0, oo) enter chi(h0).
The maximal velocity is v = sqrt(2E) (v_chi).  Without the energy filter |K_t(r)| = (2 pi t)^{-3/2}
for every r (distance independent); with it K_t(r) decays faster than any power of r - v t beyond
the cone r > v t (this is proved in the proposition; the printed values illustrate the decay and do not
establish a rate).  Printed: |K_t(r)| for E = 2, t = 1 and 3, and r - v t from -1 to 40.
The curves of Fig. 7 are written to s03_kernel_curve.dat: r - v t, |K_1|, |K_3|.
Parts (b) and (c) of the proposition are not computed here.
"""
import numpy as np

E = 2.0
v = np.sqrt(2 * E)

def chi(e):
    e = np.asarray(e, dtype=float)
    out = np.zeros_like(e)
    out[e <= E / 2] = 1.0
    m = (e > E / 2) & (e < E)
    s = (e[m] - E / 2) / (E / 2)            # in (0,1)
    a = np.exp(-1.0 / s)
    b = np.exp(-1.0 / (1.0 - s))
    out[m] = b / (a + b)                     # smooth step from 1 to 0
    return out

kk = np.linspace(0.0, np.sqrt(2 * E), 400_001)
dk = kk[1] - kk[0]
psi = chi(kk**2 / 2) ** 2

def K(t, r):
    integrand = psi * np.exp(1j * t * kk**2 / 2) * kk * np.sin(kk * r)
    w = np.full_like(kk, dk); w[0] = w[-1] = dk / 2
    return np.sum(w * integrand) / (2 * np.pi**2 * r)

for t in (1.0, 3.0):
    print(f"t = {t}: cone radius v t = {v*t:.3f}; unfiltered |K| = (2 pi t)^(-3/2) = {(2*np.pi*t)**-1.5:.3e} at every r")
    for dr in (-1.0, 0.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        r = v * t + dr
        if r <= 0:
            continue
        print(f"    r - v t = {dr:6.1f}:  |K_t(r)| = {abs(K(t, r)):.3e}")

# the curves of the figure: 60 points in geometric progression up to 12, then steps of 0.25
kk = np.linspace(0.0, np.sqrt(2 * E), 40_001)
dk = kk[1] - kk[0]
psi = chi(kk**2 / 2) ** 2
D = np.concatenate([np.geomspace(1.6, 12.0, 60), np.arange(12.25, 52.01, 0.25)])
with open("s03_kernel_curve.dat", "w") as f:
    f.write("# D = r - v t   |K_t(r)| at t = 1   at t = 3\n")
    for d in D:
        f.write(f"{d:7.3f} {abs(K(1.0, v + d)):.3e} {abs(K(3.0, 3 * v + d)):.3e}\n")
print(f"s03_kernel_curve.dat: {len(D)} points, r - v t from {D[0]:.2f} to {D[-1]:.2f}")
