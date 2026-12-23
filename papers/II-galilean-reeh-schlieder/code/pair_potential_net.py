# Illustrates (does not check) Proposition 1: the boost identity with a pair potential V(x1-x2), [V, U(v)] = 0 and the value of the renormalization constant E(2) (E(2) = 1.64147 for an attractive Gaussian), in a discretized one-dimensional two-particle model
"""Numerical illustration of the algebraic identities behind Proposition 1 (Bose gas with pair interaction).

This is an illustration, not a check of the proposition, which concerns three dimensions, all particle
numbers and the potentials of class (V), and rests on its proof. Here two identities used in that proof
are evaluated in the two-particle sector of a discretized model, in one dimension, on a periodic grid
(hbar = m = 1), for a repulsive and an attractive Gaussian potential:
 (1) the boost identity  U(v)^-1 H U(v) = H + v P + (M/2) v^2  with V(x1-x2)  (U(v) = e^{i m v (x1+x2)});
 (2) V commutes with U(v), both being multiplication operators (V also commutes with the translations,
     since it depends only on x1 - x2);
and one number is computed:
 (3) the lowest eigenvalue e0 of the discretized relative Hamiltonian p^2/(2 mu) + V(r), mu = m/2, which
     is inf spec H on N = 2 in this model (the centre-of-mass energy is >= 0). For the attractive V,
     E(2) = -e0 > 0, and H + E(2) >= 0 on N = 2 then holds by the definition of E(2); it is not tested.
     e0 lies above the bound -n(n-1)||V||_oo/2 = -3 of the proof. For the repulsive V, e0 > 0 is a
     finite-size effect (in infinite volume inf spec = 0), and E(2) = 0.
Equal-time locality holds for every H (F(B,t) = e^{iHt} F(B,0) e^{-iHt}); the dynamics is constrained by
the Bargmann relations (B1), (B4), (B5) and by (G5) and (G6), as the manuscript notes before
Proposition 1. None of the axioms is tested here beyond identities (1) and (2).
"""
import numpy as np
m, L, n = 1.0, 20.0, 64
dx = L/n
x = (np.arange(n) - n//2)*dx
k = 2*np.pi*np.fft.fftfreq(n, d=dx)
X1, X2 = np.meshgrid(x, x, indexing='ij')
K1, K2 = np.meshgrid(k, k, indexing='ij')
def kinetic(psi):
    return np.fft.ifft2((K1**2 + K2**2)/(2*m) * np.fft.fft2(psi))
def momentum(psi):
    return np.fft.ifft2((K1 + K2) * np.fft.fft2(psi))
def dper(d):  # periodic distance
    return (d + L/2) % L - L/2
for name, Vfun in [('repulsive V = 2 exp(-r^2)', lambda r: 2*np.exp(-r**2)),
                   ('attractive V = -3 exp(-r^2)', lambda r: -3*np.exp(-r**2))]:
    V = Vfun(dper(X1 - X2))
    H = lambda psi: kinetic(psi) + V*psi
    rng = np.random.default_rng(0)
    psi = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    psi = np.fft.ifft2(np.fft.fft2(psi) * np.exp(-(K1**2 + K2**2)/1.5))   # smooth (avoids aliasing when the momentum is shifted by m v)
    psi = psi + psi.T                                                    # symmetric (bosons)
    v = 2*np.pi*3/(m*L)                                                  # m v a multiple of 2 pi / L (periodicity)
    Uv = np.exp(1j*m*v*(X1 + X2))
    lhs = np.conj(Uv)*H(Uv*psi)
    rhs = H(psi) + v*momentum(psi) + (2*m/2)*v**2*psi
    print(f'[{name}]')
    print(f'   (1) ||U^-1 H U psi - (H + vP + Mv^2/2) psi|| / ||H psi|| = {np.linalg.norm(lhs-rhs)/np.linalg.norm(H(psi)):.2e}')
    print(f'   (2) ||[V, U(v)] psi|| = {np.linalg.norm(V*(Uv*psi) - Uv*(V*psi)):.2e}')
    # (3) spectrum in the 2-particle sector: the relative and centre-of-mass coordinates separate; the relative one suffices
    #     h_rel = p^2/(2 mu) + V(r), mu = m/2, on a 1D grid
    nr = 512; Lr = 40.0; drr = Lr/nr; r = (np.arange(nr) - nr//2)*drr; kr = 2*np.pi*np.fft.fftfreq(nr, d=drr)
    F = np.fft.fft(np.eye(nr), axis=0)
    T = np.real(np.fft.ifft((kr**2/(2*(m/2)))[:, None]*F, axis=0))
    hrel = 0.5*(T + T.T) + np.diag(Vfun(r))
    e0 = np.linalg.eigvalsh(hrel)[0]
    print(f'   (3) inf spec of h_rel (sector N=2, P=0) = {e0:.5f}  ->  E(2) = {max(0.0, -e0):.5f};  H + E(2) >= 0 on N=2 by the definition of E(2) (not tested)')
print('\nIllustration only: in this discretized model of two particles in one dimension the boost identity (1) and')
print('[V, U(v)] = 0 (2) hold to rounding error, and E(2) is computed for the two potentials.')
print('Proposition 1 (three dimensions, all n, class (V)) rests on its proof, not on this script.')
