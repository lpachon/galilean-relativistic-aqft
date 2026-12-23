# Illustrates the matrix element computed in the proof of Proposition 3: its order-eps^2 term, with a remainder consistent with O(eps^4) (eps = 0.1, 0.03, 0.01), and H >= 0, H Omega = 0, H(Omega_F x |2>) = E(Omega_F x |2>), in a truncated two-mode Fock model without translations ((G6) and (G6') are not tested)
"""Numerical illustration of the matrix element in the proof of Proposition 3.

This is an illustration of an algebraic identity, not a check of the proposition: the model has two
modes and no translations, so neither (G6) nor (G6') is tested.

In a truncated Fock model with two modes (total particle number <= 6), with
H = dGamma(h0) (x) 1 + N (x) Y0 + 1 (x) E|2><2|,  Y0 = E' 1 + lam sigma_x,  Y = Y0 + E|2><2|,
h0 a random positive 2x2 matrix, hbar = 0.7, E = 1.3, E' = 0.9 and lam = 0.5, it compares the exact
matrix element used in the proof with its order eps^2,
<Omega_F (x) |2>, e^{isH/hbar} W(eps f) e^{-i(s-t)H/hbar} W(eps g) e^{-itH/hbar} Omega>
= -(hbar eps^2/2) e^{isE/hbar} <f, e^{-i(s-t)h0/hbar} g> <2|e^{-i(s-t)Y/hbar}|1> + O(eps^4),
for eps = 0.1, 0.03 and 0.01: the relative error falls as eps^2, consistent with the O(eps^4) remainder of the exact series given in the proof.
It also checks that H >= 0, H Omega = 0 and H (Omega_F (x) |2>) = E (Omega_F (x) |2>), and that
<2|e^{-i tau Y/hbar}|1> is close to -i tau lam/hbar for small tau.
"""
# Finite-mode illustration of the matrix element in the proof of Prop. 3 (counterexample): <Omega_F x |2>, X Omega> at order eps^2.
# Conventions of the paper: <f,g> antilinear in f; W(g)=exp(i Phi(g)), Phi(g)=(psi(g)+psi^dag(g))/sqrt2,
# psi(g)=sqrt(hbar) sum conj(g_j) a_j (antilinear), psi^dag(g)=sqrt(hbar) sum g_j a_j^dag.
import numpy as np, itertools
from scipy.linalg import expm
rng=np.random.default_rng(1)
hbar=0.7; d=2; Nmax=6
# bosonic Fock space for d modes truncated at total N<=Nmax
states=[s for s in itertools.product(range(Nmax+1),repeat=d) if sum(s)<=Nmax]
idx={s:i for i,s in enumerate(states)}; D=len(states)
def ann(j):
    A=np.zeros((D,D),complex)
    for s in states:
        if s[j]>0:
            t=list(s); t[j]-=1; A[idx[tuple(t)],idx[s]]=np.sqrt(s[j])
    return A
a=[ann(j) for j in range(d)]; ad=[x.conj().T for x in a]
N=sum(ad[j]@a[j] for j in range(d))
h0=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); h0=h0@h0.conj().T  # h0>=0
dGh0=sum(h0[i,j]*ad[i]@a[j] for i in range(d) for j in range(d))
E=1.3; Ep=0.9; lam=0.5
sx=np.array([[0,1],[1,0]],complex); P2=np.diag([0,1]).astype(complex); I2=np.eye(2)
Y0=Ep*I2+lam*sx; Y=Y0+E*P2
IF=np.eye(D)
H=np.kron(dGh0,I2)+np.kron(N,Y0)+np.kron(IF,E*P2)
def W(g):
    psi=np.sqrt(hbar)*sum(np.conj(g[j])*a[j] for j in range(d))
    Phi=(psi+psi.conj().T)/np.sqrt(2)
    return np.kron(expm(1j*Phi),I2)
def U(t): return expm(1j*t*H/hbar)
vac=np.zeros(D); vac[idx[(0,)*d]]=1
Om=np.kron(vac,[1,0]).astype(complex); Om2=np.kron(vac,[0,1]).astype(complex)
f=rng.normal(size=d)+1j*rng.normal(size=d); g=rng.normal(size=d)+1j*rng.normal(size=d)
s,t=0.37,0.21
def pred(eps):
    ov=np.vdot(f, expm(-1j*(s-t)*h0/hbar)@g)
    yy=expm(-1j*(s-t)*Y/hbar)[1,0]
    return -hbar*eps**2/2*np.exp(1j*s*E/hbar)*ov*yy
for eps in [1e-1,3e-2,1e-2]:
    X=U(s)@W(eps*f)@U(-(s-t))@W(eps*g)@U(-t)
    val=np.vdot(Om2,X@Om)
    print(f"eps={eps:.0e}  numeric={val:.6e}  predicted={pred(eps):.6e}  rel.err={abs(val-pred(eps))/abs(pred(eps)):.2e}")
# H >= 0, H Omega = 0 and H Om2 = E Om2 in the truncated model (no translations: (G6), (G6') not tested)
print("min eig H:",np.linalg.eigvalsh(H).min().round(12))
print("H Omega =0:",np.allclose(H@Om,0),"  H Om2 = E Om2:",np.allclose(H@Om2,E*Om2))
print("<2|exp(-i tau Y/hbar)|1> vs -i tau lam/hbar at tau=1e-3:",expm(-1j*1e-3*Y/hbar)[1,0], -1j*1e-3*lam/hbar)
