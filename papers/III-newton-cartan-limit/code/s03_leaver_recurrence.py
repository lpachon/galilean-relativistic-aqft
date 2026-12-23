"""s03 — Derive (symbolically) Leaver's three-term recurrence for quasi-bound states of the
massive Klein-Gordon field on Schwarzschild (units G=c=hbar=1, M=1, field mass mu, alpha = M mu).

Radial equation (Phi = R(r) Y_lm e^{-i w t}):
    Delta R'' + Delta' R' + [w^2 r^4/Delta - l(l+1) - mu^2 r^2] R = 0 ,   Delta = r(r-2).
Ansatz (Leaver 1985; Dolan 2007 for the massive case):
    R = (r-2)^{-2 i w} r^{2 i w + chi - 1} e^{q r} Y(u),  Y = sum_n a_n u^n,  u = (r-2)/r,
    q = -sqrt(mu^2 - w^2) (Re q < 0: decay at infinity),  chi = (mu^2 - 2 w^2)/q,
    (r-2)^{-2iw}: ingoing at the future horizon.
We write ODE/pref = A(u) Y'' + B(u) Y' + C(u) Y using the logarithmic derivative of the prefactor,
eliminate mu^2 = q^2 + w^2, and read off the recurrence
    alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0 .
The coefficients are written to s03_leaver_coeffs.txt, which s03c reads.
"""
import sympy as sp

r, w, q, u, n = sp.symbols("r w q u n")
l = sp.symbols("l")
mu2 = q**2 + w**2
chi = (mu2 - 2 * w**2) / q
Delta = r * (r - 2)
L1 = -2 * sp.I * w / (r - 2) + (2 * sp.I * w + chi - 1) / r + q          # (log pref)'
L2 = sp.diff(L1, r) + L1**2                                               # pref''/pref
U = (r - 2) / r
U1, U2 = sp.diff(U, r), sp.diff(U, r, 2)
A = Delta * U1**2
B = Delta * (2 * L1 * U1 + U2) + sp.diff(Delta, r) * U1
C = Delta * L2 + sp.diff(Delta, r) * L1 + (w**2 * r**4 / Delta - l * (l + 1) - mu2 * r**2)
rr = 2 / (1 - u)
A, B, C = [sp.simplify(sp.together(t.subs(r, rr))) for t in (A, B, C)]
den = sp.lcm(sp.lcm(sp.fraction(sp.together(A))[1], sp.fraction(sp.together(B))[1]),
             sp.fraction(sp.together(C))[1])
A, B, C = [sp.factor(sp.cancel(t * den)) for t in (A, B, C)]
g = sp.gcd(sp.gcd(sp.Poly(A, u), sp.Poly(B, u)), sp.Poly(C, u)).as_expr()
A, B, C = [sp.expand(sp.cancel(t / g)) for t in (A, B, C)]
print("common factor removed:", sp.factor(g))
for name, t in (("A", A), ("B", B), ("C", C)):
    print(name, "(u) =", sp.collect(t, u))
PA, PB, PC = sp.Poly(A, u), sp.Poly(B, u), sp.Poly(C, u)
print("degrees:", PA.degree(), PB.degree(), PC.degree())
coeffs = {}
for shift in range(-3, 4):
    tot = 0
    for i, Ai in enumerate(reversed(PA.all_coeffs())):
        if i - 2 == -shift:
            tot += Ai * n * (n - 1)
    for i, Bi in enumerate(reversed(PB.all_coeffs())):
        if i - 1 == -shift:
            tot += Bi * n
    for i, Ci in enumerate(reversed(PC.all_coeffs())):
        if i == -shift:
            tot += Ci
    if sp.simplify(tot) != 0:
        # tot multiplies a_n where n = k + shift, in the coefficient of u^k; re-index to a_{k+shift}
        coeffs[shift] = sp.expand(tot.subs(n, sp.Symbol("k") + shift))
k = sp.Symbol("k")
print("nonzero shifts (coefficient of a_{k+s} in [u^k]):", sorted(coeffs))
for s_, v in sorted(coeffs.items()):
    print("  s=%+d :" % s_, sp.factor(v))
# normalize: alpha_k a_{k+1} + beta_k a_k + gamma_k a_{k-1} = 0
with open("s03_leaver_coeffs.txt", "w") as f:
    for s_, v in sorted(coeffs.items()):
        f.write("%d|%s\n" % (s_, sp.sstr(v)))
print("written s03_leaver_coeffs.txt")
# sanity: the indicial equation at u = 0. The series starts at a_0 (a_{-1} := 0 by the ansatz), so the
# condition is alpha_{-1} = 0, with roots rho = 0 (ingoing) and 4 i w (outgoing); gamma_0 need not vanish
# and is never used (s03c and s03d start the continued fraction at beta_0 + alpha_0 R_1).
rho = sp.Symbol("rho")
print("indicial polynomial at u=0:", sp.factor(coeffs[1].subs(k, rho - 1)))   # q**2*rho*(rho - 4*I*w)
print("alpha_{-1} (must be 0: the series starts at a_0, with a_{-1} := 0):", sp.simplify(coeffs[1].subs(k, -1)))
print("gamma_k =", sp.factor(coeffs[-1]), "; gamma_0 = (q + I*w)**4 need not vanish and is never used")
