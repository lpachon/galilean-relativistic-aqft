# Illustrates Lemma A3: the bounds of the proof at sampled points, u1 = 0 on (-R,R), u1 != 0 and |hat u1| below 1e-12 at the sampled k in (-a,3a), for (R,a) = (1,1) and (2,0.7)
"""Numerical illustration of Lemma A3 (spectral gap outside a region); the lemma rests on its proof.

With w(z) = (R^2 - z^2)^{1/2}, Theta = w^4 e^{-2aw}/(w+1)^8 and
u1(x) = e^{iax}(Theta(x+i0) - Theta(x-i0)), as in the proof, it evaluates for (R, a) = (1, 1) and (2, 0.7):
the bounds Re w >= |Im z|, with the identity for (Re w)^2 - (Im z)^2, and |w+1| >= max(1,|w|) at random
points of the plane; the constant C in |Theta(z)| <= C (1+|z|)^{-4} e^{-2a|Im z|}; that u1 = 0 on (-R,R);
the boundary values Theta(x+i0) = s^4 e^{2ias}/(1-is)^8, s = (x^2 - R^2)^{1/2}, and
Theta(x-i0) = conj Theta(x+i0) for x > R; and, by quadrature, that the Fourier transform of u1 is below
1e-12 at the sampled k in (-a, 3a) and of order 1e-3 to 1e-1 at the sampled k outside, with ||u1||_2 > 0. In the code Theta is
called Phi.

For (R, a) = (1, 1) it writes to v02_gap_transform.dat the curve of Fig. 9(b). Since u1(x) = i e^{iax} v(x)
with v(x) = 2 sgn(x) Im Theta(|x|+i0) real and odd, hat u1(k) = 2 int_R^oo v(x) sin((k-a)x) dx is real.
"""
# Numerical illustration of Lemma A3: w(z)=(R^2-z^2)^{1/2} (principal branch, cuts |x|>=R real), Phi=w^4 e^{-2aw}/(w+1)^8,
# u1(x)=e^{iax}(Phi(x+i0)-Phi(x-i0)); claims: Re w>=|Im z|, |w+1|>=max(1,|w|), u1=0 on (-R,R), u1 != 0, hat u1=0 on (-a,3a).
import numpy as np
rng=np.random.default_rng(0)
for R,a in [(1.0,1.0),(2.0,0.7)]:
    z=(rng.uniform(-10,10,200000)+1j*rng.uniform(-10,10,200000))
    w=np.sqrt(R**2-z**2)                    # numpy principal sqrt: Re>=0, cut on negative reals <=> real z, |z|>=R
    x,y=z.real,z.imag
    ident=np.max(abs((w.real**2-y**2)-0.5*((R**2-x**2-y**2)+np.sqrt((R**2-x**2+y**2)**2+4*x**2*y**2))))
    print(f"R={R},a={a}: min(Re w-|Im z|)={np.min(w.real-abs(y)):.2e}, identity err={ident:.1e}, min(|w+1|-max(1,|w|))={np.min(abs(w+1)-np.maximum(1,abs(w))):.2e}")
    # bound |Phi| <= C (1+|z|)^-4 e^{-2a|Im z|}: estimate C
    Phi=w**4*np.exp(-2*a*w)/(w+1)**8
    print("   sup |Phi|(1+|z|)^4 e^{2a|y|} =",np.max(abs(Phi)*(1+abs(z))**4*np.exp(2*a*abs(y))).round(3))
    # boundary values
    d=1e-13
    def Phi_b(xx,sgn): 
        ww=np.sqrt(R**2-(xx+sgn*1j*d)**2); return ww**4*np.exp(-2*a*ww)/(ww+1)**8
    xs=np.linspace(-0.999*R,0.999*R,7); print("   max|u1| on (-R,R):",np.max(abs(Phi_b(xs,1)-Phi_b(xs,-1))))
    # explicit form for x>R: Phi(x+i0)=s^4 e^{2ias}/(1-is)^8
    xx=R+np.array([0.3,1.7,5.0]); s=np.sqrt(xx**2-R**2)
    print("   branch check x>R:",np.allclose(Phi_b(xx,1),s**4*np.exp(2j*a*s)/(1-1j*s)**8,rtol=1e-6),
          " conj:",np.allclose(Phi_b(xx,-1),np.conj(Phi_b(xx,1)),rtol=1e-6))
    # Fourier transform hat u1(k)=int u1(x) e^{-ikx} dx, via x=+-sqrt(R^2+s^2)
    S=4000.0; ns=2_000_001; s=np.linspace(0,S,ns); ds=s[1]-s[0]
    xp=np.sqrt(R**2+s**2); jac=s/xp
    Pp=s**4*np.exp(2j*a*s)/(1-1j*s)**8       # Phi(x+i0), x>R
    Pm=s**4*np.exp(-2j*a*s)/(1+1j*s)**8      # Phi(x+i0), x<-R  (w=+is)
    up=np.exp(1j*a*xp)*(Pp-np.conj(Pp))      # u1(x),  x=+xp
    um=np.exp(-1j*a*xp)*(Pm-np.conj(Pm))     # u1(x),  x=-xp
    def uhat(k):
        f=up*np.exp(-1j*k*xp)*jac+um*np.exp(1j*k*xp)*jac
        return np.sum((f[1:]+f[:-1])/2)*ds
    ks=np.array([-3*a,-2*a,-1.2*a,-0.99*a,-0.5*a,0,0.5*a,1.5*a,2.5*a,2.99*a,3.2*a,4*a,6*a])
    vals=np.array([uhat(k) for k in ks]); nrm=np.sqrt(np.sum(abs(up)**2*jac+abs(um)**2*jac)*ds)
    for k,v in zip(ks,vals): print(f"   k/a={k/a:+.2f}  |hat u1|={abs(v):.3e}")
    print("   ||u1||_2 =",round(nrm,6))

# the curve of the figure, (R,a)=(1,1): v(x)=2 Im Phi(x+i0) for x>R, hat u1(k)=2 int_R^oo v(x) sin((k-a)x) dx, x=sqrt(R^2+s^2)
R,a=1.0,1.0
s=np.linspace(0,400.0,400_001); ds=s[1]-s[0]; xp=np.sqrt(R**2+s**2); jac=s/xp
v=2*(s**4*np.exp(2j*a*s)/(1-1j*s)**8).imag
with open("v02_gap_transform.dat","w") as fh:
    fh.write("# k/a   hat u1(k)   (R,a)=(1,1)\n"); gap=0.0
    for k in np.arange(-60,81)/10:
        g=v*np.sin((k-1)*a*xp)*jac; U=2*np.sum((g[1:]+g[:-1])/2)*ds
        if -1<k<3: gap=max(gap,abs(U))
        fh.write(f"{k:5.1f} {U:+.5f}\n")
print(f"v02_gap_transform.dat: 141 points, k/a from -6 to 8; largest |hat u1| on the grid inside (-a,3a): {gap:.1e}")
