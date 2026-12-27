"""Compute scalar reference intervals on the CPU and check neighboring sample sizes.
Usage: python scalar.py 1 full pg_quarter ... (2 for refined numerical integration,
pooled for moment inversion from sample.npy itself)."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
import numpy as np,sys,json,functools,math,time
from scipy.special import roots_legendre,roots_jacobi,roots_hermitenorm,wofz
from scipy.optimize import minimize_scalar,brentq
import csv
from pathlib import Path
with (Path(__file__).resolve().parents[2]/'results/reference_intervals.csv').open() as fh:
 refs={r['group']:(int(r['N']),float(r['L']),float(r['U'])) for r in csv.DictReader(fh)}


def compress(y,h):
 # Two nodes per bin, matching raw moments through degree three
 i=np.floor(y/h).astype(int); i-=i.min()
 b=lambda w:np.bincount(i,weights=w)
 n=np.bincount(i);keep=n>0
 m=b(y)/np.maximum(n,1);v=y-m[i]
 d=b(v**2);a=b(v**3)/np.maximum(d,1e-24)/2
 s=np.sqrt(a*a+d/np.maximum(n,1))
 w=(1+a/np.maximum(s,1e-24))/2
 return np.r_[(m+a-s)[keep],(m+a+s)[keep]],np.r_[(n*w)[keep],(n*(1-w))[keep]]/y.size
@functools.lru_cache(None)
def gh(n):
 x,w=roots_hermitenorm(n);return x,w/w.sum()
def ggconv(x,sd,t):
 # Gaussian convolution of h_t = Cauchy_t - t*d_t Cauchy_t, and derivative in x.
 # For large normalized arguments integrate a smooth rational function instead
 # of subtracting terms in the Faddeeva derivative recurrence.
 den=np.sqrt(2)*sd
 z=(x+1j*t)/den; mask=abs(z)<9
 f=np.zeros_like(x);df=f.copy()
 u=z[mask];g=wofz(u);dg=-2*u*g+2j/np.sqrt(np.pi);ddg=-2*(g+u*dg)
 f[mask]=(g.real+u.imag*dg.imag)/(den*np.sqrt(np.pi))
 df[mask]=(dg.real+u.imag*ddg.imag)/(den*den*np.sqrt(np.pi))
 a=x[~mask];b=np.zeros_like(a);d=b.copy()
 for v,w in zip(*gh(10)):
  r=a-sd*v;k=1/(r*r+t*t);b+=w*k*k;d+=w*k*k*k*r
 f[~mask]=2*t**3/np.pi*b;df[~mask]=-8*t**3/np.pi*d
 assert np.all(f>0)
 return f,df
class Study:
 def __init__(self,g,refine,mode):
  self.g=g;model,l=g.split('_');self.model=model
  a=.25 if l=='quarter' else 1
  self.sig=np.sqrt(.0625*a);self.gam=.25*a;self.L=int(4/a)
  y=np.load(g+'/sample.npy').astype(float).ravel()
  assert len(y)==800*4096
  mu,q=np.load(g+'/moments.npy').mean(0)[:2] if mode=='full' else (y.mean(),(y*y).mean())
  self.q=q;self.m=(q-(model!='gp')*.0625*a-(model!='gg')*.25*a*mu)/(1+(model!='pg')*.25*a)
  self.d=q-self.m;self.r0=self.m*self.d/q
  self.ref=refine
  if model=='gp':
   ys,num=np.unique(y,return_counts=True)
   assert np.allclose(ys/self.gam,np.round(ys/self.gam))
   wy=num/y.size
   n=np.round(ys/self.gam).astype(int)[:,None]
   k=np.arange(n.max())[None,:]
   W=(k<n)*float(self.L*self.gam)
   for j in range(1,self.L):W*=(k+j)/(n+j)
   self.wgp=W
  else: ys,wy=compress(y,.085/refine)
  self.y=ys[:,None]
  if model=='pg':
   v,w=gh(48*refine)
  else:
   u,w=roots_legendre((144 if model=='gp' else 72)*refine)
   v=np.tan(np.pi/2*u)
   w=w*np.cos(np.pi/2*u)**2
  if model=='gg':
   x,b=roots_jacobi(16*refine,0,self.L-1)
   self.r=(x+1)/2;self.wr=b/b.sum()
  self.v=v[None,:];self.w=(wy[:,None]*w).ravel()
  self.step=.32/refine**.5
  self.s=np.exp(np.arange(-28,17,self.step))
  self.log={}
 def bank(self,t):
  v,y=self.v,self.y;z=y+t*v;g=self.gam
  if self.model=='pg':
   # Exact Gaussian tilting, different shifts for the three Laplace transforms
   for k in range(3):
    x=z-k*g
    ww=self.w*((x*(y-self.sig**2/t*(v+(1-k)*g/t)))**k).ravel()*np.exp(k*(k-1)*.5*(g/t)**2)
    yield (x*x).ravel(),ww[:,None]
   return
  if self.model=='gp':
   T=np.zeros_like(z)
   for j,b in enumerate(self.wgp.T):
    T+=b[:,None]*((t*t+(z-y)**2)/(t*t+(z-g*j)**2))**2
  else:
   T=np.zeros_like(z)
   for r,b in zip(self.r,self.wr):
    f,df=ggconv(z-r*y,self.sig*np.sqrt(1-r*r),t)
    T+=b*(y*f+self.sig**2*r*df)
   T*=np.pi*t/2*(1+v*v)**2
  zt=(z*T).ravel()
  yield (z*z).ravel(),self.w[:,None]*np.stack([np.ones_like(zt),zt,zt**2],axis=1)
 @functools.lru_cache(1000)
 def transforms(self,t):
  res=[]
  for x,w in self.bank(t):
   # Cubic interpolation on log(z^2) to accelerate the Laplace sums
   h=.034/self.ref
   a=np.log(np.maximum(x,1e-40))/h;i=np.floor(a).astype(int);a-=i
   m=i.min();i-=m
   b=np.zeros((i.max()+4,w.shape[1]))
   for j,wt in enumerate([-a*(a-1)*(a-2)/6,(a+1)*(a-1)*(a-2)/2,-(a+1)*a*(a-2)/2,(a+1)*a*(a-1)/6]):
    for k,col in enumerate(w.T):
     b[j:j+len(b)-3,k]+=np.bincount(i,weights=wt*col)
   nodes=np.exp((np.arange(len(b))+m-1)*h)
   hit=b.any(1)
   res.append(np.exp(-self.s[:,None]*nodes[hit])@b[hit])
  A,H,C=np.column_stack(res).T
  return A,H,C
 def risk(self,t,n,inv=1.):
  a,h,c=self.transforms(float(t))
  s=self.s;n=np.asarray(n)[...,None]
  fac=n*self.step*s*a**(n-2)
  e1=(fac*a*h).sum(-1)
  e2=(fac*s*(c*a+(n-1)*h*h)).sum(-1)
  return self.m*(1-2*e1)+(self.q+inv*t*t)*e2
 def opt(self,n):
  if n not in self.log:
   o=minimize_scalar(lambda t:self.risk(t,n),bounds=(np.sqrt(self.d)*.09,np.sqrt(self.d)*1.20),method='bounded',options={'xatol':2e-7})
   self.log[n]=(o.fun,o.x)
  return self.log[n]
 def run(self,mode):
  n0,l0,u0=refs[self.g]
  n=n0
  for it in range(9):
   c,t=self.opt(n);dc=c-self.d
   if dc<0 and self.opt(n-1)[0]>=self.d:break
   slope=self.risk(t,n+1)-c
   n+=int(np.floor(-dc/slope))+1
  else:raise ValueError('threshold')
  r=self.r0;q=self.q;m=self.m
  D=c-r;u=np.sqrt(q*np.sqrt(q*D)/(m-np.sqrt(q*D)))
  u1=np.sqrt(m*m/(m-c)-q)
  target=lambda x:self.risk(x,n,0)-(2*c-r)
  low=t*.65
  while target(low)<0:low*=.8
  L=brentq(target,low,t,xtol=2e-8)
  out=dict(key=self.g,mode=mode,ref=self.ref,m=m,q=q,d=self.d,r0=r,N=n,c=c,t=t,prev=self.opt(n-1)[0]-self.d,current=dc,L=L,U=u,U1=u1)
  return out
if __name__=='__main__':
 level=int(sys.argv[1]);mode=sys.argv[2]
 for key in sys.argv[3:] or refs:
  start=time.time()
  x=Study(key,level,mode);res=x.run(mode)
  print(key,round(time.time()-start,1),res['N'],*[round(res[k],9) for k in ['t','L','U','U1','prev','current']],flush=True)
  Path(f'{mode}{level}_{key}.json').write_text(json.dumps(res,indent=2))
