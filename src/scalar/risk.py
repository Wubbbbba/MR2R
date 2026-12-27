"""Cross-fitted scalar risk for constructing the candidate grid.

The scalar calculation uses n=800 and the variance term tau**2/5.
The inputs are noisy training statistics and sampled pixel values.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json,time,math,hashlib
from pathlib import Path
import torch
import numpy as np
from scipy.special import roots_jacobi,roots_hermitenorm

torch.set_num_threads(2)
root=Path.cwd()
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float64)

def target(y,z,t,kind,order=24):
    if kind=='pg':
        e=z-y
        return torch.exp(-gamma*e/(t*t)-gamma**2/(2*t*t))*(y-sig2/(t*t)*(e+gamma))
    flat=y.flatten();zz=z.flatten();out=torch.zeros_like(flat)
    if kind=='gp':
        nn=torch.round(flat/gamma).long()
        assert torch.allclose(flat,nn.double()*gamma)
        for nv in torch.unique(nn).tolist():
            if nv==0:continue
            ix=torch.nonzero(nn==nv,as_tuple=True)[0]
            kk=torch.arange(nv,device='cuda',dtype=torch.float64)
            wt=torch.full_like(kk,ell*gamma)
            for j in range(1,ell):wt*=(kk+j)/(nv+j)
            for block in ix.split(16384):
                v=zz[block,None]
                ratio=((t*t+(v-gamma*nv)**2)/(t*t+(v-gamma*kk)**2))**2
                out[block]=(ratio*wt).sum(1)
    else:
        r,wr=roots_jacobi(order,0,ell-1);r=(r+1)/2;wr/=wr.sum()
        u,wu=roots_hermitenorm(order);wu/=wu.sum()
        rr=tensor(np.repeat(r,order));sh=tensor((np.sqrt(1-r*r)[:,None]*u).ravel());w=tensor((wr[:,None]*wu).ravel())
        batch=min(8192,max(64,6000000//(order*order)))
        for start in range(0,flat.numel(),batch):
            yy=flat[start:start+batch,None];v=zz[start:start+batch,None]-yy*rr-math.sqrt(sig2)*sh
            den=t*t+v*v
            ratio=((t*t+(zz[start:start+batch,None]-yy)**2)/den)**2
            out[start:start+batch]=(ratio*(yy-4*sig2*rr*v/den)*w).sum(1)
    assert torch.isfinite(out).all()
    return out.reshape_as(y)

def transform(z,T,t,q,nodes=80,limit=120):
    # Independent empirical draws from this pair law correspond to n=800 OLS pairs.
    scale=800*(q+t*t)
    g,w=np.polynomial.legendre.leggauss(nodes)
    ss=tensor((g+1)*limit/(2*scale));ww=tensor(w*limit/(2*scale))
    zz=z*z;zt=z*T
    AA=[];HH=[];CC=[]
    for sl in ss.split(4):
        e=torch.exp(-sl[:,None,None]*zz)
        AA.append(e.mean(-1));HH.append((e*zt).mean(-1));CC.append((e*zt.square()).mean(-1))
    return torch.cat(AA).T.contiguous(),torch.cat(HH).T.contiguous(),torch.cat(CC).T.contiguous(),ss,ww

def risks(tr,M,W,folds,t):
    A,H,C,s,w=tr
    n=800;allr=[];allb=[]
    for train,test in [(folds[0],folds[1]),(folds[1],folds[0])]:
        a=W[:,train]@A[train];h=W[:,train]@H[train];c=W[:,train]@C[train]
        eb=(n*h*a**(n-1)*w).sum(1)
        eb2=(n*s*w*(c*a**(n-1)+(n-1)*h*h*a**(n-2))).sum(1)
        mv=W[:,test]@M[test,0];qv=W[:,test]@M[test,1]
        allr.append(mv*(1-2*eb)+(qv+t*t/5)*eb2)
        allb.append(torch.stack((eb,eb2),1))
    return (allr[0]+allr[1])/2,allb


import sys
kind,level=sys.argv[1].split('_')
root=root/sys.argv[1]
factor={'base':1.,'quarter':.25}[level]
gamma=.25*factor;sig2=.0625*factor;ell=int(4/factor)
mom=np.load(root/'moments.npy')
mu,q=mom[:,0],mom[:,1]
m=(q-(0 if kind=='gp' else sig2)-(0 if kind=='gg' else gamma*mu))/(1 if kind=='pg' else 1+1/ell)
noise=q-m
assert np.all(noise>0)
rms=np.sqrt(noise.mean())
print('RMS',rms,'input dB estimate',np.mean(-10*np.log10(noise)),flush=True)
M=tensor(np.column_stack([m,q]))
ids=np.random.default_rng(2026120701).permutation(800)
folds=[torch.as_tensor(f,device='cuda') for f in np.split(ids,2)]
W=tensor(np.ones((1,800))/400.)
Y=tensor(np.load(root/'sample.npy'))
streams=[]
for j,y in enumerate(Y.split(2048,dim=1)):
 torch.manual_seed(2026120703+j)
 e=torch.randn_like(y)
 if kind!='pg': e/=sum(torch.randn_like(y).square() for _ in range(3)).sqrt()
 streams.append((y,e))
def point(t,order=32,nodes=80,limit=120):
 vals=[]
 for y,e in streams:
  z=y+t*e
  T=target(y,z,t,kind,order)
  tr=transform(z,T,t,float(q.mean()),nodes,limit)
  R,_=risks(tr,M,W,folds,t)
  vals.append(float(R[0]))
 assert np.isfinite(vals).all()
 return vals
D={}
def at(i):
 if i not in D:
  t=rms*2**(i/32)
  D[i]=point(t)
  print(i,t,D[i],flush=True)
 return np.mean(D[i])
for i in range(-64,65,4):at(i)
for _ in range(8):
 i=min(D,key=at)
 if i-min(D)>=32 and max(D)-i>=32:break
 at(min(D)-4 if i-min(D)<32 else max(D)+4)
i=min(D,key=at)
for j in range(i-4,i+5):at(j)
i=min(D,key=at)
grid=sorted(D)
center=rms*2**(i/32)
cand=[center*(1-.5*(j/3)**2) for j in (3,2,1,0)]+[center*(1+(j/4)**2) for j in (1,2,3,4)]
checks=[]
for j in (i-32,i,i+32):
 v=at(j);t=rms*2**(j/32)
 hi=point(t,64 if kind=='gg' else 32,120,180)
 checks.append([t,v,np.mean(hi),np.mean(hi)-v])
out=dict(kind=kind,level=level,n=800,J=5,rms=rms,estimated_input_db=np.mean(-10*np.log10(noise)),mu=mu.mean(),m2=m.mean(),q=q.mean(),tau=[rms*2**(j/32) for j in sorted(D)],risk=[D[j] for j in sorted(D)],center=center,candidates=cand,checks=checks)
(root/'curve.json').write_text(json.dumps(out,indent=1))
print('DONE',center,cand,checks,flush=True)

