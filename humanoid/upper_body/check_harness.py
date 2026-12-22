"""Harness in the display pose vs all solids: which parts does each cable run through (ends = connectors are ignored for the first/last 9 mm)."""
import numpy as np,fcl,trimesh,json
from scipy.interpolate import CubicSpline
import build_robot as B, check_full as C
def curve(p,step=2.):
    p=np.array(p); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; f=CubicSpline(t,p) if len(p)>2 else (lambda x:p[0]+(p[1]-p[0])*(np.asarray(x)[:,None]/t[-1]))
    return f(np.linspace(0,t[-1],max(3,int(t[-1]/step)+1)))
if __name__=='__main__':
    H=json.load(open(B.H+'/harness.json')); W=[]
    for l,n,m in __import__('route').posed():
        if n.endswith('KEEP'): W+=[(f'{n}{i}',p) for i,p in enumerate(m.split(only_watertight=False)) if len(p.faces)>40]
        else: W.append((n,m))
    W=[(n,m.bounds,m.is_watertight,m,fcl.CollisionObject(C.bvh(m))) for n,m in W]
    for s in H:
        c=curve(s['pts']); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; r=s['d']/2; hit={}
        k=[i for i in range(len(c)) if 9<L[i]<L[-1]-9]
        for n,b,wt,m,o in W:
            I=[i for i in k if np.all(c[i]>b[0]-r) and np.all(c[i]<b[1]+r)]
            for i in I:
                if fcl.collide(o,fcl.CollisionObject(fcl.Sphere(r*.9),fcl.Transform(c[i])),fcl.CollisionRequest(),fcl.CollisionResult()) : hit.setdefault(n,[]).append(L[i])
        print(('OK   ' if not hit else 'HIT  ')+s['name'].ljust(46),{n:f'{min(v):.0f}-{max(v):.0f}/{L[-1]:.0f} n{len(v)} @'+str(c[int(np.argmin(abs(L-np.median(v))))].round(0).astype(int).tolist()) for n,v in hit.items()} or '')
