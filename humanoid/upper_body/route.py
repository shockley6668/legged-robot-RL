"""Auto-router: replaces the hand-drawn mid points in harness.json by collision-free paths (voxel A*, zero pose).
The first/last points (connectors) and the listed must-pass points are kept."""
import numpy as np,json,heapq,trimesh,sys
from scipy.ndimage import distance_transform_edt,map_coordinates,gaussian_filter1d
import build_robot as B, check_full as C
h=2.5; LO=np.array([-135,-190,-345.]); HI=np.array([150,190,430.]); N=np.ceil((HI-LO)/h).astype(int)
POSE={j[0]:j[8] for j in B.J}            # display pose: legs straight, arms slightly out, elbows bent
def posed():
    T=C.fk(POSE); o=[]
    for l,n,m in C.world(): m=m.copy(); m.apply_transform(T[l]); o.append((l,n,m))
    return o
def pose_points(S):
    T=C.fk(POSE); X=lambda l,p:(T[l]@np.r_[p,1])[:3]
    for s in S:
        if 'via' in s: s['via']=[(X(s['a'],v)*.5+X(s['b'],v)*.5).tolist() for v in s['via']]
        s['p0'],s['p1']=s['pts'][0],s['pts'][-1]; n=len(s['pts'])-1; s['pts']=[((1-i/n)*X(s['a'],p)+i/n*X(s['b'],p)).round(2).tolist() for i,p in enumerate(s['pts'])]
def field():
    occ=np.zeros(N,bool)
    for l,n,m in posed():
        k=max(2000,int(m.area/(h*.45)**2)); p,_=trimesh.sample.sample_surface(m,min(k,900000),seed=1); i=((p-LO)/h).astype(int); i=i[np.all((i>=0)&(i<N),1)]; occ[tuple(i.T)]=True
    return distance_transform_edt(~occ)*h
G=[(a,b,c) for a in(-1,0,1) for b in(-1,0,1) for c in(-1,0,1) if (a,b,c)!=(0,0,0)]; GL=[np.sqrt(a*a+b*b+c*c)*h for a,b,c in G]
def astar(D,a,b,need,free=11.):
    ia,ib=[tuple(np.clip(((np.array(p)-LO)/h).astype(int),0,N-1)) for p in(a,b)]; A,Bp=np.array(ia),np.array(ib); lo=np.maximum(np.minimum(A,Bp)-int(75/h),0); hi=np.minimum(np.maximum(A,Bp)+int(75/h),N-1)
    g={ia:0.}; par={}; q=[(0,ia)]; done=set(); fr2=(free/h)**2
    while q:
        _,u=heapq.heappop(q)
        if u in done: continue
        done.add(u)
        if u==ib:
            P=[u]
            while P[-1]!=ia: P.append(par[P[-1]])
            return LO+(np.array(P[::-1])+.5)*h
        for (dx,dy,dz),L in zip(G,GL):
            v=(u[0]+dx,u[1]+dy,u[2]+dz)
            if v in done or not(lo[0]<=v[0]<=hi[0] and lo[1]<=v[1]<=hi[1] and lo[2]<=v[2]<=hi[2]): continue
            d=D[v]; nr=min((v[0]-ia[0])**2+(v[1]-ia[1])**2+(v[2]-ia[2])**2,(v[0]-ib[0])**2+(v[1]-ib[1])**2+(v[2]-ib[2])**2)<fr2
            if d<need and not nr: continue
            c=g[u]+L*(1+(2.5*max(0,(need+3-d)/3) if d<need+3 else 0)+.012*max(0,d-10)+(6 if nr and d<need else 0))
            if c<g.get(v,1e9): g[v]=c; par[v]=u; heapq.heappush(q,(c+h*np.sqrt((v[0]-ib[0])**2+(v[1]-ib[1])**2+(v[2]-ib[2])**2),v))
    return None
def clear(D,p): return map_coordinates(D,((np.asarray(p)-LO)/h-.5).T,order=1,mode='nearest')
def smooth(D,P,need):
    best=P
    for sg in(1,2,3,4.5,6):
        Q=np.stack([gaussian_filter1d(P[:,k],sg,mode='nearest') for k in range(3)],1); Q[0],Q[-1]=P[0],P[-1]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]; m=(L>11)&(L<L[-1]-11)
        if m.any() and clear(D,Q[m]).min()<need-.4: break
        best=Q
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(best,axis=0),axis=1))]; n=max(3,int(round(L[-1]/16))+1); return np.stack([np.interp(np.linspace(0,L[-1],n),L,best[:,k]) for k in range(3)],1)
_D=None
def _one(s):
    D=_D; key=[s['pts'][0]]+s.get('via',[])+[s['pts'][-1]]
    from check_harness import curve
    c=curve(s['pts']); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; m=(L>9)&(L<L[-1]-9)
    if m.any() and clear(D,c[m]).min()>s['d']/2+h*.5: return dict(s,routed=True,gap_mm='hand')          # hand-drawn route is already free
    for gap in(1.5,.8,.2):
        need=s['d']/2+gap+h*.35; seg=[]
        for a,b in zip(key[:-1],key[1:]):
            seg.append(astar(D,a,b,need))
            if seg[-1] is None: break
        if all(x is not None for x in seg):
            P=np.vstack([seg[0]]+[x[1:] for x in seg[1:]]); P[0],P[-1]=key[0],key[-1]; return dict(s,pts=smooth(D,P,need).round(1).tolist(),gap_mm=gap,routed=True)
    return dict(s,routed=False)
def route(S,D):
    """routes all segments in place, one process each"""
    global _D; import multiprocessing as mp; _D=D
    with mp.get_context('fork').Pool(6) as p: R=p.map(_one,S,chunksize=1)
    for s,r in zip(S,R): s.update(r)
    return [s['name'] for s in S if not s['routed']]
if __name__=='__main__':
    import harness as X
    S=X.rob(); pose_points(S); D=field(); bad=route(S,D); X.lengths(); json.dump(S,open(B.H+'/harness.json','w'),indent=1)
    for s in S: print(('ok  ' if s['routed'] else 'FAIL')+f" gap {s.get('gap_mm','-')} {s['name']:46s} route {s['route_mm']:4d} span {s['span_min']}-{s['span_max']} cut {s['cut_mm']}")
    print('not routed:',bad,'total m',round(sum(s['cut_mm'] for s in S)/1000,2))
