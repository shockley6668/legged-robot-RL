"""Ray-cast the stereo camera's view cone against the helmet parts (base frame, mm)."""
import numpy as np,trimesh,build_robot as B
CZ=B.ZN+26; M=[(r['part'],B.part_mesh(r)) for r in B.load() if r['link']=='head_link' and 'camera' not in r['part']]
m=trimesh.util.concatenate([x[1] for x in M])
for g,n in((1,'L'),(-1,'R')):
    o=np.array([B.CX+62.2,B.CY+g*35,CZ])          # just behind the front lens vertex
    for lab,h,v in(('H96.8 x V115.6',96.8,115.6),('H115.6 x V96.8',115.6,96.8)):
        a=np.radians(np.linspace(-h/2,h/2,61)); e=np.radians(np.linspace(-v/2,v/2,61)); A,E=np.meshgrid(a,e)
        d=np.stack([np.cos(E)*np.cos(A),np.cos(E)*np.sin(A),np.sin(E)],-1).reshape(-1,3)
        hit=m.ray.intersects_any(np.repeat(o[None],len(d),0),d).reshape(A.shape)
        c=hit[30]; print(n,lab,f'blocked {100*hit.mean():.1f}%  horizontal clear {np.degrees(a[~c]).min():.0f}..{np.degrees(a[~c]).max():.0f}  vertical clear {np.degrees(e[~hit[:,30]]).min():.0f}..{np.degrees(e[~hit[:,30]]).max():.0f}')
