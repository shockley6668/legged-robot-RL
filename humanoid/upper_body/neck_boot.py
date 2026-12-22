"""Neck bellows: stretch / fold room over the pitch range, and the STL to print (same wall length as in the CAD, folds pulled apart to ~45 deg, so no supports)."""
import ast,math,os,numpy as np,trimesh
import build_robot as B
src=open(B.H+'/cad/build_upper_body.py').read(); f=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='boot_profile'); exec(ast.get_source_segment(src,f))
Z0,ZC,DZ=270.35,294.,32.                                        # hem and helmet plane in script coordinates, script -> world
RING=dict(r=39.9,bottom=ZC-4+DZ); STACK=6*.6                    # sleeve radius, underside of the lock ring, six walls folded flat
def solid(stretch=1.):
    P=boot_profile(Z0,ZC,stretch=stretch); m=trimesh.creation.revolve(np.array(P+P[:1]),sections=120); m.fix_normals(); return m
if __name__=='__main__':
    lo,hi=B.LIM['np']; zp=B.ORG['head_link'][2]*1000; phi=np.linspace(0,2*np.pi,361); h=(ZC-5-Z0)/6; wall=6*math.hypot(5.4,h)+1.5
    for th in sorted({lo,lo/2,0,hi/2,hi}):
        c,s=math.cos(math.radians(th)),math.sin(math.radians(th)); T=lambda r,z: np.stack([c*r*np.cos(phi)+s*(z-zp),r*np.sin(phi),zp-s*r*np.cos(phi)+c*(z-zp)],-1)
        d=np.linalg.norm(T(RING['r'],RING['bottom'])-np.stack([41.2*np.cos(phi),41.2*np.sin(phi),0*phi+Z0+DZ],-1),axis=1); k=T(46.8,RING['bottom']); room=min((k[:,2]-np.where(k[:,0]<-38,302.5,300.3)))
        print(f'pitch {th:+.0f}: bellows {d.min():.1f}..{d.max():.1f} mm, wall length {wall:.1f} -> {"ok" if d.max()<wall*.97 else "TOO SHORT"}; room for the folds {room:.1f} mm, folded flat {STACK:.1f} -> {"ok" if room>STACK else "TOO TIGHT"}')
    m=solid(1.5); m.apply_translation([0,0,-m.bounds[0][2]]); os.makedirs(B.H+'/print',exist_ok=True); m.export(B.H+'/print/neck_boot_tpu_print.stl'); print('print/neck_boot_tpu_print.stl',m.extents.round(1),'mm, watertight',m.is_watertight,round(m.volume/1000,1),'cm3')
