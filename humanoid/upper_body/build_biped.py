"""Rewrites the inertials and motor limits of resources/biped/urdf/biped.urdf from its own meshes and masses.json. Geometry, joints and meshes stay untouched."""
import numpy as np,trimesh,xml.etree.ElementTree as ET
import build_robot as B
U=B.BI+'/urdf/biped.urdf'; O=B.MASS['original_biped']; HW=(.040,.080,.100)      # box assumed for the boards and wires in the front pod [m]
box=lambda m,s:np.diag([m*(s[1]**2+s[2]**2),m*(s[0]**2+s[2]**2),m*(s[0]**2+s[1]**2)])/12
def covers(l):
    """printed parts of the original robot that the full humanoid does not use, as (m,c,I) in the link frame"""
    m=trimesh.load(B.H+f'/meshes/biped_split/{l}_drop.stl'); m.merge_vertices(); m.apply_translation(-B.ORG[l]*1000); m.apply_scale(.001); o=[]
    for p in m.split(only_watertight=False):
        v=abs(p.volume)*1e6
        if v<5 or 368<v<370: continue                   # screws (counted in the lump), and the dummy block inside the front pod
        o.append(B.mesh_mass(abs(p.volume)*B.RHO[O['foot_disc_mat'] if l[1]=='4' and v<6 else O['foot_mat'] if l[1]=='4' else O['covers_mat']],p))
    return o
def links():
    R={}
    for l in B.SPL:
        P=B.retained(l)+(covers(l) if l[1] not in '01' else [])
        if l!='base_link': R[l]=B.extra(l,P); continue
        M,c=O[l]['g']/1000,np.array(O[l]['com_mm'])/1000; m,q,_=B.comb(P); r=M-m; assert .1<r<.5,r; x=(M*c-m*q)/r        # what is left must sit here to give the known CoM
        print(f'pelvis: parts {m:.3f} kg at {np.round(q*1000,1)} mm, boards + wires + screws {r:.3f} kg at {np.round(x*1000,1)} mm'); R[l]=B.comb(P+[(r,x,box(r,HW))])
    b=O['battery']; R['battery_link']=(b['g']/1000,np.zeros(3),box(b['g']/1000,np.array(b['size_mm'])/1000)); return R
def write(out=U):
    T=ET.parse(U); r=T.getroot(); L=links()
    for e in r.findall('link'):
        m,c,I=L[e.get('name')]; i=e.find('inertial'); i.find('origin').set('xyz',B.f(np.round(c,9)+0.)); i.find('mass').set('value',f'{m:.6g}')
        for n,a,b in(('ixx',0,0),('ixy',0,1),('ixz',0,2),('iyy',1,1),('iyz',1,2),('izz',2,2)): i.find('inertia').set(n,f'{I[a,b]+0.:.6e}')
    for j in r.findall('joint'):
        if j.get('type')=='revolute': mo=B.LEGM[j.get('name')[3]]; q=j.find('limit'); q.set('effort',f"{mo['peak']:g}"); q.set('velocity',f"{mo['vel']:.4g}")
    T.write(out,encoding='utf-8',xml_declaration=True); return L
if __name__=='__main__':
    L=write()
    for l,(m,c,I) in L.items(): print(f'{l:15s}{m:.4f} kg  com {np.round(c*1000,1)} mm  I {np.array([I[0,0],I[1,1],I[2,2]]).round(6)}')
    print('BIPED %.3f kg'%sum(x[0] for x in L.values()))
