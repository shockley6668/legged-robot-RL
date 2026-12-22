"""Independent check of resources/biped/urdf/biped.urdf: MuJoCo integrates the original STL pieces itself (none of the inertia code of build_robot.py / build_biped.py) and the result must have the same dynamics."""
import json,os,sys,numpy as np,trimesh,mujoco,xml.etree.ElementTree as ET
from slices import sliced
H=os.path.dirname(os.path.abspath(__file__)); D=H+'/../../resources/biped/'; U=sys.argv[1] if len(sys.argv)>1 else D+'urdf/biped.urdf'; R=ET.parse(U).getroot(); bad=[]
def ok(name,cond,info=''): print(('ok   ' if cond else 'FAIL ')+name,info); bad.append(name) if not cond else None
vec=lambda s:np.array([float(x) for x in s.split()]); X=lambda q:q@q*np.eye(3)-np.outer(q,q)
L={l.get('name'):l for l in R.findall('link')}; JN={j.get('name'):j for j in R.findall('joint')}
def inert(l):
    i=L[l].find('inertial'); g=lambda k:float(i.find('inertia').get(k)); return float(i.find('mass').get('value')),vec(i.find('origin').get('xyz')),np.array([[g('ixx'),g('ixy'),g('ixz')],[g('ixy'),g('iyy'),g('iyz')],[g('ixz'),g('iyz'),g('izz')]])
ok('structure: 12 links, 10 motors, 1 fixed joint',len(L)==12 and sorted(j.get('type') for j in JN.values())==['fixed']+['revolute']*10)
e=[]; g=[]
for l in L: m,c,I=inert(l); w=np.linalg.eigvalsh(I); e.append(min(m,w[0],w[0]+w[1]-w[2]))
ok('masses positive, inertias physically possible',min(e)>0)
d=0
for l in [l for l in L if l[0]=='L']: (m,c,I),(n,q,K)=inert(l),inert('R'+l[1:]); S=np.diag([1,-1,1]); d=max(d,abs(m/n-1),np.abs(c-S@q).max()/.05,np.abs(I-S@K@S).max()/np.trace(I))
ok('left = mirrored right',d<.03,f'{d*100:.2f} %')
RPM=2*np.pi/60; e=[]
for n,j in JN.items():
    if j.get('type')=='fixed': continue
    T,w=(11,226) if n[3] in '04' else (20,194.2); q=j.find('limit'); e+=[abs(float(q.get('effort'))/T-1),abs(float(q.get('velocity'))/w/RPM-1)]
ok('effort and speed = Damiao catalogue, 24 V (J6006: 11 Nm 226 rpm, J8006: 20 Nm 194.2 rpm)',max(e)<.002)
c=open(H+'/../../biped_rl/robots/biped.py').read(); import re
ef=[float(x) for x in re.findall(r'effort_limit_sim=([\d.]+)',c)]; ve=[float(x) for x in re.findall(r'velocity_limit_sim=([\d.]+)',c)]
ok('biped_rl/robots/biped.py uses the same limits (hip yaw, hip/knee, ankle)',ef==[11,20,11] and np.allclose(ve,[226*RPM,194.2*RPM,226*RPM],rtol=.002),(ef,ve))
# piece-by-piece robot. Each piece: identified by volume [cm3] -> mass in kg, or density
CF,AL,PR=1550,2700,1050; J6=lambda v:111<v<112.5 or 84<v<85 or 5.7<v<5.9
def classify(l,v,p):
    k=l[1]
    if 205<v<215: return .559,None
    if l=='base_link': return (None,None) if J6(v) or 368<v<370 or v<5 else (None,CF if 94<v<95 or 80<v<81 or 15.5<v<16.5 else PR)
    if k=='0': return None,AL
    if k=='1': return None,AL if v>20 else CF
    if k=='2': return None,CF if 60<v<70 else PR
    if k=='3': return (None,None) if J6(v) or v<5 else (None,AL if 55<v<65 else PR)
    return None,PR if v>20 else CF
PJ=json.load(open(H+'/meshes/parts/parts.json')); W=trimesh.load(H+'/meshes/parts/'+next(r['file'] for r in PJ if 'J6006' in r['part'])); W.merge_vertices(); W.apply_scale(.001); W.apply_translation(-W.bounds.mean(0)); hz=W.extents[2]/2
if W.center_mass[2]>0: W.apply_transform(np.diag([1,-1,-1,1.]))
W.apply_translation([0,0,hz])                          # J6006 solid: output face at z=0, driver housing towards +z
def motor(face,axis): q=W.copy(); q.apply_transform(trimesh.geometry.align_vectors([0,0,1],axis)); q.apply_translation(face); return q
LUMP=dict(L0_Link=.010,L1_Link=.010,R0_Link=.010,R1_Link=.010); n=0
s=mujoco.MjSpec.from_file(U); s.compiler.balanceinertia=0; s.compiler.fusestatic=0; s.body('base_link').add_freejoint(); [s.delete(x) for x in list(s.geoms)]; [s.delete(x) for x in list(s.meshes)]
A=s.compile(); s2=s.copy()
for l in L:
    b=s2.body(l); b.explicitinertial=0; M=0; k=-1 if l[0]=='R' else 1; P=[]
    if l=='battery_link': b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,size=[.02,.03,.06],mass=.6); continue
    m=trimesh.load(D+f'meshes/{l}.STL'); m.merge_vertices()
    for p in m.split(only_watertight=False):
        if np.prod(p.extents)<1e-6: continue
        v=abs(p.volume)*1e6; kg,rho=classify(l,v,p)
        if kg or rho: P.append((p,kg,rho))
    if l=='base_link': P+=[(motor((-.002787,y,.0539),[0,0,1]),.335,None) for y in(.053542,-.053184)]
    if l[1]=='3': P.append((motor((0,k*.0255,-.14049),[0,-k,0]),.335,None))
    for p,kg,rho in P:
        n+=1; nm=f'p{n}'
        if p.is_watertight:
            kg=kg or abs(p.volume)*rho; s2.add_mesh(name=nm,uservert=p.vertices.astype(np.float32).ravel(),userface=p.faces.ravel(),inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT); b.add_geom(name=nm,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=nm,mass=kg)
        else:
            V,c,I=sliced(p); kg=V*rho; w,Q=np.linalg.eigh(I/V); Q[:,0]*=np.sign(np.linalg.det(Q)); t=np.zeros(4); mujoco.mju_mat2Quat(t,Q.ravel()); b.add_geom(name=nm,type=mujoco.mjtGeom.mjGEOM_BOX,pos=c,quat=t,size=np.sqrt(3*(w.sum()/2-w)),mass=kg)
        M+=kg
    if l=='base_link':                                 # electronics: whatever closes the known 2.5 kg and CoM, as a 40x80x100 mm box
        s3=mujoco.MjSpec(); q=s3.worldbody.add_body(); print(f'     pelvis parts {M:.3f} kg, rest {2.5-M:.3f} kg'); REST=2.5-M
        mc=sum((g_.mass*(np.array(g_.pos) if g_.type==mujoco.mjtGeom.mjGEOM_BOX else p.center_mass) for g_,(p,_,_) in zip(b.geoms,P)),np.zeros(3)); b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=(2.5*np.array([.0097,-.0005,.021])-mc)/REST,size=[.02,.04,.05],mass=REST)
    else:
        x=LUMP.get(l,.015)
        for g_ in b.geoms: g_.mass*=(M+x)/M
s2.compiler.inertiafromgeom=mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE; Bm=s2.compile(); assert np.abs(A.body_inertia-Bm.body_inertia).max()>0
def full(M,b): Q=np.zeros(9); mujoco.mju_quat2Mat(Q,M.body_iquat[b]); Q=Q.reshape(3,3); return Q@np.diag(M.body_inertia[b])@Q.T
N=lambda a:A.body(int(np.argmax(a))+1).name
dm=np.abs(A.body_mass/np.maximum(Bm.body_mass,1e-9)-1)[1:]; dc=np.linalg.norm(A.body_ipos-Bm.body_ipos,axis=1)[1:]*1000; di=[np.abs(full(A,b)-full(Bm,b)).max()/np.trace(full(Bm,b)) for b in range(1,A.nbody)]
ok('mass of every link',dm.max()<.005,f'{n} pieces, total {A.body_mass.sum():.4f} / {Bm.body_mass.sum():.4f} kg, max {dm.max()*100:.3f} % at {N(dm)}'); ok('CoM of every link',dc.max()<.35,f'max {dc.max():.3f} mm at {N(dc)}'); ok('inertia of every link',max(di)<.01,f'max {max(di)*100:.2f} % at {N(di)}')
rng=np.random.default_rng(0); a,b=mujoco.MjData(A),mujoco.MjData(Bm); em=eg=0
for _ in range(200):
    q=np.zeros(A.nq); q[2]=.5; t=rng.normal(size=4); q[3:7]=t/np.linalg.norm(t); q[7:]=rng.uniform(A.jnt_range[1:,0],A.jnt_range[1:,1]); Y=[]
    for M,d_ in((A,a),(Bm,b)): d_.qpos[:]=q; mujoco.mj_forward(M,d_); F=np.zeros((M.nv,M.nv)); mujoco.mj_fullM(M,F,d_.qM) if 'qM' in (mujoco.mj_fullM.__doc__ or '') else mujoco.mj_fullM(M,d_,F); Y.append((F,d_.qfrc_bias.copy()))
    k=np.sqrt(np.outer(np.diag(Y[1][0]),np.diag(Y[1][0]))); em=max(em,(np.abs(Y[0][0]-Y[1][0])/k).max()); eg=max(eg,np.abs(Y[0][1]-Y[1][1])[6:].max())
ok('mass matrix, 200 random poses',em<.01,f'max {em*100:.2f} %'); ok('gravity torque, 200 random poses',eg<.01,f'max {eg:.4f} Nm')
print('\nRESULT:','ALL OK' if not bad else 'FAILED '+str(bad)); sys.exit(bool(bad))
