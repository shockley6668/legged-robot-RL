"""Independent check of urdf/humanoid.urdf and mjcf/humanoid.xml. Nothing here uses the inertia code of build_robot.py:
MuJoCo integrates every part STL itself, and the resulting piece-by-piece robot must have the same dynamics as the URDF."""
import json,os,sys,numpy as np,trimesh,mujoco,xml.etree.ElementTree as ET
H=os.path.dirname(os.path.abspath(__file__)); U=sys.argv[1] if len(sys.argv)>1 else H+'/urdf/humanoid.urdf'; R=ET.parse(U).getroot(); bad=[]
def ok(name,cond,info=''):
    print(('ok   ' if cond else 'FAIL ')+name,info); bad.append(name) if not cond else None
vec=lambda s:np.array([float(x) for x in s.split()])
L={l.get('name'):l for l in R.findall('link')}; JN={j.get('name'):j for j in R.findall('joint')}; ch={j.find('child').get('link'):j for j in JN.values()}
def inert(l):
    i=L[l].find('inertial'); a=i.find('inertia'); g=lambda k:float(a.get(k)); return float(i.find('mass').get('value')),vec(i.find('origin').get('xyz')),np.array([[g('ixx'),g('ixy'),g('ixz')],[g('ixy'),g('iyy'),g('iyz')],[g('ixz'),g('iyz'),g('izz')]])
org={}
def O(l): 
    if l not in org: org[l]=np.zeros(3) if l not in ch else O(ch[l].find('parent').get('link'))+vec(ch[l].find('origin').get('xyz'))
    return org[l]
# 1 structure
roots=[l for l in L if l not in ch]; ok('one tree, one root',roots==['base_link'] and len(ch)==len(L)-1==len(JN),f'{len(L)} links {len(JN)} joints')
ok('all mesh files exist',all(os.path.exists(os.path.dirname(os.path.abspath(U))+'/'+m.get('filename')) for m in R.iter('mesh')))
# 2 physical validity of every inertia
w=[];g=[]
for l in L:
    m,c,I=inert(l); e=np.linalg.eigvalsh(I); w.append(e[0]+e[1]-e[2]); vs=[v.find('geometry/mesh').get('filename') for v in L[l].findall('visual')]
    b=trimesh.load(os.path.dirname(os.path.abspath(U))+'/'+vs[0]).bounds; k=np.sqrt(e[2]/m); g.append((l,k/(np.linalg.norm(b[1]-b[0])/2)))
    if not(m>0 and e[0]>0 and w[-1]>0 and np.all(c>b[0]) and np.all(c<b[1]) and g[-1][1]<1): ok('inertia of '+l,False,(m,c,e,b))
ok('positive definite, triangle inequality, CoM inside the link, gyration radius plausible',not bad,f'{len(L)} links')
# 3 left/right mirror
d=0
for l in L:
    if l[0]!='L': continue
    (m,c,I),(m2,c2,I2)=inert(l),inert('R'+l[1:]); S=np.diag([1,-1,1]); d=max(d,abs(m/m2-1),np.abs(c-S@c2).max()/.05,np.abs(I-S@I2@S).max()/np.trace(I)); 
ok('left = mirrored right (max relative difference)',d<.03,f'{d*100:.2f} %')
# 4 joints against Fusion
F={j['name']:j for j in json.load(open(H+'/cad/joints.json')) if j['name'] in JN}; mv=[n for n,j in JN.items() if j.get('type')!='fixed']; eo=el=ea=0
def Rx(a,t): a=np.array(a)/np.linalg.norm(a); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
for n in mv:
    j,f=JN[n],F[n]; c=j.find('child').get('link'); ax=vec(j.find('axis').get('xyz')); eo=max(eo,np.linalg.norm(O(c)*1000-np.array(f['origin'])*10))
    Q=np.eye(3); p=j.find('parent').get('link')                                    # Fusion axes are in the displayed pose: rotate ours the same way
    while p in ch:
        q=ch[p]
        if q.get('type')=='revolute': a=vec(q.find('axis').get('xyz')); fz=F[q.get('name')]; t=(fz['val'] or 0)*np.sign(a@np.abs(a)); Q=Rx(a,t)@Q
        p=q.find('parent').get('link')
    s=np.sign((Q@ax)@np.array(f['axis'])); ea=max(ea,np.linalg.norm(Q@ax-s*np.array(f['axis']))); k=.01 if j.get('type')=='prismatic' else 1
    lo,hi=(float(j.find('limit').get(x)) for x in('lower','upper')); A=sorted([s*lo,s*hi]); el=max(el,max(abs(a-b*k) for a,b in zip(A,f['lim'])))
ok('25 joints: origin, axis, limits = Fusion',len(mv)==25 and eo<.01 and ea<1e-6 and el<1e-4,f'max {eo:.4f} mm, axis {ea:.1e}, limit {el:.1e}')
# 5 effort / speed = catalogue at 24 V
C={'J6006':(11,226),'J8006':(20,194.2),'J4310':(7,200),'J3507':(3,460)}; e=[]
for n in mv:
    t='J6006' if n in('J_L0','J_R0','J_L4_ankle','J_R4_ankle','J_waist_yaw') else 'J8006' if n[2] in 'LR' and n[3] in '123' else 'J3507' if 'neck' in n or 'finger' in n else 'J4310'
    T,w=C[t]; w*=2*np.pi/60; T,w=(T/2/.018,w*.018) if 'finger' in n else (T,w); q=JN[n].find('limit'); e.append(max(abs(float(q.get('effort'))/T-1),abs(float(q.get('velocity'))/w-1)))
ok('effort and velocity limits = Damiao catalogue',max(e)<.002)
# 6 piece-by-piece robot, integrated by MuJoCo
def sliced(p,N=500):
    """mass properties at unit density from z slices (signed 2D polygon moments): works for meshes with a few open edges"""
    e=np.linspace(p.bounds[0,2],p.bounds[1,2],N+1); h=e[1]-e[0]; S=np.zeros(10)
    for z in (e[1:]+e[:-1])/2:
        q,f_=trimesh.intersections.mesh_plane(p,[0,0,1],[0,0,z+h*1e-3],return_faces=True); t=np.cross([0,0,1],p.face_normals[f_])[:,:2]; a,b=q[:,0,:2],q[:,1,:2]; sg=np.sign(((b-a)*t).sum(1)); x0,y0,x1,y1=*a.T,*b.T; c=sg*(x0*y1-x1*y0)
        A_=c.sum()/2; X_=((x0+x1)*c).sum()/6; Y_=((y0+y1)*c).sum()/6
        S+=h*np.array([A_,X_,Y_,A_*z,((x0*x0+x0*x1+x1*x1)*c).sum()/12,((y0*y0+y0*y1+y1*y1)*c).sum()/12,A_*(z*z+h*h/12),((x0*y1+2*x0*y0+2*x1*y1+x1*y0)*c).sum()/24,X_*z,Y_*z])
    V=S[0]; c=S[1:4]/V; C=np.array([[S[4],S[7],S[8]],[S[7],S[5],S[9]],[S[8],S[9],S[6]]])-V*np.outer(c,c); return V,c,np.trace(C)*np.eye(3)-C
MA=json.load(open(H+'/masses.json')); BUY,RHO,EX=MA['purchased_g'],MA['density_kg_m3'],MA['fasteners_and_wires_g']; PJ=json.load(open(H+'/meshes/parts/parts.json')); used=set()
def pieces(l):
    o=[]
    for r in PJ:
        if r['link']!=l: continue
        m=trimesh.load(H+'/meshes/parts/'+r['file']); m.apply_scale(.001); m.apply_translation(-O(l)); k=[k for k in BUY if r['part'].startswith(k)]; assert len(k)<2 and (k or not r['kg']),r
        if k: used.add(k[0])
        o.append((m,BUY[k[0]]['g']/1000 if k else None,RHO.get(r['mat'])))
    if l in('base_link',) or l[1:] in('0_Link','1_Link','2_Link','3_Link'):
        src=trimesh.load(H+('/../../resources/biped/meshes/%s.STL'%l if l!='base_link' else '/meshes/biped_split/base_link_keep.stl')); src.apply_scale(.001 if l=='base_link' else 1); k=-1 if l[0]=='R' else 1
        for p in src.split(only_watertight=False):
            v=abs(p.volume)*1e6
            if 205<v<215: o.append((p,.559,None)); used.add('DM-J8006-2EC')
            elif l=='base_link' and p.extents[1]>.14 and v>90 or l[1]=='2' and 60<v<70 or l[1]=='3' and 55<v<65 or l[1]=='1' and 3<v<4: o.append((p,None,1550))
            elif l[1]=='0' and 15<v<20 or l[1]=='1' and 20<v<25: o.append((p,None,2700))
        W=trimesh.load(H+'/meshes/parts/'+next(r['file'] for r in PJ if 'J6006' in r['part'])); W.apply_scale(.001); W.apply_translation(-W.bounds.mean(0)); hz=W.extents[2]/2      # the Fusion solid of the same motor, driver side +z or -z?
        if W.center_mass[2]>0: W.apply_transform(np.diag([1,-1,-1,1.]))              # now driver housing at +z, output face at -z
        def put(face,A): q=W.copy(); q.apply_translation([0,0,hz]); T=np.eye(4); T[:3,:3]=A; q.apply_transform(T); q.apply_translation(face); o.append((q,.335,None))
        if l=='base_link': [put((-.002787,y,.0539),np.eye(3)) for y in(.053542,-.053184)]
        if l[1]=='3': put((0,k*.0255,-.14049),trimesh.geometry.align_vectors([0,0,1],[0,-k,0])[:3,:3])
    return o
s=mujoco.MjSpec.from_file(U); s.compiler.balanceinertia=0; s.body('base_link').add_freejoint(); [s.delete(x) for x in list(s.geoms)]; [s.delete(x) for x in list(s.meshes)]; [s.delete(x) for x in list(s.equalities)]
A=s.compile(); s2=s.copy(); npc=0; soft=[]
for l in L:
    b=s2.body(l); b.explicitinertial=0; P=pieces(l); M=0
    for i,(m,kg,rho) in enumerate(P):
        m.merge_vertices(); n=f'{l}_{i}'; npc+=1
        if not m.is_watertight:                         # solid box with the same mass, CoM and inertia
            V,c,I=sliced(m); kg=kg or V*rho; M+=kg; soft.append(n); e,Q=np.linalg.eigh(I/V); Q[:,0]*=np.sign(np.linalg.det(Q)); t=np.zeros(4); mujoco.mju_mat2Quat(t,Q.ravel())
            b.add_geom(name=n,type=mujoco.mjtGeom.mjGEOM_BOX,pos=c,quat=t,size=np.sqrt(3*(e.sum()/2-e)),mass=kg,contype=0,conaffinity=0); continue
        kg=kg or abs(m.volume)*rho; M+=kg
        s2.add_mesh(name=n,uservert=m.vertices.astype(np.float32).ravel(),userface=m.faces.ravel(),inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
        b.add_geom(name=n,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=n,mass=kg*(1+0),contype=0,conaffinity=0)
    x=EX.get(l,EX['finger' if 'finger' in l else 'other'])/1000
    for g_ in b.geoms: g_.mass*=(M+x)/M
s2.compiler.inertiafromgeom=mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE
B=s2.compile(); assert np.abs(A.body_inertia-B.body_inertia).max()>0,'piece model did not use its own geometry'
print('     pieces',npc,'integrated by slices (mesh not closed):',soft)
ok('every purchased item in masses.json is used',used==set(BUY),set(BUY)-used)
dm=np.abs(A.body_mass/np.maximum(B.body_mass,1e-9)-1)[1:]; dc=np.linalg.norm(A.body_ipos-B.body_ipos,axis=1)[1:]*1000
ok('mass of every link',dm.max()<.005,f'total {A.body_mass.sum():.4f} / {B.body_mass.sum():.4f} kg, max {dm.max()*100:.3f} % at {A.body(int(dm.argmax())+1).name}'); ok('CoM of every link',dc.max()<.35,f'max {dc.max():.3f} mm at {A.body(int(dc.argmax())+1).name}')
def full(M,b): Q=np.zeros(9); mujoco.mju_quat2Mat(Q,M.body_iquat[b]); Q=Q.reshape(3,3); return Q@np.diag(M.body_inertia[b])@Q.T
di=[np.abs(full(A,b)-full(B,b)).max()/np.trace(full(B,b)) for b in range(1,A.nbody)]; ok('inertia tensor of every link',max(di)<.01,f'max {max(di)*100:.2f} % at {A.body(int(np.argmax(di))+1).name}')
rng=np.random.default_rng(0); a,b=mujoco.MjData(A),mujoco.MjData(B); em=eg=0
for _ in range(200):
    q=np.zeros(A.nq); q[2]=.5; t=rng.normal(size=4); q[3:7]=t/np.linalg.norm(t); q[7:]=rng.uniform(A.jnt_range[1:,0],A.jnt_range[1:,1]); X=[]
    for M,D in((A,a),(B,b)):
        D.qpos[:]=q; D.qvel[:]=0; mujoco.mj_forward(M,D); F_=np.zeros((M.nv,M.nv)); mujoco.mj_fullM(M,F_,D.qM) if mujoco.mj_fullM.__doc__ and 'qM' in mujoco.mj_fullM.__doc__ else mujoco.mj_fullM(M,D,F_); X.append((F_,D.qfrc_bias.copy()))
    n=np.sqrt(np.outer(np.diag(X[1][0]),np.diag(X[1][0]))); em=max(em,(np.abs(X[0][0]-X[1][0])/n).max()); eg=max(eg,np.abs(X[0][1]-X[1][1])[6:].max())
ok('mass matrix, 200 random poses',em<.01,f'max {em*100:.2f} %'); ok('gravity torque, 200 random poses',eg<.01,f'max {eg:.4f} Nm')
# 7 MJCF carries the same bodies
if os.path.exists(H+'/mjcf/humanoid.xml'):
    Mj=mujoco.MjModel.from_xml_path(H+'/mjcf/humanoid.xml'); e=max(max(abs(Mj.body(l).mass[0]-A.body(l).mass[0]),np.abs(Mj.body(l).ipos-A.body(l).ipos).max(),np.abs(full(Mj,Mj.body(l).id)-full(A,A.body(l).id)).max()) for l in L); ok('MJCF inertials = URDF',e<2e-6,f'max {e:.1e}')
    ok('MJCF joints = URDF',max(np.abs(Mj.joint(n).range-A.joint(n).range).max()+np.abs(Mj.joint(n).axis-A.joint(n).axis).max() for n in mv)<1e-5)
print('\nRESULT:','ALL OK' if not bad else 'FAILED '+str(bad)); sys.exit(bool(bad))
