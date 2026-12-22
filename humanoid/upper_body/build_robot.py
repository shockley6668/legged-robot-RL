"""Merge Fusion part STLs into link meshes, then write full-humanoid URDF + MJCF. Units: m, kg."""
import json,os,sys,numpy as np,trimesh,copy
import xml.etree.ElementTree as ET
H=os.path.dirname(os.path.abspath(__file__)); BI=os.path.join(H,'..','..','resources','biped')
RHO={'al':2700,'cf':1550,'print':1050,'print_dark':1050,'tpu':1200,'visor':1200,'accent':1050,'light':1100,'sztu':1050,'soft':800,'boot':650,'camera':1200,'battery':1500,'rack':1200,'cable':1200,'pom':1410,'steel':7850}
CX,CY,ZS,VA,LU,ZN=-4.18,-.17,264.,112.,121.,340.
def V(u,v,z): return np.array([CX+u,CY+v,z])/1000
J4310=dict(peak=7.,rated=3.,vel=20.9,arm=.0032); J3507=dict(peak=3.,rated=.8,vel=48.,arm=.0005); J6006=dict(peak=11.,rated=4.,vel=23.6,arm=.0040)
D=np.pi/180
# name,parent,child,origin,axis,lo,hi,motor,default
LIM=dict(waist=(-60,60),sp=(-60,170),sr=(-5,140),sy=(-90,90),el=(0,105),ny=(-80,80),np=(-25,25))
if os.path.exists(H+'/limits.json'): LIM.update({k:tuple(v) for k,v in json.load(open(H+'/limits.json')).items()})
J=[('J_waist_yaw','waist_base_link','torso_link',V(0,0,154.5),(0,0,1),*LIM['waist'],J6006,0)]
for s,k in(('L',1),('R',-1)):
    J+=[(f'J_{s}_shoulder_pitch','torso_link',f'{s}_shoulder_pitch_link',V(0,k*VA,ZS),(0,-1,0),*LIM['sp'],J4310,0),
        (f'J_{s}_shoulder_roll',f'{s}_shoulder_pitch_link',f'{s}_shoulder_roll_link',V(0,k*VA,ZS),(k,0,0),*LIM['sr'],J4310,12),
        (f'J_{s}_shoulder_yaw',f'{s}_shoulder_roll_link',f'{s}_upper_arm_link',V(0,k*VA,ZS),(0,0,k),*LIM['sy'],J4310,0),
        (f'J_{s}_elbow',f'{s}_upper_arm_link',f'{s}_forearm_link',V(0,k*VA,ZS-LU),(0,-1,0),*LIM['el'],J4310,75)]
J+=[('J_neck_yaw','torso_link','neck_yaw_link',V(0,0,297),(0,0,1),*LIM['ny'],J3507,0),('J_neck_pitch','neck_yaw_link','head_link',V(0,0,ZN),(0,1,0),*LIM['np'],J3507,0)]
# grippers: one J3507 per hand turns a m1 z36 pinion, the two jaws slide symmetrically; 0 = closed, 24 mm per jaw
GRIP=24.; RP=.018
FJ=[(f'J_{s}_finger_{n}',f'{s}_forearm_link',f'{s}_finger_{n}_link',V(0,k*(VA-1.5),ZS-LU-104),(g,0,0),0.,GRIP/1000) for s,k in(('L',1),('R',-1)) for n,g in(('a',1),('b',-1))]
# ---- redesigned lower body: retained structure keeps its URDF mass, removed prints are subtracted, new parts are added ----
SPL=json.load(open(H+'/meshes/biped_split/split.json')); LEGL=[k for k in SPL if k!='base_link']; LOWER=['base_link']+[s+i for s in 'LR' for i in('2_Link','3_Link','4_Link_ankle')]
CF_=1550e-9; PLA_=1240e-9
ORG={**{k:np.array(v['origin'])/1000 for k,v in SPL.items()},'waist_base_link':np.zeros(3),**{j[2]:j[3] for j in J+FJ}}
# fasteners + harness, lumped at each link's own CoM (kg)
EXTRA={'base_link':.16,'waist_base_link':.04,'torso_link':.16,'head_link':.02,'neck_yaw_link':.01}
def load(): return [r for r in json.load(open(H+'/meshes/parts/parts.json')) if r['link']not in('harness_zero_pose','harness_display_pose')]
def part_mesh(r):
    m=trimesh.load(f"{H}/meshes/parts/{r['file']}"); m.merge_vertices(); return m
def links():
    out={}
    for r in load():
        m=part_mesh(r); m.apply_scale(.001); m.apply_translation(-ORG[r['link']])
        kg=float(r['kg']) if r['kg'] else r['cm3']*1e-6*RHO[r['mat']]
        m.density=kg/abs(m.volume); out.setdefault(r['link'],[]).append((r,m,kg))
    res={}
    for l,ps in out.items():
        M=sum(p[2] for p in ps); c=sum(p[2]*p[1].center_mass for p in ps)/M; I=np.zeros((3,3))
        for _,m,kg in ps:
            d=m.center_mass-c; I+=m.moment_inertia+kg*(d@d*np.eye(3)-np.outer(d,d))
        x=EXTRA.get(l,.002 if 'finger' in l else .015); I*=(M+x)/M; res[l]=dict(parts=ps,m=M+x,c=c,I=I)
    return res
def pbox(m,mesh):
    I=mesh.moment_inertia*(m/abs(mesh.volume)); return m,mesh.center_mass,I
def comb(L):
    M=sum(x[0] for x in L); c=sum(x[0]*x[1] for x in L)/M; I=np.zeros((3,3))
    for m,p,J_ in L: d=p-c; I+=J_+m*(d@d*np.eye(3)-np.outer(d,d))
    return M,c,I
def retained(l):
    """(m,c,I) of the kept hardware in the link frame [m]"""
    if l=='base_link':                                   # 2.5 kg in the original URDF is a lump incl. a 1.0 kg battery -> rebuilt from the pieces
        k=trimesh.load(H+'/meshes/biped_split/base_link_keep.stl'); o=[]
        for y in(53.54,-53.18): c=trimesh.creation.cylinder(38,36.5); c.apply_translation((-2.79,y,69)); c.apply_scale(.001); o.append(pbox(.335,c))
        for p in k.split(only_watertight=False):
            e=p.extents
            if len(p.faces)>250 and (e[1]>140): q=trimesh.creation.box(e,trimesh.transformations.translation_matrix(p.bounds.mean(0))) ; q.apply_scale(.001); o.append((CF_*abs(p.volume),p.center_mass/1000,q.moment_inertia*(CF_*abs(p.volume)/q.volume)))
        return comb(o)
    if l.endswith('ankle'): return None
    r_=ET.parse(BI+'/urdf/biped.urdf').getroot(); i=next(x for x in r_.findall('link') if x.get('name')==l).find('inertial'); g=lambda t,a:[float(x) for x in i.find(t).get(a).split()]
    M=g('mass','value')[0]; c=np.array(g('origin','xyz')); a=i.find('inertia'); v=lambda k:float(a.get(k)); I=np.array([[v('ixx'),v('ixy'),v('ixz')],[v('ixy'),v('iyy'),v('iyz')],[v('ixz'),v('iyz'),v('izz')]])
    d=trimesh.load(f'{H}/meshes/biped_split/{l}_drop.stl'); d.apply_translation(-ORG[l]*1000); d.apply_scale(.001); md,cd,Id=pbox(PLA_*abs(d.volume)*1e9,d)
    m=M-md; c2=(M*c-md*cd)/m; X=lambda q:q@q*np.eye(3)-np.outer(q,q); return m,c2,I+M*X(c-c2)-(Id+md*X(cd-c2))
# simple collision primitives, in base frame mm: (type,size,centre,axis)
def prims():
    P={'torso_link':[('box',(122,148,135),(25,0,233)),('box',(64,142,207),(-73.5,0,199))],'head_link':[('box',(132,140,112),(2,0,370))],'waist_base_link':[('cyl',(46,54),(0,0,132),'z')]}
    for s,k in(('L',1),('R',-1)):
        P[f'{s}_shoulder_roll_link']=[('cyl',(28.5,46),(0,k*VA,ZS-60),'z')]
        P[f'{s}_shoulder_pitch_link']=[('cyl',(28.5,46),(0,k*VA,ZS),'x')]
        P[f'{s}_upper_arm_link']=[('cyl',(28.5,46),(0,k*VA,ZS-LU),'y')]
        P[f'{s}_forearm_link']=[('cyl',(29,67),(0,k*(VA-1.5),ZS-LU-66),'z')]
        for n,g in(('a',1),('b',-1)): P[f'{s}_finger_{n}_link']=[('box',(9,22,49),(g*7,k*(VA-1.5),ZS-LU-125.5))]
    return P
RPY={'x':(0,np.pi/2,0),'y':(np.pi/2,0,0),'z':(0,0,0)}
f=lambda v:' '.join(f'{x:.6g}' for x in v)
def write():
    L=links(); os.makedirs(H+'/meshes/links',exist_ok=True)
    root=ET.parse(BI+'/urdf/biped.urdf').getroot(); root.set('name','SZTU_FSR213Humanoid_Full')
    mj=root.find('mujoco/compiler'); mj.attrib.pop('meshdir',None); mj.set('strippath','false'); mj.set('fusestatic','false')
    RE='../meshes/biped/'
    for j in list(root.findall('joint')):                # the 1.0 kg TB47 lump behind the old rear pod: replaced by the two TB48 in the backpack
        if j.get('type')=='fixed':
            c=j.find('child').get('link'); root.remove(j); [root.remove(l) for l in root.findall('link') if l.get('name')==c]
    for me in root.iter('mesh'): me.set('filename',RE+os.path.basename(me.get('filename')))
    P=prims()
    for l,d in L.items():
        ms=[p[1] for p in d['parts']]; old=next((x for x in root.findall('link') if x.get('name')==l),None)
        if old is not None:
            k=retained(l)
            if k: d['m'],d['c'],d['I']=comb([(d['m'],d['c'],d['I']),k]); q=trimesh.load(f'{H}/meshes/biped_split/{l}_keep.stl'); q.apply_translation(-ORG[l]*1000); q.apply_scale(.001); ms.append(q); d['keep']=q
            root.remove(old)
        trimesh.util.concatenate(ms).export(f'{H}/meshes/links/{l}.STL')
        if l.endswith('ankle'): trimesh.util.concatenate([p[1] for p in d['parts'] if p[0]['part'].startswith('outsole')]).convex_hull.export(f'{H}/meshes/links/{l}_sole.STL')
        e=ET.SubElement(root,'link',name=l); i=ET.SubElement(e,'inertial'); ET.SubElement(i,'origin',xyz=f(d['c']),rpy='0 0 0'); ET.SubElement(i,'mass',value=f"{d['m']:.5f}")
        I=d['I']; ET.SubElement(i,'inertia',ixx=f'{I[0,0]:.4e}',ixy=f'{I[0,1]:.4e}',ixz=f'{I[0,2]:.4e}',iyy=f'{I[1,1]:.4e}',iyz=f'{I[1,2]:.4e}',izz=f'{I[2,2]:.4e}')
        v=ET.SubElement(e,'visual'); ET.SubElement(v,'origin',xyz='0 0 0',rpy='0 0 0'); ET.SubElement(ET.SubElement(v,'geometry'),'mesh',filename=f'../meshes/links/{l}.STL')
        if old is not None:
            c=ET.SubElement(e,'collision'); ET.SubElement(c,'origin',xyz='0 0 0',rpy='0 0 0'); ET.SubElement(ET.SubElement(c,'geometry'),'mesh',filename=f"../meshes/links/{l}{'_sole' if l.endswith('ankle') else ''}.STL")
        for t in P.get(l,[]):
            c=ET.SubElement(e,'collision'); ET.SubElement(c,'origin',xyz=f(V(*t[2])-ORG[l]),rpy=f(RPY[t[3]] if t[0]=='cyl' else (0,0,0))); g=ET.SubElement(c,'geometry')
            if t[0]=='box': ET.SubElement(g,'box',size=f(np.array(t[1])/1000))
            else: ET.SubElement(g,'cylinder',radius=f'{t[1][0]/1000}',length=f'{t[1][1]/1000}')
    j=ET.SubElement(root,'joint',name='waist_base_joint',type='fixed'); ET.SubElement(j,'parent',link='base_link'); ET.SubElement(j,'child',link='waist_base_link'); ET.SubElement(j,'origin',xyz='0 0 0',rpy='0 0 0')
    for n,p,c,o,a,lo,hi,mo,_ in J:
        j=ET.SubElement(root,'joint',name=n,type='revolute'); ET.SubElement(j,'origin',xyz=f(o-ORG[p]),rpy='0 0 0'); ET.SubElement(j,'parent',link=p); ET.SubElement(j,'child',link=c); ET.SubElement(j,'axis',xyz=f(a))
        ET.SubElement(j,'limit',lower=f'{lo*D:.4f}',upper=f'{hi*D:.4f}',effort=f"{mo['peak']:g}",velocity=f"{mo['vel']:g}")
    for n,p,c,o,a,lo,hi in FJ:
        j=ET.SubElement(root,'joint',name=n,type='prismatic'); ET.SubElement(j,'origin',xyz=f(o-ORG[p]),rpy='0 0 0'); ET.SubElement(j,'parent',link=p); ET.SubElement(j,'child',link=c); ET.SubElement(j,'axis',xyz=f(a))
        ET.SubElement(j,'limit',lower=f'{lo:.4f}',upper=f'{hi:.4f}',effort=f"{J3507['peak']/2/RP:.0f}",velocity='0.8')
        if n.endswith('_b'): ET.SubElement(j,'mimic',joint=n[:-1]+'a',multiplier='1',offset='0')
    ET.indent(root); os.makedirs(H+'/urdf',exist_ok=True); ET.ElementTree(root).write(H+'/urdf/humanoid.urdf',encoding='utf-8',xml_declaration=True)
    return L
if __name__=='__main__':
    L=write(); T=0; r_=ET.parse(H+'/urdf/humanoid.urdf').getroot(); W=sum(float(x.find('inertial/mass').get('value')) for x in r_.findall('link') if x.find('inertial') is not None); print('FULL ROBOT %.3f kg'%W)
    for l,d in L.items(): print(f"{l:24s}{d['m']:.3f} kg  com(mm) {np.round((d['c']+ORG[l])*1000,1)}"); T+=d['m']
    print('new/changed links total %.3f kg'%T)
