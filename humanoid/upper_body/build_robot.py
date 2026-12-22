"""Merge Fusion part STLs into link meshes, then write full-humanoid URDF + MJCF. Units: m, kg."""
import json,os,sys,numpy as np,trimesh,copy
import xml.etree.ElementTree as ET
H=os.path.dirname(os.path.abspath(__file__)); BI=os.path.join(H,'..','..','resources','biped')
MASS=json.load(open(H+'/masses.json')); RHO=MASS['density_kg_m3']; BUY=MASS['purchased_g']; EXTRA=MASS['fasteners_and_wires_g']; MAT={k:MASS['density_kg_m3'][v['mat']] for k,v in MASS['structure_material'].items()}
CX,CY,ZS,VA,LU,ZN=-4.18,-.17,264.,112.,121.,340.
def V(u,v,z): return np.array([CX+u,CY+v,z])/1000
# Damiao 2025 catalogue: torque [Nm] and no-load speed at 24 V [rad/s], both at the output. arm = reflected rotor inertia [kg m2]: NOT in the catalogue, estimate (MJCF only)
RPM=2*np.pi/60
J4310=dict(peak=7.,rated=3.,vel=200*RPM,arm=.0032); J3507=dict(peak=3.,rated=.8,vel=460*RPM,arm=.0005); J6006=dict(peak=11.,rated=4.,vel=226*RPM,arm=.0040); J8006=dict(peak=20.,rated=8.,vel=194.2*RPM,arm=.0050)
LEGM={'0':J6006,'1':J8006,'2':J8006,'3':J8006,'4':J6006}     # hip yaw, hip roll, hip pitch, knee, ankle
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
SPL=json.load(open(H+'/meshes/biped_split/split.json')); LEGL=[k for k in SPL if k!='base_link']
ORG={**{k:np.array(v['origin'])/1000 for k,v in SPL.items()},'waist_base_link':np.zeros(3),**{j[2]:j[3] for j in J+FJ}}
GEO={(r['link'],r['part']):r for r in json.load(open(H+'/cad/mass_props.json'))}      # exact Fusion solids
def bought(name): return next((v['g']/1000 for k,v in BUY.items() if name.startswith(k)),None)
def solid(r):
    """(m,c,I) of a designed part in its link frame, from the Fusion B-rep"""
    g=GEO[r['link'],r['part']]; kg=bought(r['part'])
    if kg is None: kg=g['cm3']*1e-6*RHO[r['mat']]
    a,b,c,d,e,h=np.array(g['I_cm5'])*(kg/g['cm3'])*1e-4
    return kg,np.array(g['com_mm'])/1000-ORG[r['link']],np.array([[a,d,e],[d,b,h],[e,h,c]])
def load(): return [r for r in json.load(open(H+'/meshes/parts/parts.json')) if r['link']not in('harness_zero_pose','harness_display_pose')]
def part_mesh(r):
    m=trimesh.load(f"{H}/meshes/parts/{r['file']}"); m.merge_vertices(); return m
def X(q): return q@q*np.eye(3)-np.outer(q,q)
def comb(L):
    M=sum(x[0] for x in L); c=sum(x[0]*x[1] for x in L)/M
    return M,c,sum(I+m*X(p-c) for m,p,I in L)
def extra(l,L):
    """screws + wires: spread over the link like the rest of its mass"""
    x=EXTRA.get(l,EXTRA['finger' if 'finger' in l else 'other'])/1000; M,c,I=comb(L); return M+x,c,I*(M+x)/M
def mesh_mass(m,p):
    """(m,c,I) of a closed mesh [m]; m None = density of p"""
    v=abs(p.volume); return m,p.center_mass,p.moment_inertia*(m/v)
def j6006(face,axis,sign):
    """the J6006 solid drawn for the waist, reused for hip yaw and ankle; face [m] = centre of the output face, sign = direction from output to driver housing"""
    r=next(r for r in load() if r['part'].startswith('DM-J6006')); g=GEO[r['link'],r['part']]; m=bought(r['part']); a,b,c,*_=np.array(g['I_cm5'])*(m/g['cm3'])*1e-4
    z=np.array(g['com_mm'])[2]; z0,z1=r['bbox'][0][2],r['bbox'][1][2]; d=min(z-z0,z1-z)      # the wide output side is the nearer end
    e=np.eye(3)[axis]*sign; I=np.eye(3)*(a+b)/2; I[axis,axis]=c; return m,np.array(face)+e*d/1000,I
def retained(l):
    """pieces of the original biped that stay, as (m,c,I) in the link frame: J8006/J6006 motors, hip brackets and plates (materials: masses.json, structure_material)"""
    if l.endswith('ankle'): return []
    M8=BUY['DM-J8006-2EC']['g']/1000; k=-1 if l[0]=='R' else 1
    m=trimesh.load(H+f'/meshes/biped_split/{l}_keep.stl'); m.apply_translation(-ORG[l]*1000); m.apply_scale(.001)
    P=sorted(m.split(only_watertight=False),key=lambda p:-abs(p.volume)); v=lambda p:abs(p.volume)*1e6; pick=lambda a,b:[p for p in P if a<v(p)<b]
    if l=='base_link':
        pl=[p for p in P if p.extents[1]>.14 and v(p)>90]; assert [round(v(p)) for p in pl]==[144,94]
        return [mesh_mass(MAT['pelvis_plates']*abs(p.volume),p) for p in pl]+[j6006((-.002787,y,.0539),2,1) for y in(.053542,-.053184)]
    if l[1]=='3':
        pl=pick(55,65); assert len(pl)==1; return [mesh_mass(MAT['shank_plate']*abs(pl[0].volume),pl[0]),j6006((0,k*.0255,-.14049),1,-k)]
    mo=pick(205,215); rest=[p for p in P if 1<v(p)<100]; want={'0':(1,1),'1':(0,2),'2':(2,1)}[l[1]]; assert (len(mo),len(rest))==want,(l,len(mo),len(rest))
    mat={'0':['hip_bracket'],'1':['hip_bracket','hip_disc'],'2':['thigh_plate']}[l[1]]
    return [mesh_mass(M8,p) for p in mo]+[mesh_mass(MAT[d]*abs(p.volume),p) for d,p in zip(mat,rest)]
def links():
    out={}
    for r in load():
        m=part_mesh(r); m.apply_scale(.001); m.apply_translation(-ORG[r['link']]); out.setdefault(r['link'],[]).append((r,m,solid(r)))
    res={}
    for l in list(out)+[l for l in SPL if l not in out]:
        ps=out.get(l,[]); M,c,I=extra(l,[p[2] for p in ps]+(retained(l) if l in SPL else [])); res[l]=dict(parts=ps,m=M,c=c,I=I)
    return res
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
    for j in root.findall('joint'):                     # leg motors: catalogue peak torque and 24 V no-load speed
        mo=LEGM[j.get('name')[3]]; j.find('limit').set('effort',f"{mo['peak']:g}"); j.find('limit').set('velocity',f"{mo['vel']:.4g}")
    def inertial(e,d):
        i=ET.Element('inertial'); e.insert(0,i); ET.SubElement(i,'origin',xyz=f(d['c']),rpy='0 0 0'); ET.SubElement(i,'mass',value=f"{d['m']:.6g}"); I=d['I']
        ET.SubElement(i,'inertia',**{n:f'{I[a,b]:.6e}' for n,a,b in(('ixx',0,0),('ixy',0,1),('ixz',0,2),('iyy',1,1),('iyz',1,2),('izz',2,2))})
    for l,d in L.items():
        if not d['parts']:                              # hip links L0/L1/R0/R1: original meshes, new inertials
            e=next(x for x in root.findall('link') if x.get('name')==l); e.remove(e.find('inertial')); inertial(e,d); continue
        ms=[p[1] for p in d['parts']]; old=next((x for x in root.findall('link') if x.get('name')==l),None)
        if old is not None:
            if not l.endswith('ankle'): q=trimesh.load(f'{H}/meshes/biped_split/{l}_keep.stl'); q.apply_translation(-ORG[l]*1000); q.apply_scale(.001); ms.append(q); d['keep']=q
            root.remove(old)
        trimesh.util.concatenate(ms).export(f'{H}/meshes/links/{l}.STL')
        if l.endswith('ankle'): trimesh.util.concatenate([p[1] for p in d['parts'] if p[0]['part'].startswith('outsole')]).convex_hull.export(f'{H}/meshes/links/{l}_sole.STL')
        e=ET.SubElement(root,'link',name=l); inertial(e,d)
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
        ET.SubElement(j,'limit',lower=f'{lo*D:.4f}',upper=f'{hi*D:.4f}',effort=f"{mo['peak']:g}",velocity=f"{mo['vel']:.4g}")
    for n,p,c,o,a,lo,hi in FJ:
        j=ET.SubElement(root,'joint',name=n,type='prismatic'); ET.SubElement(j,'origin',xyz=f(o-ORG[p]),rpy='0 0 0'); ET.SubElement(j,'parent',link=p); ET.SubElement(j,'child',link=c); ET.SubElement(j,'axis',xyz=f(a))
        ET.SubElement(j,'limit',lower=f'{lo:.4f}',upper=f'{hi:.4f}',effort=f"{J3507['peak']/2/RP:.4g}",velocity=f"{J3507['vel']*RP:.4g}")
        if n.endswith('_b'): ET.SubElement(j,'mimic',joint=n[:-1]+'a',multiplier='1',offset='0')
    ET.indent(root); os.makedirs(H+'/urdf',exist_ok=True); ET.ElementTree(root).write(H+'/urdf/humanoid.urdf',encoding='utf-8',xml_declaration=True)
    return L
if __name__=='__main__':
    L=write(); T=0; r_=ET.parse(H+'/urdf/humanoid.urdf').getroot(); W=sum(float(x.find('inertial/mass').get('value')) for x in r_.findall('link') if x.find('inertial') is not None); print('FULL ROBOT %.3f kg'%W)
    for l,d in L.items(): print(f"{l:24s}{d['m']:.3f} kg  com(mm) {np.round((d['c']+ORG[l])*1000,1)}"); T+=d['m']
    print('all links total %.3f kg'%T)
