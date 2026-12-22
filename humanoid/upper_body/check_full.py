"""Whole robot: static overlaps, leg/arm/waist/neck sweeps, battery lift-out path. Batteries slide out sideways. Real meshes, mm, base_link frame."""
import numpy as np,trimesh,itertools,sys,fcl,xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import build_robot as B
R=ET.parse(B.H+'/urdf/humanoid.urdf').getroot(); D=np.pi/180
JN=[(j.get('name'),j.find('parent').get('link'),j.find('child').get('link'),np.array([float(x) for x in j.find('axis').get('xyz').split()]),float(j.find('limit').get('lower'))/D,float(j.find('limit').get('upper'))/D) for j in R.findall('joint') if j.get('type')=='revolute']
def order():
    done={'base_link','waist_base_link'};o=[];L=list(JN)
    while L:
        for j in L:
            if j[1] in done: o.append(j);done.add(j[2]);L.remove(j);break
    return o
JO=order()
BAT={'TB48_battery_A':1,'TB48_battery_B':-1}   # pulled out sideways: A to the robot's left, B to the right
def fk(q):
    T={'base_link':np.eye(4),'waist_base_link':np.eye(4)}
    for n,p,c,a,_,_ in JO: T[c]=T[p]@trimesh.transformations.rotation_matrix(q.get(n,0)*D,a,B.ORG[c]*1000)
    for n,p,c,o,a,_,_ in B.FJ: T[c]=T[p]@trimesh.transformations.translation_matrix(np.array(a)*q.get(n[:9]+'grip',0))
    return T
SKIP=('harness',)
def world():
    P=[(r['link'],r['part'],B.part_mesh(r)) for r in B.load()]
    for l in B.SPL:
        if l.endswith('ankle'): continue
        m=trimesh.load(f'{B.H}/meshes/biped_split/{l}_keep.stl'); P.append((l,l+'_KEEP',m))
    return P
DEF={'J_L1':.08/D,'J_L2':.56/D,'J_L3':-1.12/D,'J_L4_ankle':-.57/D,'J_R1':-.08/D,'J_R2':-.56/D,'J_R3':1.12/D,'J_R4_ankle':.57/D,**{j[0]:j[8] for j in B.J}}
def bvh(m):
    b=fcl.BVHModel();b.beginModel(len(m.vertices),len(m.faces));b.addSubModel(m.vertices,m.faces);b.endModel();return b
W=None;EX=None
SOFT=('neck_boot_tpu',)                     # folds with the neck: checked at rest (static) only, its stretch and fold room are in neck_boot.py
def init(ex):
    global W,EX; W=[(l,n,bvh(m)) for l,n,m in world() if n not in SOFT]; EX=ex
def pairs(q,ex=frozenset(),lift=None):
    T=fk(q);O=[]
    for l,n,b in W:
        t=T[l]; d=t[:3,3]+(0 if lift is None or 'TB48' not in n else np.array([0,BAT[n]*lift,0])); O.append((l,n,fcl.CollisionObject(b,fcl.Transform(t[:3,:3],d))))
    mg=[fcl.DynamicAABBTreeCollisionManager()]; H=set()
    bb=[o[2].getTransform() for o in O]
    for i,j in itertools.combinations(range(len(O)),2):
        a,b=O[i],O[j]
        if a[0]==b[0] and not(lift is not None and ('TB48' in a[1])!=('TB48' in b[1])): continue
        if lift is not None and 'TB48' not in a[1]+b[1]: continue
        k=tuple(sorted((a[1],b[1])))
        if k in ex: continue
        if fcl.collide(a[2],b[2],fcl.CollisionRequest(),fcl.CollisionResult()): H.add(k)
    return H
def job(a): return pairs(a[2],EX,a[3] if len(a)>3 else None)
def st(ab):
    a,b=ab
    try: return round(float(abs(trimesh.boolean.intersection([a[2],b[2]],engine='manifold').volume)),1),a[1],b[1]
    except Exception: return -1,a[1],b[1]
def static():
    P=[]; T=fk({k:v for k,v in DEF.items() if k in {j[0] for j in B.J}})             # display pose: arms 12 deg out, elbows 75 deg
    for l,n,m in world():
        m=m.copy(); m.apply_transform(T[l])
        if n.endswith('KEEP'): P+=[(l,f'{n}{i}',p) for i,p in enumerate(m.split(only_watertight=True)) if p.volume>2000]
        else: P.append((l,n,m))
    C=[(a,b) for a,b in itertools.combinations(P,2) if not('KEEP' in a[1] and 'KEEP' in b[1]) and np.all(a[2].bounds[0]<b[2].bounds[1]-.01) and np.all(b[2].bounds[0]<a[2].bounds[1]-.01)]
    with ProcessPoolExecutor(6) as ex: r=[x for x in ex.map(st,C,chunksize=4) if x[0]>1 or x[0]<0]
    return sorted(r,reverse=True)
def sweeps(which):
    S=[]
    def sw(tag,f,rng): S.extend((tag,v,{**DEF,**f(float(v))}) for v in rng)
    one=lambda n:(lambda v:{n:v})
    if 'legs' in which:
        sw('hip yaw J_L0',one('J_L0'),range(-40,41,8)); sw('hip roll J_L1',one('J_L1'),range(-22,27,4)); sw('hip pitch J_L2',one('J_L2'),range(-90,91,6)); sw('knee J_L3',one('J_L3'),range(-134,1,6)); sw('ankle J_L4',one('J_L4_ankle'),range(-69,70,6)); sw('R knee J_R3',one('J_R3'),range(0,135,9)); sw('R ankle J_R4',one('J_R4_ankle'),range(-69,70,9))
        sw('squat (hip v, knee -2v, ankle -v)',lambda v:{'J_L2':v,'J_L3':-2*v,'J_L4_ankle':-v,'J_R2':-v,'J_R3':2*v,'J_R4_ankle':v},range(0,67,6)); sw('both legs roll inward',lambda v:{'J_L1':v,'J_R1':-v},range(-22,1,4))
    if 'arms' in which:
        sw('waist el75',one('J_waist_yaw'),range(-60,61,6)); sw('waist arms down roll22',lambda v:{'J_waist_yaw':v,'J_L_elbow':0,'J_R_elbow':0,'J_L_shoulder_roll':22,'J_R_shoulder_roll':22},range(-60,61,10))
        sw('sh pitch el75',one('J_L_shoulder_pitch'),range(-60,171,10)); sw('sh pitch el0 roll20',lambda v:{'J_L_shoulder_pitch':v,'J_L_elbow':0,'J_L_shoulder_roll':20},range(-60,171,10)); sw('sh roll el75',one('J_L_shoulder_roll'),range(0,151,10)); sw('sh roll el0',lambda v:{'J_L_shoulder_roll':v,'J_L_elbow':0},range(0,151,5)); sw('sh yaw roll25',lambda v:{'J_L_shoulder_yaw':v,'J_L_shoulder_roll':25},range(-90,91,10)); sw('elbow roll25',lambda v:{'J_L_elbow':v,'J_L_shoulder_roll':25},range(0,116,8))
        for v0 in(0,75): sw(f'gripper open, elbow {v0} roll25',lambda v,v0=v0:{'J_L_fingrip':v,'J_L_elbow':v0,'J_L_shoulder_roll':25},range(0,25,3))
        sw('elbow roll25 gripper open',lambda v:{'J_L_elbow':v,'J_L_shoulder_roll':25,'J_L_fingrip':24},range(0,116,8)); sw('waist gripper open',lambda v:{'J_waist_yaw':v,'J_L_fingrip':24,'J_R_fingrip':24},range(-60,61,10))
        sw('neck yaw',one('J_neck_yaw'),range(-80,81,10)); sw('neck pitch',one('J_neck_pitch'),range(-24,25,3)); sw('neck pitch yaw60',lambda v:{'J_neck_pitch':v,'J_neck_yaw':60},range(-24,25,4))
    return S
def report(S,R):
    out={}
    for s,h in zip(S,R): out.setdefault(s[0],[]).append((s[1],h))
    for t,l in out.items():
        free=[v for v,h in l if not h]; hits={}
        for v,h in l:
            for k in h: hits.setdefault(' x '.join(k),[]).append(v)
        print(f'{t:36s} free {len(free)}/{len(l)} [{min(free) if free else "-"}..{max(free) if free else "-"}]',{k:(min(v),max(v)) for k,v in list(hits.items())[:5]} or '')
if __name__=='__main__':
    w=sys.argv[1] if len(sys.argv)>1 else 'static'
    if w=='stops':                                                                          # turn each joint past its limit until its own hard stop touches
        X={'J_waist_yaw':('waist_flange_6061','waist_housing_6061'),'J_L_shoulder_pitch':('S1_pitch_bracket_6061_L','stop_pin_shoulder_pitch_L'),'J_L_shoulder_roll':('S2_roll_bracket_6061_L','stop_pin_shoulder_roll_L'),'J_L_shoulder_yaw':('S3_elbow_bracket_6061_L','stop_pin_shoulder_yaw_L'),'J_L_elbow':('S4_forearm_plate_CF4_L','stop_pin_elbow_L'),'J_neck_yaw':('N1_neck_bracket_6061','neck_collar_print'),'J_neck_pitch':('neck_lock_ring','neck_collar_print')}
        M={n:bvh(m) for _,n,m in world()}; LK={r['part']:r['link'] for r in B.load()}; lim={j[0]:(j[5],j[6]) for j in B.J}
        for j,(a,b) in X.items():
            e=[]
            for sg,v0 in((-1,lim[j][0]),(1,lim[j][1])):
                e.append(None)
                for dv in np.arange(-4,16.1,.5):
                    v=v0+sg*dv; T=fk({j:v}); o=[fcl.CollisionObject(M[n],fcl.Transform(T[LK[n]][:3,:3],T[LK[n]][:3,3])) for n in(a,b)]
                    if fcl.collide(o[0],o[1],fcl.CollisionRequest(),fcl.CollisionResult()): e[-1]=round(float(v),1); break
            print(f'{j:22s} software {lim[j]}  hard stop touches at {e}')
    elif w=='static': print('STATIC overlaps mm3:'); [print('  ',x) for x in static()] or print('   none')
    else:
        init(frozenset()); base=pairs(DEF)|{tuple(sorted((f'DM-J4310-2EC_elbow_{k}',f'S4_forearm_plate_CF4_{k}'))) for k in 'LR'};  print('touching in the default pose (excluded):',sorted(' x '.join(k) for k in base))
        if w=='battery':
            EX=frozenset(tuple(sorted((f'TB48_battery_{a}',f'battery_{x}_{b}'))) for a in 'AB' for b in 'AB' for x in('latch','pull_ribbon'))          # latch turned aside; ribbon moves with the pack
            L=[('lift',z,DEF,float(z)) for z in range(0,151,3)]; report(L,[pairs(DEF,EX,l[3]) for l in L])
        else:
            S=sweeps(w)
            with ProcessPoolExecutor(3,initializer=init,initargs=(frozenset(base),)) as ex: report(S,list(ex.map(job,S,chunksize=4)))
