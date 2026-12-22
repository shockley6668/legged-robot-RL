"""MuJoCo: biped vs full humanoid under the ORIGINAL walk_v7 policy (no retraining)."""
import numpy as np,mujoco,onnxruntime as ort,sys,os,xml.etree.ElementTree as ET,json
from concurrent.futures import ProcessPoolExecutor
import build_robot as B
LEG=[f'J_{s}{x}' for s in 'LR' for x in('0','1','2','3','4_ankle')]
Q0=dict(zip(LEG,[0,.08,.56,-1.12,-.57,0,-.08,-.56,1.12,.57]))
KP=[15]*4+[13];KD=[.3,.65,.65,.65,.3];FM=[11,20,20,20,11]
UG={'waist':(40,1.5),'shoulder':(20,.6),'elbow':(15,.4),'neck':(8,.2)}
def model(full=True,payload=0.,floor=True,gain=1.):
    p=B.H+'/urdf/humanoid.urdf' if full else B.BI+'/urdf/biped.urdf'
    if False:
        r=ET.parse(p).getroot(); new={j[2] for j in B.J}|{'waist_base_link'}
        for e in list(r):
            if e.get('name') in new or (e.tag=='joint' and e.find('child').get('link') in new): r.remove(e)
        p=B.H+f'/urdf/_tmp_base_{os.getpid()}.urdf'; ET.ElementTree(r).write(p)
    s=mujoco.MjSpec.from_file(p)
    s.body('base_link').add_freejoint(); s.option.timestep=.002; s.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for g in s.geoms: g.conaffinity=0
    for j in s.joints:
        if j.type==mujoco.mjtJoint.mjJNT_HINGE:
            m=next((k[7] for k in B.J if k[0]==j.name),None); j.armature=m['arm'] if m else .005; j.frictionloss=.015
            if j.name in LEG: i=LEG.index(j.name)%5; kp,kd,f=KP[i]*gain,KD[i]*gain,FM[i]
            else: kp,kd=next(v for k,v in UG.items() if k in j.name); f=m['peak']
            a=s.add_actuator(name=j.name,target=j.name,trntype=mujoco.mjtTrn.mjTRN_JOINT); a.set_to_position(kp=kp,kv=kd); a.forcelimited=1;a.forcerange=[-f,f]
        elif j.type==mujoco.mjtJoint.mjJNT_SLIDE:                      # gripper jaws: one motor, rack and pinion, r 18 mm
            j.armature=.5*B.J3507['arm']/B.RP**2; j.damping=[2.,0,0]; j.frictionloss=1.
            if j.name.endswith('_a'):
                a=s.add_actuator(name=j.name[:9]+'grip',target=j.name,trntype=mujoco.mjtTrn.mjTRN_JOINT); a.set_to_position(kp=2000,kv=60); a.forcelimited=1; f=2*B.J3507['rated']/2/B.RP; a.forcerange=[-f,f]; a.ctrllimited=1; a.ctrlrange=[0,B.GRIP/1000]
            else:
                e=s.add_equality(name=j.name[:9]+'grip_sync',type=mujoco.mjtEq.mjEQ_JOINT,objtype=mujoco.mjtObj.mjOBJ_JOINT); e.name1=j.name; e.name2=j.name[:-1]+'a'; e.data[:5]=[0,1,0,0,0]
    if payload:
        for k in 'LR':
            b=s.body(f'{k}_forearm_link').add_body(name=f'{k}_payload',pos=[0,0,-.125]); g=b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[.02,0,0],mass=payload); g.contype=0;g.conaffinity=0
    if os.environ.get('ONE_PACK'):                                  # what-if: lower battery + rack (0.755 kg) left out
        b=s.body('torso_link'); dm=.755; c=np.array([B.CX-75.2,B.CY,153.])/1000-B.ORG['torso_link']; M0=float(b.mass); b.ipos=(M0*np.array(b.ipos)-dm*c)/(M0-dm); b.mass=M0-dm
    if floor:
        g=s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,size=[20,20,.1],rgba=[.86,.88,.9,1]); g.contype=0;g.conaffinity=1
    m=s.compile()
    return m,s
def run(a):
    tag,full,cmd,T,pay,swing=a[:6]; g=a[6] if len(a)>6 else 1.; m,_=model(full,pay,gain=g); d=mujoco.MjData(m); so=ort.SessionOptions();so.intra_op_num_threads=1
    S=ort.InferenceSession(B.H+'/../../checkpoints/walk_v7.onnx',so); inn=S.get_inputs()[0].name
    qa=[m.joint(n).qposadr[0] for n in LEG];va=[m.joint(n).dofadr[0] for n in LEG];aa=[m.actuator(n).id for n in LEG]; q0=np.array([Q0[n] for n in LEG])
    tr=a[7] if len(a)>7 else 0.                      # stance trim [rad]: feet move forward by ~0.29 m x tr, soles stay level
    q0=q0+tr*np.array([0,0,-1,0,-1,0,0,1,0,1])
    d.qpos[2]=.305;d.qpos[qa]=q0;d.ctrl[aa]=q0;up={}
    if full:
        for j in B.J: v=j[8]*B.D; d.qpos[m.joint(j[0]).qposadr[0]]=v; d.ctrl[m.actuator(j[0]).id]=v; up[j[0]]=v
    act=np.zeros(10,np.float32);ph=0.;tau=[];vel=[];fell=None;z=[];hh=[];utau=[];pw=[]
    for k in range(int(T*50)):
        t=k*.02; c=np.array(cmd if t>1 else (0,0,0)); mv=np.linalg.norm(c)>.05; ph=(ph+.02/.66)%1 if mv else 0.
        R=d.xmat[m.body('base_link').id].reshape(3,3)
        ob=np.concatenate([d.qvel[3:6]*.25,R.T@[0,0,-1],[c[0]*2,c[1]*2,c[2]*.25],d.qpos[qa]-q0,d.qvel[va]*.05,act,[np.sin(2*np.pi*ph),np.cos(2*np.pi*ph)]]).astype(np.float32)[None]
        act=np.clip(S.run(None,{inn:ob})[0][0],-2,2); d.ctrl[aa]=q0+.25*act
        if full and swing and mv:
            w=np.sin(2*np.pi*ph)*swing
            for s_,g in(('L',1),('R',-1)): d.ctrl[m.actuator(f'J_{s_}_shoulder_pitch').id]=-g*w
        for _ in range(10):
            mujoco.mj_step(m,d)
            if t>2.5: tau.append(d.actuator_force[aa].copy()); utau.append(np.delete(d.actuator_force,aa) if full else [0]); pw.append(np.abs(d.actuator_force[aa]*d.qvel[va]).sum())
        if t>2.5: vel.append(np.r_[(R.T@d.qvel[:3])[:2],d.qvel[5]]);z.append(d.qpos[2]);hh.append(np.degrees(np.arccos(np.clip(R[2,2],-1,1))))
        if d.qpos[2]<.16 or R[2,2]<.5: fell=round(t,2);break
    if len(tau)<50: return tag,dict(fell=fell)
    tau=np.abs(tau); n=lambda f:[round(float(max(f(tau[:,i]),f(tau[:,i+5]))),1) for i in range(5)]
    return tag,dict(fell=fell,v=np.mean(vel,0).round(2).tolist(),rms=n(lambda x:np.sqrt((x**2).mean())),p99=n(lambda x:np.percentile(x,99)),sat=n(lambda x:100*np.mean(x>.98*20)),P=round(float(np.mean(pw)),1),tilt=round(float(np.max(hh)),1),z=round(float(np.mean(z)),3),up=np.sqrt((np.array(utau)**2).mean(0)).round(1).tolist() if full else None)
C=dict(stand=(0,0,0),fwd04=(.4,0,0),fwd07=(.7,0,0),yaw05=(0,0,.5),side=(0,.25,0),back=(-.3,0,0))
if __name__=='__main__':
    m,_=model(False);print('biped mass',round(m.body_subtreemass[1],2));m,_=model(True);print('full mass',round(m.body_subtreemass[1],2),'nu',m.nu)
    jobs=[(f'biped {k}',False,c,10,0,0) for k,c in C.items()]+[(f'FULL  {k}',True,c,10,0,0) for k,c in C.items()]+[('FULL+swing fwd04',True,C['fwd04'],10,0,.35),('FULL+0.5kg/hand stand',True,C['stand'],10,.5,0)]
    with ProcessPoolExecutor(7) as ex:
        print('columns: yaw roll pitch knee ankle')
        for t,r in ex.map(run,jobs): print(t.ljust(22),r)
