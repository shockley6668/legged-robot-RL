"""Writes mjcf/humanoid.xml (coloured by material, leg gains x2.3) and optional renders + arm torque table."""
import os,sys,numpy as np,mujoco,trimesh
import build_robot as B, sim_check as S
RGB={'accent':[.97,.47,.08,1],'visor':[.03,.035,.055,1],'lens':[.10,.18,.45,1],'light':[1,.98,.85,1],'al':[.33,.35,.38,1],'cf':[.10,.10,.11,1],'print':[.93,.94,.95,1],'print_dark':[.05,.06,.08,1],'motor':[.13,.13,.15,1],'steel':[.75,.76,.78,1],'tpu':[.95,.45,.12,1],'pcb':[.08,.45,.28,1],'camera':[.2,.21,.23,1],'sztu':[0,.21,.57,1],'soft':[.60,.63,.67,1],'boot':[.93,.94,.95,1],'battery':[.16,.17,.19,1],'rack':[.08,.08,.09,1],'pom':[.80,.81,.83,1],'keep':[.17,.175,.19,1]}
def spec(gain=2.3,payload=0.):
    m,s=S.model(True,payload,gain=gain); L=B.write(); os.makedirs(B.H+'/meshes/visual',exist_ok=True); os.makedirs(B.H+'/mjcf',exist_ok=True)
    for l,d in L.items():
        b=s.body(l)
        for g in list(b.geoms):
            if g.type==mujoco.mjtGeom.mjGEOM_MESH: s.delete(g)
        G={}
        for r,me,_ in d['parts']: G.setdefault(r['mat'],[]).append(me)
        if 'keep' in d: G['keep']=[d['keep']]
        for k,ms in G.items():
            n=f'{l}__{k}'; trimesh.util.concatenate(ms).export(f'{B.H}/meshes/visual/{n}.STL')
            s.add_mesh(name=n,file=f'../meshes/visual/{n}.STL',inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            g=b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH,meshname=n,rgba=RGB[k],group=1); g.contype=0;g.conaffinity=0
        for g in b.geoms:
            if g.type!=mujoco.mjtGeom.mjGEOM_MESH: g.group=3
    used={g.meshname for g in s.geoms if g.meshname}
    for me in list(s.meshes):
        if me.name not in used: s.delete(me)
    s.visual.global_.offwidth=1600;s.visual.global_.offheight=1600;s.visual.headlight.ambient=[.42]*3;s.visual.headlight.diffuse=[.45]*3
    s.worldbody.add_light(pos=[1.5,1,2.5],dir=[-1.5,-1,-2.4],diffuse=[.55]*3,castshadow=True)
    s.add_texture(name='sky',type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,rgb1=[.95,.96,.97],rgb2=[.80,.83,.87],width=256,height=256)
    return s
def pose(m,d,up={},h=.305):
    mujoco.mj_resetData(m,d); d.qpos[2]=h
    for n,v in S.Q0.items(): d.qpos[m.joint(n).qposadr[0]]=v
    for j in B.J: d.qpos[m.joint(j[0]).qposadr[0]]=np.radians(up.get(j[0],j[8]))
    mujoco.mj_forward(m,d)
if __name__=='__main__':
    s=spec(); s.modelfiledir=B.H+'/mjcf'; m=s.compile(); d=mujoco.MjData(m); pose(m,d)
    k=s.add_key(name='home',qpos=d.qpos.copy(),ctrl=[d.qpos[m.actuator(i).trnid[0]+6] for i in range(m.nu)]); s.compile()
    open(B.H+'/mjcf/humanoid.xml','w').write(s.to_xml()); t=mujoco.MjModel.from_xml_path(B.H+'/mjcf/humanoid.xml'); print('mjcf ok mass',t.body_subtreemass[1],'nu',t.nu)
    print('CoM rel. base (mm)',((d.subtree_com[1]-d.qpos[:3])*1000).round(1),'head top above sole', None)
    lo=min((d.geom_xmat[g].reshape(3,3)@m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]].T)[2].min()+d.geom_xpos[g][2] for g in range(m.ngeom) if m.geom_type[g]==7)
    hi=max((d.geom_xmat[g].reshape(3,3)@m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]].T)[2].max()+d.geom_xpos[g][2] for g in range(m.ngeom) if m.geom_type[g]==7)
    print('height in default crouch (mm)',round((hi-lo)*1000)); print('straight-leg height',round((hi-lo)*1000+ (147.38+140.49)*(1-np.cos(.56))))
    for p in(0,.5,1.):
        mm,_=S.model(True,p,floor=False);dd=mujoco.MjData(mm); pose(mm,dd,{'J_L_shoulder_pitch':90,'J_L_shoulder_roll':0,'J_L_elbow':0}); dd.qvel[:]=0; mujoco.mj_forward(mm,dd)
        a=dd.qfrc_bias[mm.joint('J_L_shoulder_pitch').dofadr[0]]; e=dd.qfrc_bias[mm.joint('J_L_elbow').dofadr[0]]
        pose(mm,dd,{'J_L_shoulder_pitch':0,'J_L_shoulder_roll':90,'J_L_elbow':0}); r=dd.qfrc_bias[mm.joint('J_L_shoulder_roll').dofadr[0]]
        print(f'arm horizontal, payload {p} kg: pitch {abs(a):.2f}  roll {abs(r):.2f}  elbow {abs(e):.2f} Nm (J4310 rated 3 / peak 7)')
    from PIL import Image
    R=mujoco.Renderer(m,1200,1000); o=mujoco.MjvOption(); o.geomgroup[:]=0;o.geomgroup[0:3]=1
    lz=-lo
    def shot(fn,az,el,up={},dist=1.25,look=(0,0,.37)):
        pose(m,d,up,.305-lo); c=mujoco.MjvCamera(); c.lookat[:]=look;c.distance=dist;c.azimuth=az;c.elevation=el; R.update_scene(d,c,o); Image.fromarray(R.render()).save(fn); return R.render()
    P=B.H+'/docs/'
    W={'J_R_shoulder_pitch':60,'J_R_shoulder_roll':95,'J_R_shoulder_yaw':-80,'J_R_elbow':95,'J_neck_yaw':-20,'J_waist_yaw':-15}
    a=shot(P+'render_front_iso.png',150,-12); b=shot(P+'render_side.png',90,-5); c=shot(P+'render_back_iso.png',-35,-15); e=shot(P+'render_wave.png',165,-8,W,1.4)
