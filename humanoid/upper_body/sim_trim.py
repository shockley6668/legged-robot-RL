"""Stance trim that compensates the CoM shift of the full robot under the ORIGINAL policy."""
from sim_check import *
if __name__=='__main__':
    for trim in(0,.05):                                             # static CoM vs ankle
        m,_=model(True); d=mujoco.MjData(m); d.qpos[2]=.305
        for n,v in Q0.items(): d.qpos[m.joint(n).qposadr[0]]=v
        for j in B.J: d.qpos[m.joint(j[0]).qposadr[0]]=j[8]*B.D
        for n,k in(('J_L2',-1),('J_L4_ankle',-1),('J_R2',1),('J_R4_ankle',1)): d.qpos[m.joint(n).qposadr[0]]+=k*trim
        mujoco.mj_forward(m,d); f=(d.xpos[m.body('L4_Link_ankle').id]+d.xpos[m.body('R4_Link_ankle').id])/2; print('trim',trim,'mass',round(m.body_subtreemass[1],2),'CoM-ankle x mm',round((d.subtree_com[1]-f)[0]*1000,1),'CoM rel base',((d.subtree_com[1]-d.qpos[:3])*1000).round(1))
    G=(1.55,1.8,2.1); TR=(-.04,0,.03,.06,.09); jobs=[(f'x{g} t{t} {k}',True,c,10,0,0,g,t) for g in G for t in TR for k,c in C.items()]
    with ProcessPoolExecutor(8) as ex: R=dict(ex.map(run,jobs))
    for g in G:
        for t in TR: print(f'x{g} trim {t}',{k:('FALL %s'%R[f'x{g} t{t} {k}']['fell'] if R[f'x{g} t{t} {k}']['fell'] else [R[f'x{g} t{t} {k}']['v'][{'side':1,'yaw05':2}.get(k,0)],'tilt',R[f'x{g} t{t} {k}']['tilt']]) for k in C})
