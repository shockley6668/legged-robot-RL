"""Recommended configuration (leg gain x2.3, stance trim 0.09 rad), 30 s runs of the ORIGINAL policy: all commands, payload, leg torque."""
from sim_check import *
if __name__=='__main__':
    G,TR=2.3,.09; T=30
    J_=[(f'{k}',True,c,T,0,0,G,TR) for k,c in C.items()]+[(f'.5kg/hand {k}',True,C[k],T,.5,0,G,TR) for k in('stand','fwd04','yaw05','back')]
    with ProcessPoolExecutor(7) as ex:
        print('gain',G,'trim',TR,' leg columns: yaw roll pitch knee ankle (peak 11 20 20 20 11 Nm)')
        for t,r in ex.map(run,J_): print(t.ljust(20),{k:r.get(k) for k in('fell','v','rms','p99','P','tilt')})
