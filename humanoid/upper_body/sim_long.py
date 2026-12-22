"""30 s forward walking (command 0.4 m/s) of the full robot with the ORIGINAL policy: gain x trim map, 1 or 2 battery packs."""
from sim_check import *
if __name__=='__main__':
    J_=[(f'x{g} trim {t}',True,C['fwd04'],30,0,0,g,t) for g in(1.8,1.95,2.1,2.3,2.6) for t in(.03,.06,.09,.12)]
    print('packs:',1 if os.environ.get('ONE_PACK') else 2,'mass',round(model(True)[0].body_subtreemass[1],2))
    with ProcessPoolExecutor(4) as ex:
        for t,r in ex.map(run,J_): print(t.ljust(18),{k:r.get(k) for k in('fell','v','rms','tilt')})
