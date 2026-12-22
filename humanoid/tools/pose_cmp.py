"""Every part in Fusion must sit where the URDF kinematics puts it in the display pose."""
import json,sys,numpy as np; sys.path.insert(0,'upper_body')
import check_full as C,build_robot as B
T=C.fk({j[0]:j[8] for j in B.J}); P=json.load(open(sys.argv[1])); bad=0; Q=np.array([[0,0,0,1],[300,0,0,1],[0,300,0,1],[0,0,300,1.]]).T
for l,n,m in P:
    M=np.array(m).reshape(4,4); M[:3,3]*=10; e=np.linalg.norm(((M-T[l])@Q)[:3],axis=0).max()
    if e>.05: bad+=1; print(f'{n:40s} off {e:.1f} mm')
print(len(P),'parts compared,',bad,'misplaced')
