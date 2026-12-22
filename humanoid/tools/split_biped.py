"""Keeps the load-bearing pieces + motors of the biped meshes; drops the printed shells. Output: mm, base_link frame, zero pose."""
import trimesh,numpy as np,json,xml.etree.ElementTree as ET
D='../resources/biped/meshes/'; O='upper_body/meshes/biped_split/'; r=ET.parse('../resources/biped/urdf/biped.urdf').getroot(); org={'base_link':np.zeros(3)}
for j in r.findall('joint'):
    if j.get('type')=='revolute': org[j.find('child').get('link')]=org[j.find('parent').get('link')]+np.array([float(x) for x in j.find('origin').get('xyz').split()])*1000
K={}
for n in org:
    ps=trimesh.load(D+n+'.STL').split(only_watertight=False); keep=[];drop=[]
    for p in ps:
        b=p.bounds*1000; e=np.ptp(b,axis=0); s=1 if n[0]=='L' else -1; ok=True
        if n=='base_link':
            c=b.mean(0); ok=not((b[0,0]<-73) or (b[1,0]<-70 and e[0]>20) or (b[1,0]>78) or (b[0,2]>89.5 and e[2]>5 and b[1,2]>96) or b[1,2]<-49 or (b[0,0]<-72.5 and b[1,0]<-72 ))
            if abs(b[0,0]+102.7)<.3: ok=False
            if b[0,0]>40 and abs(b[0,1])<62 and abs(b[1,1])<62 and b[0,2]<89.5: ok=False      # small hardware of the old front pod
        elif n[1]=='2': ok=not(abs(b[0,2]+120.5)<1 and e[2]>60)
        elif n[1]=='3': ok=not(-111<b[0,2]<-106 and 60<e[2]<70)
        elif n[1]=='4': ok=False
        (keep if ok else drop).append(p)
    def dump(L,tag):
        if not L: return None
        m=trimesh.util.concatenate(L); m.apply_scale(1000); m.apply_translation(org[n]); m.export(O+f'{n}_{tag}.stl'); return m.bounds.round(1).tolist()
    K[n]=dict(origin=org[n].tolist(),keep=len(keep),drop=len(drop)); dump(keep,'keep'); dump(drop,'drop'); print(n,K[n]['keep'],[(np.round(p.bounds*1000,0).tolist()) for p in drop if len(p.faces)>90])
json.dump(K,open(O+'split.json','w'))
