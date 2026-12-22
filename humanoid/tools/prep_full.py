import sys,json,os;sys.path.insert(0,'upper_body')
import build_robot as B,numpy as np,xml.etree.ElementTree as ET
S=os.path.abspath('.work'); M=os.path.abspath('upper_body/meshes/biped_split')
r=ET.parse('upper_body/urdf/humanoid.urdf').getroot(); J=[]; v=lambda s:[float(x) for x in s.split()]
for j in r.findall('joint'):
    if j.get('type') not in('revolute','prismatic'): continue
    p,c=j.find('parent').get('link'),j.find('child').get('link')
    J.append(dict(type=j.get('type'),name=j.get('name'),parent=p,child=c,origin=(B.ORG[c]*1000).tolist(),axis=v(j.find('axis').get('xyz')),pose=dict((q[0],q[8]) for q in B.J).get(j.get('name'),0),lim=[float(j.find('limit').get(k)) for k in('lower','upper')]))
L=[dict(name=n,file=f'{M}/{n}_keep.stl') for n in B.SPL if not n.endswith('ankle')]
json.dump(dict(links=L,joints=J),open(S+'/full.json','w')); C=os.path.abspath('upper_body/cad')
open(S+'/asm.py','w').write(open('upper_body/cad/assemble_full.py').read().replace('@JSON@',S+'/full.json')); print(len(L),len(J))
