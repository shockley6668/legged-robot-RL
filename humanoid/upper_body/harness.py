"""Motor ports: side wall, ~5 mm in front of the rear face, plug radial (Damiao 2025 catalogue p.8). One plug per motor, the chain continues through a Y branch.
Cable harness: routes at zero pose + cut length of every segment from the worst case over the joint ranges."""
import numpy as np,json,itertools
import build_robot as B, check_full as C
Z=B.ORG; mm=lambda l:Z[l]*1000
def P(l,*uvz): return [mm(l)+np.array(p,float) for p in uvz]
S=[]       # name, link a, link b, joints crossed, points(world,zero pose), dia, wire, connector
def seg(n,a,b,js,pts,d,w,c): S.append(dict(name=n,a=a,b=b,joints=js,pts=[list(map(float,p)) for p in pts],d=d,wire=w,conn=c))
PW='16AWG x2 + CAN twisted pair 24AWG'
def rob():
    """offline check only (nothing is drawn in the CAD): does every motor and board have a free cable path through the holes and slots?"""
    X=B.CX; U=18                                                                              # U: waist raise
    seg('rack A -> OR-ing board','torso_link','torso_link',[],[(X-44,20,262),(X-39,20,240),(X-33,18,207)],7,'14AWG x2','XT60')
    seg('rack B -> OR-ing board','torso_link','torso_link',[],[(X-48,-14,150),(X-45,-25,176),(X-33,-18,207)],7,'14AWG x2','XT60')
    seg('OR-ing board -> waist bore -> pelvis (24 V + CAN/USB trunk)','torso_link','base_link',['J_waist_yaw'],[(X+8,29.5,205),(X+8,29.5,179),(X+3,5,165),(X,0,150),(X+31,0,140),(X+47,6,138),(54,12,110),(54,12,60),(50,12,23)],7,'14AWG x2 + USB2 + CAN','XT60 + GH1.25'); S[-1]['via']=[(X+8,29.5,179),(X+2,0,164),(X,0,150),(X+20,0,141),(X+31,0,140.5),(X+47,3,138.5)]
    seg('split board -> leg MCU','base_link','base_link',[],[(43,10,-15),(0,8,-38),(-45,0,-40),(-63,0,-6),(-64,0,2)],4,'20AWG x2 (24 V)','XT30')
    for s,k in(('L',1),('R',-1)):
        m=lambda p:(p[0],.18+k*(p[1]-.18),p[2]); y=lambda L:[m(p) for p in L]
        o1=mm(f'{s}2_Link'); o3=mm(f'{s}3_Link')
        seg(f'{s}: split board -> hip yaw','base_link','base_link',[],y([(51,28,10),(50,33,40),(46,42,70),(36,53,93),(26,53.4,97)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip yaw -> hip roll','base_link',f'{s}0_Link',[f'J_{s}0'],y([(-34,53.5,97),(-56,53.5,97),(-61,53.5,84),(-56,53.5,50),(-34,53.5,28),(-27,53.5,12)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip roll -> hip pitch',f'{s}0_Link',f'{s}2_Link',[f'J_{s}1',f'J_{s}2'],y([(-27,53.5,-12),(-40,70,-30),(-58,105,-30),(-58,150,-24),(-30,172,-16),(o1[0],169,o1[2]),(o1[0],162,o1[2])]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip pitch -> knee (inside thigh cover)',f'{s}2_Link',f'{s}2_Link',[],[o1+np.array([0,k*44,-10]),o1+np.array([10,k*44,-40]),o1+np.array([12,k*44,-74]),o1+np.array([10,k*44,-108]),o1+np.array([0,k*44,-138])],5.5,PW,'XT30(2+2)')
        seg(f'{s}: knee -> shin entry',f'{s}2_Link',f'{s}3_Link',[f'J_{s}3'],[o3+np.array([0,k*49,0]),o3+np.array([0,k*58,-4]),o3+np.array([0,k*60,-30]),o3+np.array([0,k*52,-54]),o3+np.array([0,k*36,-62]),o3+np.array([0,k*20,-62.5])],5.5,PW,'XT30(2+2)')
        seg(f'{s}: shin entry -> ankle (inside shin guard)',f'{s}3_Link',f'{s}3_Link',[],[o3+np.array([0,k*20,-62.5]),o3+np.array([0,k*12,-72]),o3+np.array([0,k*6,-90]),o3+np.array([0,k*5,-99])],5.5,PW,'XT30(2+2)')
        a=lambda L:[(X+p[0],B.CY+k*p[1],p[2]+U) for p in L]
        seg(f'{s}: arm MCU -> shoulder pitch','torso_link','torso_link',[],a([(24,24,176),(24,40,186),(20,34,196),(10,32,204),(0,32,214)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: shoulder pitch -> roll','torso_link',f'{s}_shoulder_pitch_link',[f'J_{s}_shoulder_pitch'],a([(-8,30,213),(-22,44,205),(-34,72,205),(-42,90,225),(-42,105,262),(-34,112,282),(-18,112,278)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: roll -> yaw',f'{s}_shoulder_pitch_link',f'{s}_shoulder_roll_link',[f'J_{s}_shoulder_roll'],a([(-18,116,278),(-34,114,282),(-42,112,262),(-42,112,232),(-40,112,210),(-31,112,204)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: yaw -> elbow',f'{s}_shoulder_roll_link',f'{s}_upper_arm_link',[f'J_{s}_shoulder_yaw'],a([(-31,108,203),(-42,106,190),(-42,98,160),(-41,94,138),(-31,94,125)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: elbow -> gripper motor',f'{s}_upper_arm_link',f'{s}_forearm_link',[f'J_{s}_elbow'],a([(-31,96,121),(-42,98,108),(-42,106,92),(-38,110,78),(-26.5,110.5,74)]),5.5,PW,'XT30(2+2)')
    seg('split board -> waist motor','base_link','waist_base_link',[],[(51,0,23),(56,0,40),(56,0,80),(52,0,108),(42,0,118)],5.5,PW,'XT30(2+2)')
    seg('15 V DC/DC -> S100 / Jetson','torso_link','torso_link',[],[(X+24,42,206),(X+27,40,215),(X+30,38,221)],7,'16AWG x2','DC 6.0/2.5')
    seg('S100 -> arm MCU + trunk (USB)','torso_link','torso_link',[],[(X+30,-38,221),(X+20,-45,205),(X+10,-25,190)],5,'USB2 x2','USB-C')
    seg('neck yaw -> neck pitch','torso_link','neck_yaw_link',['J_neck_yaw'],[(X-25,-4,246+U),(X-31,-24,274+U),(X-34,-26,296+U),(X-34,-18,316+U),(X-25,-13,322+U)],5,PW,'XT30(2+2)')
    seg('torso -> head RDK X5 (5 V + gigabit)','torso_link','head_link',['J_neck_yaw','J_neck_pitch'],[(X-24,24,268+U),(X-31,32,284+U),(X-31,34,306+U),(X-24,36,330+U),(X-20,38,346+U),(X-24,38,362+U)],6,'18AWG x2 (5 V) + Cat5e flat','USB-C + RJ45')
    return S
def lengths():
    lim={n:(lo,hi) for n,_,_,_,lo,hi in C.JO}
    for s in S:
        p=np.array(s['pts']); arc=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()); D=[]
        for q in itertools.product(*[np.linspace(*lim[j],13) for j in s['joints']]):
            T=C.fk(dict(zip(s['joints'],q))); T.setdefault('base_link',np.eye(4)); h=lambda l,x:(T[l]@np.r_[x,1])[:3]; D.append(np.linalg.norm(h(s['a'],s.get('p0',s['pts'][0]))-h(s['b'],s.get('p1',s['pts'][-1]))))
        s['route_mm']=round(arc); s['span_min']=round(min(D)); s['span_max']=round(max(D)); s['cut_mm']=int(np.ceil((max(arc*1.05,max(D)*1.25 if s['joints'] else 0)+30)/10)*10)
    return S
if __name__=='__main__':
    rob(); lengths(); json.dump(S,open(B.H+'/harness.json','w'),indent=1)
    for s in S: print(f"{s['name']:46s} route {s['route_mm']:4d}  span {s['span_min']:3d}-{s['span_max']:3d}  cut {s['cut_mm']} mm  {s['wire']}")
    print('total m',round(sum(s['cut_mm'] for s in S)/1000,2))
