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
    seg('rack A -> OR-ing board','torso_link','torso_link',[],[(X-44,20,262),(X-39,20,250),(X-20,20,242),(X-13,20,201)],7,'14AWG x2','XT60')
    seg('rack B -> OR-ing board','torso_link','torso_link',[],[(X-48,-14,150),(X-45,-25,176),(X-34,-25,183),(X-22,-22,190)],7,'14AWG x2','XT60')
    seg('OR-ing board -> waist bore -> pelvis (24 V + CAN/USB trunk)','torso_link','base_link',['J_waist_yaw'],[(X+5,32,190),(X+5,35,181),(X+3,8,164),(X,0,150),(X+31,0,140),(X+47,3,138),(54,-4,110),(54,-8,60),(52.6,-8.1,44)],7,'14AWG x2 + USB2 + CAN','XT60 + GH1.25'); S[-1]['via']=[(X+5,33,179.5),(X+4,22,172),(X+1,4,160),(X,0,150),(X+20,0,141),(X+31,0,140.5),(X+47,3,138.5)]
    # splitter board (electronics/leg_power_board) J7 + J8..J10 on its lower edge -> DM-MC02 power / CAN edge (towards -y)
    seg('split board -> leg MCU (24 V + 3x CAN)','base_link','base_link',[],[(51,-35.3,-19),(43,-20,-34),(0,-4,-40),(-45,-8,-40),(-60,-29,-5),(-64,-29,34)],6,'20AWG x2 (24 V) + CAN x3','XT30 + GH1.25')
    for s,k in(('L',1),('R',-1)):
        m=lambda p:(p[0],.18+k*(p[1]-.18),p[2]); y=lambda L:[m(p) for p in L]
        o1=mm(f'{s}2_Link'); o3=mm(f'{s}3_Link')
        seg(f'{s}: split board -> hip yaw','base_link','base_link',[],y([(51.2,24.6 if k>0 else 24.7,44),(50,33,60),(46,42,76),(36,53,93),(26,53.4,97)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip yaw -> hip roll','base_link',f'{s}0_Link',[f'J_{s}0'],y([(-34,53.5,97),(-56,53.5,97),(-61,53.5,84),(-56,53.5,50),(-34,53.5,28),(-27,53.5,12)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip roll -> hip pitch',f'{s}0_Link',f'{s}2_Link',[f'J_{s}1',f'J_{s}2'],y([(-27,53.5,-12),(-40,70,-30),(-58,105,-30),(-58,150,-24),(-30,172,-16),(o1[0],169,o1[2]),(o1[0],162,o1[2])]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: hip pitch -> knee (inside thigh cover)',f'{s}2_Link',f'{s}2_Link',[],[o1+np.array([0,k*44,-10]),o1+np.array([10,k*44,-40]),o1+np.array([12,k*44,-74]),o1+np.array([10,k*44,-108]),o1+np.array([0,k*44,-138])],5.5,PW,'XT30(2+2)')
        seg(f'{s}: knee -> shin entry',f'{s}2_Link',f'{s}3_Link',[f'J_{s}3'],[o3+np.array([0,k*49,0]),o3+np.array([0,k*58,-4]),o3+np.array([0,k*60,-30]),o3+np.array([0,k*52,-54]),o3+np.array([0,k*36,-62]),o3+np.array([0,k*20,-62.5])],5.5,PW,'XT30(2+2)')
        seg(f'{s}: shin entry -> ankle (inside shin guard)',f'{s}3_Link',f'{s}3_Link',[],[o3+np.array([0,k*20,-62.5]),o3+np.array([0,k*12,-72]),o3+np.array([0,k*6,-90]),o3+np.array([0,k*5,-99])],5.5,PW,'XT30(2+2)')
        a=lambda L:[(X+p[0],B.CY+k*p[1],p[2]+U) for p in L]
        seg(f'{s}: arm MCU -> shoulder pitch','torso_link','torso_link',[],[(X-18,-16.2,231 if k>0 else 203),(X-10,k*4,226 if k>0 else 206),(X-4,k*22,224 if k>0 else 214),(X,k*32,228),(X,k*32,232)],5.5,PW,'XT30(2+2)')
        seg(f'{s}: shoulder pitch -> roll','torso_link',f'{s}_shoulder_pitch_link',[f'J_{s}_shoulder_pitch'],a([(-8,30,213),(-22,44,205),(-34,72,205),(-42,90,225),(-42,105,262),(-34,112,282),(-18,112,278)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: roll -> yaw',f'{s}_shoulder_pitch_link',f'{s}_shoulder_roll_link',[f'J_{s}_shoulder_roll'],a([(-18,116,278),(-34,114,282),(-42,112,262),(-42,112,232),(-40,112,210),(-31,112,204)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: yaw -> elbow',f'{s}_shoulder_roll_link',f'{s}_upper_arm_link',[f'J_{s}_shoulder_yaw'],a([(-31,108,203),(-42,106,190),(-42,98,160),(-41,94,138),(-31,94,125)]),5.5,PW,'XT30(2+2)')
        seg(f'{s}: elbow -> gripper motor',f'{s}_upper_arm_link',f'{s}_forearm_link',[f'J_{s}_elbow'],a([(-31,96,121),(-42,98,108),(-42,106,92),(-38,110,78),(-26.5,110.5,74)]),5.5,PW,'XT30(2+2)')
    seg('split board -> waist motor','base_link','waist_base_link',[],[(51.2,8,44),(56,6,60),(56,0,80),(52,0,108),(42,0,118)],5.5,PW,'XT30(2+2)')
    seg('15 V DC/DC -> S100 / Jetson','torso_link','torso_link',[],[(X+15,30,200),(X+27,30,190),(X+40,48,186),(X+48,62,184),(X+53,66,185)],6,'16AWG x2','DC 5.5/2.5')
    seg('S100 -> arm MCU (USB)','torso_link','torso_link',[],[(X+54,66,221),(X+42,63,200),(X+36,30,190),(X+27,10,192),(X-6,6,218),(X-27,6,243)],5,'USB2 x2','USB-C')
    seg('neck yaw -> neck pitch','torso_link','neck_yaw_link',['J_neck_yaw'],[(X-10,-33.5,288),(X-10,-34.5,303),(X-18,-33,310),(X-31,-20,326),(X-25,-13,340)],5,PW,'XT30(2+2)'); S[-1]['via']=[(X-1,31.2,294),(X-1,31.2,306)]
    seg('torso -> head RDK X5 (5 V + gigabit)','torso_link','head_link',['J_neck_yaw','J_neck_pitch'],[(X+3,33.7,286),(X+3,34.2,300),(X-2,35,314),(X-14,34,328),(X-24,44,345),(X-42,52,364)],6,'18AWG x2 (5 V) + Cat5e flat','USB-C + RJ45')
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
