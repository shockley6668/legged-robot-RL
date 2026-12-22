# ---- inserted into build_upper_body.py at #@LOWER@ ----
BADGE=json.load(open('@CAD@/badge.json')); SPLIT=json.load(open('@CAD@/../meshes/biped_split/split.json'))
RACK='@CAD@/vendor/RoboMaster_battery_rack.step'
UB,ZA,ZB,VB=-75.2,200.0,198.0,32.5            # twin packs in the backpack: thickness centre u, rack origin heights (upper/lower), insertion offset v
# rack frame -> robot: rack x (103.5 long) = +z (upper, A) / -z (lower, B); rack y (insertion) = +v / -v; rack z (switch side) = rearwards
def tilt_plane(c,u,z,n):
    """construction plane through (u,z) script coords with normal n=(nx,0,nz), parallel to y"""
    d=n[0]*(CX+u)+n[2]*(z+DW+(DZ if z>200 else 0)); a=math.degrees(math.atan2(n[2],n[0])); C=c.constructionPlanes
    for sa in(-a,a,180-a,180+a):
        i=C.createInput(); i.setByAngle(c.yConstructionAxis,VI(math.radians(sa)),c.yZConstructionPlane); p=C.add(i); m=p.geometry.normal
        if abs(abs(m.x*n[0]+m.z*n[2])-1)<1e-6: break
        p.deleteMe()
    else: raise RuntimeError('plane')
    sg=1 if m.x*n[0]+m.z*n[2]>0 else -1; i=C.createInput(); i.setByOffset(p,VI(sg*d/10)); q=C.add(i); p.isLightBulbOn=False; q.isLightBulbOn=False; return q,sg
def polys(part,pl,sg,L,vc,zc,n,u0,z0,a0,a1,op,islands=False):
    """extrude polygons (v,z offsets) lying in the tilted plane; a0,a1 = distance along the outward normal"""
    c=part.c; sk=c.sketches.add(pl); sk.isComputeDeferred=True; t=(-n[2],0,n[0]); B=[]
    def w(p):
        h=p[1]+(zc-z0)/t[2]; return sk.modelToSketchSpace(P3((CX+u0+h*t[0])/10,(CY+vc+p[0])/10,(z0+DZ+DW+h*t[2])/10))
    for poly_ in L:
        for r_i,r_ in enumerate(poly_):
            P=[w(p) for p in r_]; P=[P3(p.x,p.y,0) for p in P]; l=sk.sketchCurves.sketchLines; f=l.addByTwoPoints(P[0],P[1]); q=f
            for p in P[2:]: q=l.addByTwoPoints(q.endSketchPoint,p)
            l.addByTwoPoints(q.endSketchPoint,f.startSketchPoint)
            if r_i==0: B.append((min(p.x for p in P),min(p.y for p in P),max(p.x for p in P),max(p.y for p in P)))
    sk.isComputeDeferred=False; pc=adsk.core.ObjectCollection.create()
    for pr in sk.profiles:
        b=pr.boundingBox
        if any(abs(b.minPoint.x-q[0])<2e-3 and abs(b.minPoint.y-q[1])<2e-3 and abs(b.maxPoint.x-q[2])<2e-3 and abs(b.maxPoint.y-q[3])<2e-3 for q in B): pc.add(pr)
    o=adsk.fusion.FeatureOperations; ei=c.features.extrudeFeatures.createInput(pc,{NEW:o.NewBodyFeatureOperation,CUT:o.CutFeatureOperation}[op])
    lo,hi=sorted((sg*a0,sg*a1)); ei.startExtent=adsk.fusion.OffsetStartDefinition.create(VI(lo/10)); ei.setDistanceExtent(False,VI((hi-lo)/10))
    if op==CUT: ei.participantBodies=[part.body]
    f=c.features.extrudeFeatures.add(ei); sk.isVisible=False
    if op==NEW: part.body=f.bodies.item(0); part.body.name=c.name
    return part
def engrave(T,chest):
    """emblem on the chest, FSR213 / HUMANOID right below it (robot left = viewer's right)"""
    if isinstance(chest,Dummy): return
    A=(86.,214.); V0=33.; up=lo=(1.,0,0.)
    def g(q,n,L,zc,a0,a1,op):
        if isinstance(q,Dummy): return
        pl,sg=tilt_plane(q.c,*A,n); polys(q,pl,sg,L,V0,zc,n,A[0],A[1],a0,a1,op)
    sh=[[BADGE['shield']]]; Z1,Z2,Z3=237.,211.,201.5          # script z = world - 32
    g(chest,up,sh,Z1,-.9,1,CUT); g(chest,lo,BADGE['text'],Z2,-.7,1,CUT); g(chest,lo,BADGE['text2'],Z3,-.7,1,CUT)
    b=Part(T,'sztu_badge','sztu'); g(b,up,sh,Z1,-.9,.5,NEW); g(b,up,BADGE['relief'],Z1,0.,.6,CUT)
    for nm,m,n,L,z,a0,a1 in(('sztu_badge_inlay','light',up,BADGE['relief'],Z1,0.,.45),('fsr213_inlay','sztu',lo,BADGE['text'],Z2,-.7,-.05),('humanoid_inlay','sztu',lo,BADGE['text2'],Z3,-.7,-.05)):
        b=Part(T,nm,m); g(b,n,L,z,a0,a1,NEW); b.c.attributes.add('hum','multi','1')
def outer_edges(part,ax,val,tol=1e-3,extra=lambda e:True):
    """edges lying in the plane ax=val (local v or u)"""
    def f(e):
        b=e.boundingBox; k={'v':(b.minPoint.y,b.maxPoint.y,part.oy,part.k),'u':(b.minPoint.x,b.maxPoint.x,part.ox,1)}[ax]
        return all(abs((q*10-k[2])*k[3]-val)<tol for q in k[:2]) and extra(e)
    return f
def batteries(T,O):
    for k,nm in((1,'A'),(-1,'B')):                          # A: upper, pulled out to the robot's left; B: lower, to the right
        Z=(lambda x:ZA+x) if k>0 else (lambda x:ZB-x); zz=lambda a,b_: tuple(sorted((Z(a),Z(b_))))
        b=Part(T,'TB48_battery_'+nm,'battery',k,O); b.box((UB-20.2,UB+20.2),(VB-101,VB+4),zz(4.5,75.5)); b.fillet(4,lambda e:abs(e.length-10.5)<1e-3)
        b.box((UB-21.5,UB+21.5),(VB+4,VB+36),zz(2.2,89.8),JOIN); b.fillet(3,lambda e:abs(e.pointOnEdge.y*10-O[1]-k*(VB+36))<1e-2 and e.length>3)
        b.box((UB-19,UB+19),(VB-3,VB+13.5),zz(76,89.9),CUT); b.cyl('v',UB,Z(73),7,VB+35,VB+37,CUT); b.cyl('v',UB,Z(73),5,VB+35,VB+36,JOIN); b.ext('v',[rect((UB-5,UB+5),zz(15+i*9,18+i*9)) for i in range(4)],VB+35.2,VB+37,CUT); b.c.attributes.add('hum','kg','0.670')
    P=[Part(T,'RoboMaster_battery_rack_'+n,'rack',1,O) for n in 'AB']
    if isinstance(P[0],Dummy): return
    im=app.importManager; root=adsk.fusion.Design.cast(app.activeProduct).rootComponent
    im.importToTarget(im.createSTEPImportOptions(RACK),root); oc=root.occurrences.item(root.occurrences.count-1); tm=adsk.fusion.TemporaryBRepManager.get(); V=adsk.core.Vector3D.create
    src=list(oc.component.bRepBodies) or [b for o in oc.childOccurrences for b in o.component.bRepBodies]; out=[]
    for g,z0 in((1,ZA),(-1,ZB)):
        M=adsk.core.Matrix3D.create(); M.setWithCoordinateSystem(P3((O[0]+UB)/10,(O[1]+g*VB)/10,z0/10),V(0,0,g),V(0,g,0),V(-1,0,0)); L=[]
        for b in src: t=tm.copy(b); tm.transform(t,M); L.append(t)
        for t in L[1:]: tm.booleanOperation(L[0],t,adsk.fusion.BooleanTypes.UnionBooleanType)
        out.append(L[0])
    for p,m in zip(P,out):
        bf=p.c.features.baseFeatures.add(); bf.startEdit(); p.c.bRepBodies.add(m,bf); bf.finishEdit(); p.body=p.c.bRepBodies.item(0); p.body.name='rack'; p.c.attributes.add('hum','kg','0.085'); p.c.attributes.add('hum','multi','1')
    oc.deleteMe()
def backpack(T):
    O=(CX,CY,0.); batteries(T,O); sp=lambda g,a,b_: tuple(sorted((g*a,g*b_)))
    # load frame: 4 mm back plate on the four side-plate screws, one shelf per rack (4x M3 into the rack end face), rests for the free battery ends
    f=Part(T,'pack_frame_PA12CF_print','print_dark',1,O); f.box((-41.3,-37.3),(-66,66),(164,300.3))
    for g in(1,-1): f.box((-41.3,-37.3),sp(g,52,66),(97.7,164.5),JOIN)
    f.box((-102.8,-37.3),(1,66),(297.5,300.3),JOIN)
    f.ext('z',[poly((-102.8,-1),(-102.8,-66),(-37.3,-66),(-37.3,-52),(-49,-45),(-49,-1))],97.7,100.5,JOIN)
    for g,z in((1,299),(-1,99)): f.holes('z',[(UB-w,g*v) for w in(22.5,-22.5) for v in(30,8)],3.4,z-3,z+3)
    f.box((-47.4,-41),(8,43),(194.5,206),JOIN); f.box((-47.4,-41),(-43,-8),(192,203.5),JOIN)                              # front stops of both racks
    f.box((-97.5,-37.3),(-66,-46),(197.2,203.9),JOIN); f.box((-54.6,-41),(-66,-50),(203,274),JOIN)                         # rest of battery A
    f.box((-97.5,-37.3),(46,66),(115.2,121.9),JOIN); f.box((-54.6,-41),(50,66),(121,192),JOIN)                             # rest of battery B
    for g in(1,-1):
        for z,h_,u0 in(((193,203),198,-27.5),((277,287),282,-29.5)): f.box((-41.3,u0),sp(g,62,69.8),z,JOIN); f.holes('v',[(-31 if h_<220 else -32.5,h_)],2.5,g*70,g*61)
        for z in((104,113),(232,244)): f.box((-51.6,-41),sp(g,60 if (g>0)==(z[0]>200) else 57,68.6),z,JOIN); f.holes('v',[(-47,(z[0]+z[1])/2)],2.5,g*68.7,g*59)
    f.ext('u',[rect((-32,32),(240,262)),rect((-40,-10),(170,188)),rect((10,40),(170,188)),rect((2,26),(205,229))],-50,-36,CUT)      # cable windows, vent behind the arm MCU
    f.cyl('z',0,0,43.5,160,167,CUT)                                                                  # clears the waist flange
    mc02(Part(T,'arm_mcu_STM32H7_board_DM_MC02','pcb',1,O),f,-37.3,1,6,217,1,1)
    big=f.tool('z',[rect((-112,-43),(-80,80))],90,310); vol=f.tool('z',[rect((-102.8,-20),(-68.5,68.5))],98,300)
    f.round_(vol,5.5,lambda e:abs(e.pointOnEdge.x*10-CX+102.8)<1e-3 or (e.boundingBox.maxPoint.x-e.boundingBox.minPoint.x)*10>50); f.bool(big,vol,'cut'); f.bool(f.body,big,'cut')   # follow the shell inside
    # shell
    p=Part(T,'backpack_shell_print',PR,1,O); p.box((-105.4,-42.5),(-71,71),(95.5,302.5)); b=p.body
    rear=lambda e,u:abs(e.pointOnEdge.x*10-CX-u)<1e-3
    p.round_(b,8,lambda e:rear(e,-105.4) or (e.boundingBox.maxPoint.x-e.boundingBox.minPoint.x)*10>50)
    inn=p.tool('z',[rect((-103.2,-30),(-68.8,68.8))],97.7,300.3); p.round_(inn,5.8,lambda e:rear(e,-103.2) or (e.boundingBox.maxPoint.x-e.boundingBox.minPoint.x)*10>50); p.bool(b,inn,'cut'); p.body=b; p.cyl('z',0,0,50,95,98,CUT)
    for g,z0 in((1,201),(-1,107)):
        zc=z0+45; p.box((UB-22.8,UB+22.8),sp(g,65,73),(z0,z0+90),CUT); p.box((-108,-88),sp(g,49,73),(zc-15,zc+15),CUT)         # battery door + finger scoop at the rear corner
        zs=249 if g>0 else 149; p.ext('u',[rect(sp(g,16,43.6),(zs-19.5,zs+19.5))],-108,-100,CUT)                                  # rack switch / charge LEDs
        q=Part(T,'pack_switch_ring_'+('A' if g>0 else 'B'),'accent',1,O); b=q.tool('u',[rect(sp(g,11.5,48),(zs-24,zs+24))],-116.4,-105.45); q.round_(b,6,lambda e:abs(e.length-1.095)<1e-4); q.body=b; q.ext('u',[rect(sp(g,16,43.6),(zs-19.5,zs+19.5))],-118,-104,CUT)
        zp=189 if g>0 else 209; q=Part(T,'battery_latch_'+('A' if g>0 else 'B'),'accent',1,O); q.box((UB-7,UB+7),sp(g,71.2,74.2),(184,214)); q.fillet(5,lambda e:abs(e.length-.3)<1e-4); q.holes('v',[(UB,zp)],3.4,g*70,g*76); p.holes('v',[(UB,zp)],2.5,g*66,g*73)
        q=Part(T,'battery_pull_ribbon_'+('A' if g>0 else 'B'),TP,1,O); q.box((UB-9,UB+9),sp(g,68.6,79),(zc+20,zc+21.2)); q.c.attributes.add('hum','kg','0.002')
        p.holes('v',[(-47,108.5),(-47,238)],3.4,g*66,g*73)
        p.ext('u',[rect(sp(g,-54,-10),((236 if g>0 else 130)+i*7,(239 if g>0 else 133)+i*7)) for i in range(5)],-108,-100,CUT)
        q=Part(T,'backpack_lamp_'+('L' if g>0 else 'R'),'accent',g,O); q.box((-106.3,-105.42),(40,54),(281,285))
    b=Part(T,'power_oring_board_40A','pcb',1,O); b.box((-18,28),(-29,29),(183,197)); b.c.attributes.add('hum','kg','0.080')     # on the tray, 3 mm standoffs
    b=Part(T,'dcdc_15V10A_S100','pcb',1,O); b.box((4,25.8),(5,58),(202,233)); b.c.attributes.add('hum','kg','0.090')              # both converters hang on the back of the S100 mount
    b=Part(T,'dcdc_5V5A_X5','pcb',1,O); b.box((11.8,25.8),(-56,-6),(203,231)); b.c.attributes.add('hum','kg','0.040')
def arcs(x0,amp,z0,z1,n,side):
    """bellows edge from z0 to z1, bulging to +x (side=1) or -x"""
    o=[]; h=(z1-z0)/n
    for i in range(n):
        for j in range(6): o.append((x0+side*amp*math.sin(math.pi*j/6),z0+h*(i+j/6)))
    o.append((x0,z1)); return o
def mc02(b,holder,u0,d,v0,z0,sx,sy,kg='0.035'):
    """DM-MC02 (56x40, 4x D2.5 on 36x36, off centre) on 4 mm bosses of `holder`; u0 = boss root, d = side the components face, board x -> sx*v, board y -> sy*z. M2x8 into D1.6"""
    h=[(v0+sx*x,z0+sy*y) for x in(-10.2,25.8) for y in(-18,18)]; p=u0+d*4; f=p+d*1.6; R=lambda x,y: rect(tuple(sorted((v0+sx*x[0],v0+sx*x[1]))),tuple(sorted((z0+sy*y[0],z0+sy*y[1]))))
    for a,c_ in h: holder.cyl('u',a,c_,3,u0-d*.5,p,JOIN)
    holder.holes('u',h,1.6,u0-d*3.4,p+d)
    b.ext('u',[R((-28,28),(-20,20))],p,f); b.holes('u',h,2.5,p-d,f+d)
    b.ext('u',[R((-27,22),(-15,15))],f,f+d*4.5,JOIN); b.ext('u',[R((-28,-16),(-19.5,-8)),R((-28,-16),(8,19.5))],f,f+d*10.5,JOIN); b.ext('u',[R((-12,12),(14.5,20))],f,f+d*6,JOIN); b.c.attributes.add('hum','kg',kg)
def lower(root):
    def link(n):
        o=root.occurrences.addNewComponent(adsk.core.Matrix3D.create()); o.component.name=n; return o.component
    # ================= pelvis =================
    B=link('base_link'); O=(0,.2,0)
    # front: flush cover on the frame edge, no battery here any more
    c=Part(B,'pelvis_front_cover_print',PR,1,O); c.ext('v',[poly((55,-42),(59.7,-42),(59.7,-55.3),(63.6,-55.3),(81.2,56),(81.2,65),(73.4,79.3),(65,79.3),(55,60))],-65,65)
    c.fillet(7,lambda e:abs(e.length-13)<1e-3 and e.pointOnEdge.x*10>70); c.fillet(4,lambda e:abs(abs(e.pointOnEdge.y*10-.2)-65)<1e-3 and e.boundingBox.minPoint.x*10>63.4)
    c.ext('v',[poly((40,-39),(61.6,-39),(61.6,-52.6),(61.8,-52.6),(78.6,55.8),(78.6,64.3),(71.9,76.7),(40,76.7))],-62.2,62.2,CUT)
    fh=[(64.1,8.5),(67.2,29.8),(60.2,-14.2)]
    for g in(1,-1):
        for u,z in fh: c.cyl('v',u,z,4.6,g*57,g*62.4,JOIN)
        c.holes('v',fh,2.5,g*56,g*66)
    c.ext('u',[rect((-34,34),(20+i*7,23+i*7)) for i in range(4)],60,90,CUT)
    for g in(1,-1): c.ext('v',[rect((40,77.2),(41.8,58.6)),rect((40,63.2),(-41.4,-28.4))],g*62,g*66,CUT)          # room for the bracket ears
    # electronics/leg_power_board: PCB x (board) = robot y, PCB y = z; board centre at z 15, component side to the front
    PX,PZ=47.,15.; ph=[(v,PZ+w) for v in(-46,46) for w in(-21,9)]
    b=Part(B,'leg_power_split_board','pcb',1,O); b.ext('u',[rect((-50,50),(PZ-25,PZ+25))],PX,PX+1.6); b.holes('u',ph,3.4,PX-1,PX+3); f_=PX+1.6
    b.ext('u',[rect((v-7,v+7),(PZ+16.9,PZ+25.7)) for v in(-41,-24.5,7.9,24.4,40.9)],f_,f_+5.2,JOIN); b.ext('u',[rect((-16.05,-.55),(PZ+11.5,PZ+25.7))],f_,f_+8.1,JOIN)      # 5x XT30(2+2), XT60
    b.ext('u',[rect((-42.2,-28.8),(PZ-24.8,PZ-20.8)),rect((-19.9,-14.1),(PZ-24.2,PZ-20.2)),rect((8.8,17.2),(PZ-24.2,PZ-20.2)),rect((29.1,34.9),(PZ-24.2,PZ-20.2)),rect((-3.8,3.8),(PZ-19.5,PZ-13.5))],f_,f_+4.2,JOIN)   # XT30, 3x GH1.25, DIP switch
    b.ext('u',[rect((-40,-31),(PZ-30.8,PZ-24.7))],f_,f_+5.2,JOIN); b.ext('u',[rect((v-5.2,v+5.2),(PZ-14.7,PZ-4.3)) for v in(-25.5,31)],f_,f_+10.5,JOIN); b.c.attributes.add('hum','kg','0.040')
    for g,n in((1,'L'),(-1,'R')):                              # M3x12 from outside through the free side-plate holes, board on 4x M3x8 from the front
        q=Part(B,'leg_board_bracket_PA12CF_print_'+n,'print_dark',g,O); q.box((41,54),(61.5,65.2),(-41,58)); q.ext('v',[poly((44,-40.6),(57.1,-40.4),(57.1,-29.2),(44,-24))],59.2,65.2,JOIN); q.cyl('v',57.1,-34.8,5.6,59.2,65.2,JOIN)
        q.ext('v',[poly((44,40),(71,46.7),(71,57.9),(44,58))],59.2,65.2,JOIN); q.cyl('v',71,52.3,5.6,59.2,65.2,JOIN)
        q.box((54.5,64),(58,66),(-42,-38.8),CUT)                                                              # stays above the floor of the front cover
        q.box((41,45),(42.5,62),(-11,-1),JOIN); q.box((41,45),(42.5,62),(19,27.5),JOIN)
        for z in(-6,24): q.cyl('u',46,z,3.5,44.5,PX,JOIN)
        q.holes('u',[(46,-6),(46,24)],2.5,40,48); q.holes('v',[(57.1,-34.8),(71,52.3)],2.5,58,66)
    # rear: flush cover instead of the old rear pod, carries the leg controller
    ro=[(-60,78.5),(-70,78.5),(-76.5,68),(-76.5,2),(-60,-45),(-50,-55.3),(-47.6,-55.3)]; ri=[(-59,76),(-68.8,76),(-74,67.3),(-74,2.4),(-57.9,-43.6),(-47,-54.5)]
    c=Part(B,'pelvis_back_cover_print',PR,1,O); c.ext('v',[poly((-58.5,78.5),*ro[1:],(-47.6,-45.6),(-58.5,-20))],-65,65)
    c.fillet(7,lambda e:abs(e.length-13)<1e-3 and e.pointOnEdge.x*10<-59); c.fillet(4,lambda e:abs(abs(e.pointOnEdge.y*10-.2)-65)<1e-3 and e.boundingBox.maxPoint.x*10<-59.9)
    c.ext('v',[poly((-50,76),*ri[1:-1],(-49.5,-52.9),(-40,-52.9),(-40,76))],-62.2,62.2,CUT)
    rh=[(-65.8,65.2),(-63.8,-19.8)]; mh=[(-67.5,9),(-67.5,36.7)]                 # rh: cover, mh: leg MCU plate (same side-plate holes as before)
    for g in(1,-1):
        for u,z in rh: c.cyl('v',u,z,4.4,g*57,g*62.4,JOIN)
        c.holes('v',rh,2.5,g*56,g*66)
    c.ext('u',[rect((-34,34),(20+i*7,23+i*7)) for i in range(5)],-80,-70,CUT)
    q=Part(B,'pelvis_back_stripe','accent',1,O); q.box((-77.3,-76.52),(-34,34),(8,12))
    for g in(1,-1): c.ext('v',[rect((-73.2,-40),(2.6,43.4))],g*61.9,g*66,CUT)                                 # room for the plate ends
    q=Part(B,'leg_mcu_plate_PA12CF_print','print_dark',1,O); q.ext('u',[poly((-65,3),(65,3),(65,43),(44,43),(44,60),(-16,60),(-16,43),(-65,43))],-55.5,-51.5)
    for g in(1,-1):
        q.box((-72.6,-51.5),tuple(sorted((g*61.6,g*65))),(3,43),JOIN)
        for u,z in mh: q.cyl('v',u,z,4.4,g*57,g*62,JOIN)
        q.holes('v',mh,2.5,g*56,g*66)
    q.ext('u',[rect((-58,-20),(9,37)),rect((0,24),(24,48))],-57,-50,CUT)                                     # plug side and back of the board stay open
    mc02(Part(B,'leg_mcu_DM_MC02','pcb',1,O),q,-55.5,-1,4,36,1,-1)
    # ================= legs =================
    for k,sd in((1,'L'),(-1,'R')):
        for i in(0,1): link('%s%d_Link'%(sd,i))
        # ---- thigh ----
        o=SPLIT[sd+'2_Link']['origin']; A=link(sd+'2_Link'); KZ=-147.38; hub=[('c',0,0,44.5),('c',0,KZ,44.5),poly((-38,-20),(30,-20),(30,KZ+20),(-38,KZ+20))]
        t=Part(A,'thigh_core_print_'+sd,'soft',k,o)
        t.ext('v',[poly(*arcs(-40,3,-110,-37,6,-1),(33,-37),(33,-74),(16,-89),(6,-99),(6,-110))],1.5,25.5)
        t.ext('v',[poly(*arcs(-40,3,-110,-37,6,-1),*arcs(32,3,-37,-110,6,1)[1:-1],(32,-110))],25.5,30.9,JOIN)
        t.cyl('v',0,0,48.6,1,31,CUT); t.cyl('v',0,KZ,48.6,1,31,CUT); t.holes('v',[(-33.6,-90.4),(-33.6,-57),(24.1,-57),(-5,-84.7),(-5,-63.9)],2.5,31,17); t.holes('v',[(24.1,-90.4)],2.5,31,25)
        t.ext('v',[rect((-26,-12),(-92,-56))],1,22,CUT) 
        t=Part(A,'thigh_cover_print_'+sd,PR,k,o); t.ext('v',hub,39.6,50.5); t.fillet(4,outer_edges(t,'v',50.5))
        t.ext('v',[('c',0,0,42.4),('c',0,KZ,42.4),poly((-36,-18),(28,-18),(28,KZ+18),(-36,KZ+18))],39,48.4,CUT)
        for z in(-84.7,-63.9): t.cyl('v',-5,z,4.2,39.6,49,JOIN)
        t.holes('v',[(-5,-84.7),(-5,-63.9)],3.4,39,52); t.holes('v',[(-5,-84.7),(-5,-63.9)],6.2,47,52)
        for z in(0,KZ): t.cyl('v',0,z,22,49.7,52,CUT); t.cyl('v',0,z,7,47,52,CUT); t.holes('v',ring(10,31,0,0,z),4.5,47,52)
        t.ext('v',[poly((8,-66-i*8),(24,-60-i*8),(24,-57-i*8),(8,-63-i*8)) for i in range(4)],47,52,CUT)
        for z,nm in((0,'hip'),(KZ,'knee')):
            q=Part(A,'%s_ring_%s'%(nm,sd),'accent',k,o); q.cyl('v',0,z,21.8,49.75,51.2); q.cyl('v',0,z,17,49,52,CUT)
        # ---- shin ----
        o=SPLIT[sd+'3_Link']['origin']; A=link(sd+'3_Link'); AZ=-140.49
        def sh(d): return [(-23.4+d,-108),(-29+d,-88),(-29+d,-42),(29-d,-42),(29-d,-88),(23.4-d,-108)]
        s=Part(A,'shin_guard_print_'+sd,PR,k,o); s.ext('v',[poly(*sh(0))],-.4,24.6); s.fillet(6,outer_edges(s,'v',24.6,extra=lambda e:e.boundingBox.maxPoint.z-e.boundingBox.minPoint.z>1))
        s.cyl('v',0,0,50.4,-1,26,CUT); s.cyl('v',0,AZ,39.6,-1,26,CUT)
        s.ext('v',[poly((-17,-97),(-26,-88),(-26,-56),(26,-56),(26,-88),(17,-97))],-1,22,CUT)
        sc=[(u,z) for u in(-18.5,18.5) for z in(-94.5,-55.8)]
        for u,z in sc: s.cyl('v',u,z,4.4,-.4,22.5,JOIN)
        s.holes('v',sc,2.5,-.5,14); s.box((-9,9),(3,17),(-60,-48),CUT); s.box((-9,9),(-.5,14),(-104,-94),CUT)
        s.ext('v',[rect((-12,12),(-92+i*6,-89+i*6)) for i in range(2)],21,26,CUT)
        q=Part(A,'shin_band_'+sd,'accent',k,o); b=q.tool('v',[rect((-29.9,29.9),(-76,-68))],0,25.5); q.round_(b,6.9,lambda e:abs(e.length-.8)<1e-4 and abs((e.pointOnEdge.y*10-o[1])*k-25.5)<1e-3)
        n_=q.tool('v',[rect((-29.05,29.05),(-78,-66))],-1,24.65); q.round_(n_,6.05,lambda e:abs(e.length-1.2)<1e-4 and abs((e.pointOnEdge.y*10-o[1])*k-24.65)<1e-3); q.bool(b,n_,'cut'); q.body=b
        # ---- boot ----
        o=SPLIT[sd+'4_Link_ankle']['origin']; A=link(sd+'4_Link_ankle')
        prof=[(-60,-40),(-61,-33),(-59,-24),(-53,-16.5),(-45,-13.6),(60,-13.6),(70,-17),(79,-24.5),(83.5,-33),(83,-40)]
        def plan(p,g,z0,z1,u0=-61,u1=83.5):
            b=p.tool('z',[rect((-61+g,83.5-g),(-37+g,15-g))],z0,z1); p.round_(b,19-g,lambda e:abs(e.length*10-abs(z1-z0))<1e-3 and e.geometry.curveType==adsk.core.Curve3DTypes.Line3DCurveType and abs(e.boundingBox.maxPoint.x-e.boundingBox.minPoint.x)<1e-5 and abs(e.boundingBox.maxPoint.y-e.boundingBox.minPoint.y)<1e-5); return b
        b=Part(A,'boot_print_'+sd,'boot',k,o); m=b.tool('v',[poly(*prof)],-37,15); b.bool(m,plan(b,0,-41,-10),'and'); b.body=m
        b.fillet(3.5,lambda e:abs(e.boundingBox.minPoint.z*10-o[2]+13.6)<1e-2 and abs(e.boundingBox.maxPoint.z*10-o[2]+13.6)<1e-2)
        b.ext('v',[('c',0,0,27),poly((-27,0),(27,0),(40,-16),(-38,-16))],.6,5.5,JOIN); b.cyl('v',0,0,38.8,-40,.6,CUT)
        b.box((20,90),(-40,20),(-41,-37.2),CUT); b.box((-70,-20),(-40,20),(-41,-37.2),CUT)
        ap=[('c',0,0,22),poly((-22,0),(22,0),(30,-31),(-28,-31))]; b.ext('v',ap,5.5,8.7,CUT)
        out6=ring(6,9.95,30); fx=[(-19,-24),(21,-24)]; b.holes('v',[(q,p_) for p_,q in ring(6,9.95,0)],3.4,0,6); b.cyl('v',0,0,5,0,6,CUT); b.holes('v',fx,2.5,.6,6); b.holes('v',fx,6.4,8.6,17)                 # driver access through the outer wall
        q=Part(A,'ankle_plate_6061_'+sd,AL,k,o); q.ext('v',[('c',0,0,21.8),poly((-21.8,0),(21.8,0),(29.6,-30.7),(-27.6,-30.7))],5.5,8.5); q.holes('v',[(u,p_) for p_,u in ring(6,9.95,0)]+fx,3.4,5,9); q.cyl('v',0,0,5,5,9,CUT)
        b.cyl('v',0,0,27.4,8.7,16,CUT); ch=[(-27.5,-6),(27.5,-6)]
        for u,z in ch: b.cyl('v',u,z,3.2,5.3,8.7,JOIN)
        b.holes('v',ch,2.1,.6,9)
        q=Part(A,'ankle_cap_print_'+sd,PR,k,o); q.ext('v',[('c',0,0,27),poly((-27,0),(27,0),(38,-13.3),(-36,-13.3))],8.8,14.8); q.fillet(2.5,outer_edges(q,'v',14.8)); q.ext('v',[('c',0,0,20.5)],8,12.4,CUT); q.cyl('v',0,0,16,14,15,CUT); q.holes('v',ch,2.8,8,16); q.holes('v',ch,5.2,12.6,16)
        q=Part(A,'ankle_ring_'+sd,'accent',k,o); q.cyl('v',0,0,15.8,14.05,15.6); q.cyl('v',0,0,11.5,13,16,CUT)
        for nm,u0,u1 in(('front',20,84),('heel',-62,-20)):
            q=Part(A,'outsole_%s_tpu_%s'%(nm,sd),TP,k,o); m=plan(q,.4,-40.2,-37.2); t_=q.tool('z',[rect((u0+.1,u1-.1) if u0<0 else (u0+.1,u1),(-40,20))],-42,-36); q.bool(m,t_,'and'); q.body=m
            for i in range(int((u1-u0-8)//8)): q.box((u0+7+i*8,u0+9+i*8),(-40,20),(-41,-39.2),CUT)
