"""Humanoid upper body for SZTU_FSR213Humanoid. Runs inside Autodesk Fusion.
All dimensions in mm, in the biped's base_link frame (x fwd, y left, z up), zero pose."""
import adsk.core, adsk.fusion, math, json
NEW,JOIN,CUT = 'new','join','cut'
CX,CY = -4.18,-0.17            # waist axis = centre bore of the existing hip top plate
ZS    = 232.0                  # shoulder height
YO    = 74.0                   # torso half width (outer face of side plate)
VA    = 112.0                  # arm centre plane, from torso centre
LU    = 121.0                  # shoulder -> elbow
ZN    = 308.0                  # neck pitch axis height
DW    = 18.0                   # waist raise: hollow bearing + cable chamber; everything above the waist moves up
DZ    = 14.0                   # shoulder raise: whole arm, and everything of torso/head above z=200
HU,HZ,HR,HW,HF,HT = 2.0,ZN+24.0,66.0,70.0,40.0,1.6   # helmet centre, radius, half width, end rounding, wall
CZ    = ZN+26.0                # stereo camera optical axis height (GS130WI, 70 mm baseline)
S     = 105.5                  # waist motor seat
FOOT  = [(38.17,27.80),(38.17,-27.80),(-32.98,24.75),(-32.98,-24.75)]  # existing D4.14 holes
AL,CF,PR,MO,ST,TP = 'al','cf','print','motor','steel','tpu'
app=adsk.core.Application.get()
P3=adsk.core.Point3D.create; VI=adsk.core.ValueInput.createByReal
class Part:
    def __init__(s,link,name,mat,sgn=1,o=None):
        occ=link.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        s.c=occ.component; s.c.name=name; s.mat=mat; s.k=sgn; s.body=None; s.arm=link.name[:2] in('L_','R_'); s.dw=0 if link.name in('waist_base_link','base_link') else DW; s.o=o; s.ox,s.oy=(o[0],o[1]) if o else (CX,CY)
        s.c.attributes.add('hum','mat',mat)
    def _z(s,z): return z+s.o[2] if s.o else z+s.dw+(DZ if s.arm or z>200 else 0)
    def _w(s,ax,p,q,t=0):
        # local (u,v,z) -> world mm
        if ax=='z': u,v,z=p,q,t
        elif ax=='u': u,v,z=t,p,q
        else: u,v,z=p,t,q
        if ax!='z': z=s._z(z)
        return P3((s.ox+u)/10,(s.oy+s.k*v)/10,z/10)
    def ext(s,ax,shapes,a0,a1,op=NEW):
        c=s.c; pl={'z':c.xYConstructionPlane,'u':c.yZConstructionPlane,'v':c.xZConstructionPlane}[ax]
        sk=c.sketches.add(pl); sk.isComputeDeferred=True
        for sh in shapes:
            if sh[0]=='c':
                _,p,q,r=sh; w=s._w(ax,p,q); sk.sketchCurves.sketchCircles.addByCenterRadius(sk.modelToSketchSpace(s._flat(ax,w)),r/10)
            else:
                pts=[sk.modelToSketchSpace(s._flat(ax,s._w(ax,p,q))) for p,q in sh[1]]
                L=sk.sketchCurves.sketchLines; first=L.addByTwoPoints(pts[0],pts[1]); prev=first
                for pt in pts[2:]: prev=L.addByTwoPoints(prev.endSketchPoint,pt)
                L.addByTwoPoints(prev.endSketchPoint,first.startSketchPoint)
        sk.isComputeDeferred=False
        pc=adsk.core.ObjectCollection.create()
        for pr in sk.profiles: pc.add(pr)
        if pc.count==0: raise RuntimeError('no profile '+c.name)
        if ax=='z': a0,a1=s._z(a0),s._z(a1)
        off,sg={'z':(0,1),'u':(s.ox,1),'v':(s.oy,s.k)}[ax]
        lo,hi=sorted((off+sg*a0,off+sg*a1))
        n=pl.geometry.normal; d={'z':n.z,'u':n.x,'v':n.y}[ax]
        if d<0: lo,hi=-hi,-lo
        ops=adsk.fusion.FeatureOperations
        o={'new':ops.NewBodyFeatureOperation,'join':ops.JoinFeatureOperation,'cut':ops.CutFeatureOperation}[op]
        ei=c.features.extrudeFeatures.createInput(pc,o)
        ei.startExtent=adsk.fusion.OffsetStartDefinition.create(VI(lo/10))
        ei.setDistanceExtent(False,VI((hi-lo)/10))
        if op!=NEW: ei.participantBodies=[s.body]
        f=c.features.extrudeFeatures.add(ei); sk.isVisible=False
        if op==NEW: s.body=f.bodies.item(0)
        elif c.bRepBodies.count: s.body=max(c.bRepBodies,key=lambda b:b.volume)
        s.body.name=c.name; return s
    def _flat(s,ax,w):
        return P3(w.x,w.y,0) if ax=='z' else P3(0,w.y,w.z) if ax=='u' else P3(w.x,0,w.z)
    def cyl(s,ax,p,q,r,a0,a1,op=NEW): return s.ext(ax,[('c',p,q,r)],a0,a1,op)
    def box(s,u,v,z,op=NEW): return s.ext('z',[rect(u,v)],z[0],z[1],op)
    def holes(s,ax,pts,d,a0,a1): return s.ext(ax,[('c',p,q,d/2) for p,q in pts],a0,a1,CUT)
    def fillet(s,r,sel=lambda e:True):
        ec=adsk.core.ObjectCollection.create()
        for e in s.body.edges:
            if sel(e): ec.add(e)
        fi=s.c.features.filletFeatures.createInput(); fi.addConstantRadiusEdgeSet(ec,VI(r/10),True)
        s.c.features.filletFeatures.add(fi); s.body=max(s.c.bRepBodies,key=lambda b:b.volume); return s
    def rev(s,pts):
        # new body: closed (r,z) polygon turned about the part's z axis
        c=s.c; pl=c.xZConstructionPlane; pi=c.constructionPlanes.createInput(); pi.setByOffset(pl,VI(s.oy/10*(1 if pl.geometry.normal.y>0 else -1))); pl=c.constructionPlanes.add(pi); pl.isLightBulbOn=False
        sk=c.sketches.add(pl); sk.isComputeDeferred=True; l=sk.sketchCurves.sketchLines; w=lambda r,z: sk.modelToSketchSpace(s._w('v',r,z)); Q=[w(*p) for p in pts]; a=l.addByTwoPoints(Q[0],Q[1]); q=a
        for p in Q[2:]: q=l.addByTwoPoints(q.endSketchPoint,p)
        l.addByTwoPoints(q.endSketchPoint,a.startSketchPoint); ax=l.addByTwoPoints(w(0,pts[0][1]),w(0,pts[0][1]+10)); ax.isConstruction=True; sk.isComputeDeferred=False
        ri=c.features.revolveFeatures.createInput(sk.profiles.item(0),ax,adsk.fusion.FeatureOperations.NewBodyFeatureOperation); ri.setAngleExtent(False,VI(2*math.pi)); f=c.features.revolveFeatures.add(ri); sk.isVisible=False
        s.body=f.bodies.item(0); s.body.name=c.name; return s
    # --- multi-body helpers (all tools are consumed) ---
    def tool(s,ax,shapes,a0,a1):
        keep=s.body; s.ext(ax,shapes,a0,a1,NEW); b=s.body; s.body=keep; return b
    def bool(s,tgt,tl,op):
        o=adsk.fusion.FeatureOperations; oc=adsk.core.ObjectCollection.create(); oc.add(tl)
        ci=s.c.features.combineFeatures.createInput(tgt,oc); ci.operation={'cut':o.CutFeatureOperation,'join':o.JoinFeatureOperation,'and':o.IntersectFeatureOperation}[op]
        s.c.features.combineFeatures.add(ci); return max(s.c.bRepBodies,key=lambda b:b.volume) if tgt is None else tgt
    def round_(s,b,rad,sel):
        ec=adsk.core.ObjectCollection.create()
        for e in b.edges:
            if sel(e): ec.add(e)
        fi=s.c.features.filletFeatures.createInput(); fi.addConstantRadiusEdgeSet(ec,VI(rad/10),True); s.c.features.filletFeatures.add(fi); return b
    def drum(s,off):
        # helmet volume: cylinder about y, both ends rounded; off = offset from the outer skin
        b=s.tool('v',[('c',HU,HZ,HR+off)],-(HW+off),HW+off)
        return s.round_(b,HF+off,lambda e:e.geometry.curveType==adsk.core.Curve3DTypes.Circle3DCurveType)
    def prism(s,g,u0=HU+6,u1=HU+HR+12):
        # visor outline (rounded rectangle seen from the front), grown by g
        b=s.tool('u',[rect((-56-g,56+g),(HZ-29-g,HZ+35+g))],u0,u1)
        return s.round_(b,24+g,lambda e:e.geometry.curveType==adsk.core.Curve3DTypes.Line3DCurveType and abs(e.length*10-(u1-u0))<1e-3)
def rect(p,q): return ('p',[(p[0],q[0]),(p[1],q[0]),(p[1],q[1]),(p[0],q[1])])
def poly(*pts): return ('p',list(pts))
def ring(n,r,a=0,p=0,q=0): return [(p+r*math.cos(math.radians(a+360/n*i)),q+r*math.sin(math.radians(a+360/n*i))) for i in range(n)]
def j4310(link,name,ax,p,q,rear,d,k=1):
    """DM-J4310-2EC V1.1 (D57x46, 300 g). RS00 shares the same bolt patterns, 6 mm longer."""
    m=Part(link,name,MO,k); f=rear+d*45
    m.cyl(ax,p,q,28.5,rear,f); m.cyl(ax,p,q,17.5,f,f+d,JOIN)
    m.holes(ax,ring(6,25,30,p,q),2.5,f,f-d*5); m.holes(ax,ring(6,13.5,0,p,q),2.5,f+d,f-d*4)
    m.holes(ax,ring(4,19,45,p,q),2.5,rear,rear+d*4); m.c.attributes.add('hum','kg','0.300'); return m
def j3507(link,name,ax,p,q,rear,d,k=1):
    m=Part(link,name,MO,k); f=rear+d*36.9
    m.cyl(ax,p,q,23,rear,f); m.cyl(ax,p,q,15,f,f+d,JOIN)
    m.holes(ax,ring(4,20.5,45,p,q),2.5,f,f-d*5); m.holes(ax,ring(6,12,30,p,q),2.5,f+d,f-d*4)
    m.c.attributes.add('hum','kg','0.150'); return m
def sector(a0,a1,r0,r1,p=0,q=0,n=12):
    A=[math.radians(a0+(a1-a0)*i/n) for i in range(n+1)]; return poly(*[(p+r1*math.cos(a),q+r1*math.sin(a)) for a in A],*[(p+r0*math.cos(a),q+r0*math.sin(a)) for a in A[::-1]])
def boot_profile(z0,z1,dr=5.4,stretch=1.0,rv=41.,n=3,rho=.7):
    """neck bellows, closed (r,z) outline: hem at z0 (runs in the collar groove), n folds, sleeve through the lock ring, clamping flange below z1. stretch>1 = shape for printing: same wall length, folds pulled apart"""
    ze=z1-5; h=(ze-z0)/(2*n); L=math.hypot(dr,h); h*=stretch; dr=math.sqrt(L*L-h*h); up=2*n*h-(ze-z0); C=[(39.2,z0,.5),(rv+.2,z0,.5)]
    for i in range(1,2*n): C.append((rv+(dr if i%2 else 0),z0+i*h,.3))
    C+=[(39.9,z0+2*n*h,.3),(39.9,z1-.5+up,.3),(52,z1-.5+up,.5)]; P=[C[0]]
    for a,b,c in zip(C,C[1:],C[2:]):                                                                # round every corner of the centre line
        u=[(a[0]-b[0]),(a[1]-b[1])]; v=[(c[0]-b[0]),(c[1]-b[1])]; lu,lv=math.hypot(*u),math.hypot(*v); u=[x/lu for x in u]; v=[x/lv for x in v]; ha=math.acos(max(-1,min(1,u[0]*v[0]+u[1]*v[1])))/2
        t=rho/math.tan(ha); m=[u[0]+v[0],u[1]+v[1]]; lm=math.hypot(*m); o=(b[0]+m[0]/lm*rho/math.sin(ha),b[1]+m[1]/lm*rho/math.sin(ha)); a0=math.atan2(b[1]+u[1]*t-o[1],b[0]+u[0]*t-o[0]); a1=math.atan2(b[1]+v[1]*t-o[1],b[0]+v[0]*t-o[0]); d=(a1-a0+math.pi)%(2*math.pi)-math.pi
        P+=[(o[0]+rho*math.cos(a0+d*i/6),o[1]+rho*math.sin(a0+d*i/6),b[2]) for i in range(7)]
    P.append(C[-1]); A=[];B_=[]
    for i,(r,z,t) in enumerate(P):
        p,q=P[max(0,i-1)],P[min(len(P)-1,i+1)]; x,y=q[0]-p[0],q[1]-p[1]; l=math.hypot(x,y); A.append((r-y/l*t,z+x/l*t)); B_.append((r+y/l*t,z-x/l*t))
    return A+B_[::-1]
def hard_stop(part,ax,p,q,al,lo,hi,t0,t1,cut=False):
    """end stop: a D6 pin fixed at angle al (r 25) on the stator side runs in a free arc of the moving bracket; the joint turns lo..hi deg, +3 deg margin"""
    w0,w1=al-hi-9.9,al-lo+9.9
    if cut: part.ext(ax,[sector(w0,w1,21.7,30,p,q,24)],t0,t1,CUT)                        # only needed where the bracket is larger than r 21.7
    for a,b in((w0-13,w0),(w1,w1+13)): part.ext(ax,[sector(a,b,17,29.5,p,q)],t0,t1,JOIN)
def stop_pin(link,name,ax,p,q,al,t0,t1,k):
    t=Part(link,name,ST,k); a=math.radians(al); t.cyl(ax,p+25*math.cos(a),q+25*math.sin(a),3,t0,t1); return t
class Dummy:
    def __getattr__(s,n): return Dummy()
    def __call__(s,*a,**k): return Dummy()
    def __iter__(s): return iter(())
ONLY=''                                                       # regex; '' = every part
RealPart=Part
def Part(link,name,*a,**k):
    import re
    return RealPart(link,name,*a,**k) if not ONLY or re.search(ONLY,name) else Dummy()
def build(root):
    def link(n):
        o=root.occurrences.addNewComponent(adsk.core.Matrix3D.create()); o.component.name=n; return o.component
    # ---------------- waist, fixed to the pelvis ----------------
    W=link('waist_base_link')
    b=Part(W,'waist_base_6061',AL); b.cyl('z',0,0,46,97.5,S)
    ft=[(x-CX,y-CY) for x,y in FOOT]
    b.ext('z',[poly(*[(ft[0][0],ft[0][1]+7),(10,44),(10,-44),(ft[1][0],ft[1][1]-7)])],97.5,S,JOIN)
    for p in ft: b.cyl('z',p[0],p[1],8 if p[0]>0 else 7,89.9,S,JOIN)
    b.cyl('z',0,0,29,89,S+1,CUT)
    b.holes('z',ft,3.3,89.9,102.5)
    b.holes('z',ring(6,34),3.4,96,S+1)
    hs=[(42*math.cos(math.radians(a)),42*math.sin(math.radians(a))) for a in (0,68,112,180,248,292)]
    b.holes('z',hs,3.4,96,S+1); b.holes('z',ring(6,34),6.2,96,100.5); b.holes('z',hs,5.8,96,100.5)     # screw heads sunk into the underside
    b.box((-8,8),(-50,50),(97,101.5),CUT)   # cable exit, keeps a 4 mm bridge
    m=Part(W,'DM-J6006-2EC_waist_yaw',MO); m.cyl('z',0,0,28.5,95,S); m.cyl('z',0,0,38,S,130,JOIN); m.cyl('z',0,0,20.5,130,131,JOIN); m.cyl('z',0,0,14,131,131.5,JOIN)
    m.holes('z',ring(6,34),2.5,S,S+3.5); m.holes('z',ring(6,10),2.5,126.5,131.5); m.c.attributes.add('hum','kg','0.335')
    h=Part(W,'waist_housing_6061',AL); h.cyl('z',0,0,46,S,146); h.cyl('z',0,0,40,146,158.5,JOIN); h.cyl('z',0,0,38.6,S,144.5,CUT); h.cyl('z',0,0,30.5,144,151,CUT); h.cyl('z',0,0,33,150.5,159,CUT)
    h.box((-60,60),(-11,11),(111,126),CUT); h.box((-11,11),(-60,60),(111,126),CUT)                     # motor plug access, 4 sides
    for a in(180,0): h.ext('z',[sector(a-36,a+36,34,60)],132.5,144.5,CUT)                                  # cable chamber windows, rear and front
    for a in (75,-75):
        c,s_=math.cos(math.radians(a)),math.sin(math.radians(a)); t=(-s_,c)
        q=[(39*c-4*t[0],39*s_-4*t[1]),(54*c-4*t[0],54*s_-4*t[1]),(54*c+4*t[0],54*s_+4*t[1]),(39*c+4*t[0],39*s_+4*t[1])]
        h.ext('z',[poly(*q)],146,158,JOIN)
    h.holes('z',hs,2.5,S,S+5.5); h.holes('z',ring(6,36.5,30),2.05,158.5,151)
    r=Part(W,'bearing_RA5008_crossed_roller_50x66x8',ST); r.cyl('z',0,0,33,150.5,158.5); r.cyl('z',0,0,25,150,159,CUT); r.c.attributes.add('hum','kg','0.080')
    q=Part(W,'bearing_retainer_6061',AL); q.cyl('z',0,0,40,158.5,160.5); q.cyl('z',0,0,30.5,158,161,CUT); q.holes('z',ring(6,36.5,30),2.7,158,161)
    # ---------------- torso ----------------
    T=link('torso_link')
    OW=(CX,CY,0.)                                             # torso parts written in world z
    b=Part(T,'waist_hub_6061',AL,1,OW); b.cyl('z',0,0,25,131.5,158.4); b.cyl('z',0,0,27.5,147.5,150.5,JOIN); b.cyl('z',0,0,18,136,159,CUT); b.holes('z',ring(6,10),3.4,131,137)
    for a in(0,120,240): b.ext('z',[sector(a-35,a+35,14,29)],136.5,146.5,CUT)                          # cable leaves the bore here
    b.holes('z',ring(6,21.5),2.5,158.4,149)
    b=Part(T,'waist_flange_6061',AL,1,OW); b.cyl('z',0,0,42,161.5,165.5); b.cyl('z',0,0,28,158.5,161.5,JOIN); b.box((38,54),(-6,6),(161.5,165.5),JOIN); b.box((49,54),(-6,6),(149,165.5),JOIN)
    b.cyl('z',0,0,18,158,166,CUT); b.holes('z',ring(6,21.5),3.4,158,166); b.holes('z',ring(6,21.5),6.2,162.3,166); b.holes('z',ring(6,36,30),2.5,161,166)
    b=Part(T,'torso_bottom_plate_CF4',CF); b.box((-36,36),(-70,70),(147.5,151.5)); b.cyl('z',0,0,25,147,152,CUT); b.holes('z',ring(6,36,30),3.4,147,152)
    b.holes('z',[(u,v) for u in(-30,30) for v in(-66,66)],3.4,147,152); b.ext('z',[rect((-24,24),(32,58)),rect((-24,24),(-58,-32))],147,152,CUT)
    b=Part(T,'torso_top_plate_CF4',CF); b.box((-36,36),(-70,70),(264,268)); b.cyl('z',0,0,16,263,269,CUT); b.holes('z',ring(4,20.5,45)+ring(4,34.5,45),3.4,263,269)
    b.holes('z',[(u,v) for u in(-31,31) for v in(-66,66)],3.4,263,269); b.ext('z',[rect((-26,26),(34,56)),rect((-26,26),(-56,-34))],263,269,CUT)
    b.ext('z',[rect((-14,14),(25,36)),rect((-15,-5),(-36,-25))],263,269,CUT)                              # neck cables come up inside the bellows
    for k,sd in ((1,'L'),(-1,'R')):
        b=Part(T,'side_plate_CF4_'+sd,CF,k); b.box((-36,36),(70,74),(147.5,268)); b.cyl('v',0,ZS,18.5,69,75,CUT)
        b.holes('v',ring(6,25,30,0,ZS),3.4,69,75); b.ext('v',[rect((-24,24),(163,197))],69,75,CUT)
        b.holes('v',[(25*math.cos(math.radians(55)),ZS+25*math.sin(math.radians(55)))],6,69,75)
        b.holes('v',[(-16,155.5),(16,155.5),(-22,260.5),(22,260.5),(-31,180),(31,180),(-32.5,250),(32.5,250)],3.4,69,75)
        b=Part(T,'corner_rail_bottom_'+sd,AL,k); b.box((-36,36),(62,70),(151.5,159.5)); b.holes('v',[(-16,155.5),(16,155.5)],2.5,70,62); b.holes('z',[(-30,66),(30,66),(-8,66),(8,66)],2.5,151.5,159.5); b.holes('u',[(66,156.3)],2.5,36,27)
        for g,gn in((1,'F'),(-1,'B')):
            b=Part(T,'corner_block_top_%s%s'%(sd,gn),AL,k); b.box(tuple(sorted((g*17,g*36))),(62,70),(256,264)); b.holes('v',[(g*22,260.5)],2.5,70,62); b.holes('z',[(g*31,66)],2.5,256,264); g>0 and b.holes('u',[(66,260)],2.5,36,29)
        j4310(T,'DM-J4310-2EC_shoulder_pitch_'+sd,'v',0,ZS,25,1,k)
    j3507(T,'DM-J3507-2EC_neck_yaw','z',0,0,227.1,1)
    c=Part(T,'chest_cover_print',PR,1,OW); c.ext('v',[poly((36,165.5),(82,165.5),(86,169.5),(86,293.5),(70,300),(36,300))],-74,74)
    for g in(1,-1): c.ext('z',[poly((50,g*74),(86.2,g*64),(92,g*64),(92,g*76),(50,g*76))],160,305,CUT)
    c.fillet(4,lambda e:(min(e.boundingBox.minPoint.x,e.boundingBox.maxPoint.x)*10-CX)>49)
    b=c.body; inn=c.tool('v',[poly((30,168),(81.2,168),(83.5,170.3),(83.5,292.2),(69.4,297.6),(30,297.6))],-71.6,71.6)
    for g in(1,-1): c.bool(inn,c.tool('z',[poly((50,g*71.6),(84,g*62.2),(92,g*62.2),(92,g*76),(50,g*76))],160,305),'cut')
    c.bool(b,inn,'cut'); c.body=b
    for v in((62,70),(-70,-62)):
        for z in((193,203),(277,287)):
            c.ext('z',[rect((27.5 if z[0]<220 else 29.5,39),(v[0]+(.2 if v[0]<0 else 0),v[1]-(.2 if v[1]>0 else 0))),rect((36.5,39),(62,73) if v[0]>0 else (-73,-62))],z[0],z[1],JOIN)
        c.holes('v',[(31,198),(32.5,282)],2.5,*((70,61.5) if v[0]>0 else (-70,-61.5)))
    c.ext('u',[rect((-40,40),(182+i*6,185+i*6)) for i in range(5)],70,95,CUT); c.ext('u',[('c',0,258,11)],80,90,CUT)
    c.ext('v',[rect((44,58),(214+i*8,218+i*8)) for i in range(6)],-60,-78,CUT)
    w=c.tool('v',[rect((41,66),(178.5,286))],58,80); c.round_(w,5,lambda e:abs(e.length*10-22)<1e-3); c.bool(c.body,w,'cut')       # S100 port window, robot left
    q=Part(T,'chest_badge_ring','accent',1,OW); q.cyl('u',0,258,10.9,83.6,87.4); q.cyl('u',0,258,8.4,83,88,CUT)
    q=Part(T,'chest_badge_lamp','light',1,OW); q.cyl('u',0,258,8.3,83.6,86.8)
    # main computer: bare RDK S100 on its four corner holes (112.4 x 112.4, M3), 14 mm bosses; ports to the robot's left. 4 screws at the ears release the whole module
    SV,SZ,SU=-2.,231.7,46.8; sh=[(SV+a*56.2,SZ+b_*56.2) for a in(1,-1) for b_ in(1,-1)]                       # board x -> +z, board y -> -y
    b=Part(T,'RDK_S100_envelope_120x120','camera',1,OW); b.ext('u',[rect((SV-60,SV+60),(SZ-60,SZ+60))],SU,SU+1.5); b.holes('u',sh,3.4,SU-1,SU+3)
    b.ext('u',[rect((SV-50,SV+58),(SZ-50,SZ+50))],SU+1.5,SU+8,JOIN); b.ext('u',[rect((SV-50,SV+50),(SZ-50,SZ+50))],SU-8,SU,JOIN)
    b.ext('u',[rect((-62,31),(183.7,264.7))],SU+1.5,SU+30.5,JOIN); b.ext('u',[rect((41,59.5),(180,285))],SU+1.5,SU+17,JOIN); b.c.attributes.add('hum','kg','0.500')
    m=Part(T,'S100_mount_print','print_dark',1,OW); m.box((28.8,32.8),(-61.8,61.8),(170,296)); m.ext('u',[rect((-48,-6),(182,197)),rect((6,44),(182,197)),rect((-48,-6),(240,282)),rect((6,44),(240,282))],28,34,CUT)
    for v,z in sh: m.cyl('u',v,z,3.6,32,SU,JOIN)
    m.holes('u',sh,2.5,30,SU+1)
    m.ext('u',[rect((v-7,v+7),(z-1.7,z+1.7)) for v in(-50,-14,14,50) for z in(206,229)],28,34,CUT)                   # slots for the two DC/DC converters
    for g in(1,-1):
        sp=lambda a,b_: tuple(sorted((g*a,g*b_)))
        m.box((31,39.3),sp(60.3,61.8),(170,296),JOIN)
        for z,h_ in(((171,177.3),174.3),((288.5,295.5),292)): m.box((36.3,39.3),sp(60.3,69.5),z,JOIN); m.holes('u',[(g*66,h_)],3.4,36,40)
    engrave(T,c)
    backpack(T)
    b=Part(T,'electronics_tray_print',PR,1,OW); b.box((-34,28),(-69.6,69.6),(177.5,180)); b.ext('z',[rect((-20,22),(35,56)),rect((-20,22),(-56,-35)),rect((-4,14),(18,36))],177,181,CUT)      # trunk / arm cable slots beside the OR-ing board; notch: the trunk bends down into the waist bore
    b.holes('z',[(u,v) for u in(-8,8) for v in(-66,66)],3.4,177,181); b.ext('z',[rect((u-5,u+5),(v-1.7,v+1.7)) for u in(-11,21) for v in(-25,25)],177,181,CUT)               # 4x M3 into the bottom rails; slots for the OR-ing board
    # ---------------- arms ----------------
    for k,sd in((1,'L'),(-1,'R')):
        A=link('%s_shoulder_pitch_link'%sd)
        b=Part(A,'S1_pitch_bracket_6061_'+sd,AL,k); b.ext('v',[rect((-28,20),(ZS-20,ZS+20))],76,81); b.cyl('v',0,ZS,16.5,71,76,JOIN)
        b.ext('u',[poly((76,ZS-20),(76,ZS+20),(VA,ZS+24),(VA+18,ZS+18),(VA+24,ZS),(VA+18,ZS-18),(VA,ZS-24))],-28,-23,JOIN)
        for z in((ZS+16,ZS+20),(ZS-20,ZS-16)): b.ext('z',[poly((-23,81),(12,81),(-23,87.5))],z[0],z[1],JOIN)
        b.holes('v',ring(6,13.5,0,0,ZS),3.4,70,82); b.holes('v',ring(6,13.5,0,0,ZS),6.2,77.5,81); b.holes('u',ring(4,19,45,VA,ZS),3.4,-29,-22); b.cyl('u',VA,ZS,11,-29,-22,CUT); b.cyl('v',0,ZS,6,70,82,CUT)
        hard_stop(b,'v',0,ZS,55,-60,170,76,81,True); stop_pin(T,'stop_pin_shoulder_pitch_'+sd,'v',0,ZS,55,70.2,80.6,k)
        j4310(A,'DM-J4310-2EC_shoulder_roll_'+sd,'u',VA,ZS,-23,1,k); stop_pin(A,'stop_pin_shoulder_roll_'+sd,'u',VA,ZS,150,22.1,27.6,k)
        A=link('%s_shoulder_roll_link'%sd)
        b=Part(A,'S2_roll_bracket_6061_'+sd,AL,k); zb=ZS-37
        b.ext('u',[poly((VA-20,zb),(VA-20,ZS+8),(VA-10,ZS+19),(VA+10,ZS+19),(VA+20,ZS+8),(VA+20,zb))],23,28); b.box((-24,28),(VA-22,VA+22),(zb,zb+5),JOIN)
        for v in((VA-20,VA-16),(VA+16,VA+20)): b.ext('v',[poly((23,zb+5),(-8,zb+5),(23,ZS-24.5))],v[0],v[1],JOIN)
        b.holes('u',ring(6,13.5,0,VA,ZS),3.4,22,29); b.cyl('u',VA,ZS,6,22,29,CUT); b.holes('z',ring(4,19,45,0,VA),3.4,zb-1,zb+6); b.cyl('z',0,VA,11,zb-1,zb+6,CUT)
        hard_stop(b,'u',VA,ZS,150,0,130,23,28); j4310(A,'DM-J4310-2EC_shoulder_yaw_'+sd,'z',0,VA,zb,-1,k); stop_pin(A,'stop_pin_shoulder_yaw_'+sd,'z',0,VA,90,zb-45.1,zb-50.6,k)
        A=link('%s_upper_arm_link'%sd); ze=ZS-LU; zt=ZS-83
        b=Part(A,'S3_elbow_bracket_6061_'+sd,AL,k); b.cyl('z',0,VA,20,zt-5,zt); b.box((-20,20),(VA-28,VA),(zt-5,zt),JOIN)
        b.ext('v',[poly((-20,zt),(20,zt),(24,ze),(18,ze-18),(0,ze-24),(-18,ze-18),(-24,ze))],VA-28,VA-23,JOIN)
        for u in((-20,-16),(16,20)): b.ext('u',[poly((VA-23,zt-5),(VA+8,zt-5),(VA-23,ze+25))],u[0],u[1],JOIN)
        b.holes('z',ring(6,13.5,0,0,VA),3.4,zt-6,zt+1); b.holes('v',ring(4,19,45,0,ze),3.4,VA-29,VA-22); b.cyl('v',0,ze,11,VA-29,VA-22,CUT); b.cyl('z',0,VA,6,zt-6,zt+1,CUT)
        hard_stop(b,'z',0,VA,90,-90,90,zt-5,zt); j4310(A,'DM-J4310-2EC_elbow_'+sd,'v',0,ze,VA-23,1,k); stop_pin(A,'stop_pin_elbow_'+sd,'v',0,ze,150,VA+22.1,VA+26.9,k)
        A=link('%s_forearm_link'%sd)
        gv=VA-1.5; E=lambda e:ze-e                             # gripper axis; e = distance below the elbow axis
        b=Part(A,'S4_forearm_plate_CF4_'+sd,CF,k); b.cyl('v',0,ze,19,VA+23,VA+27); b.ext('v',[poly((-18,ze),(18,ze),(18,E(36)),(24,E(58)),(24,E(86.5)),(-24,E(86.5)),(-24,E(58)),(-18,E(36)))],VA+23,VA+27,JOIN)
        b.holes('v',ring(6,13.5,0,0,ze),3.4,VA+22,VA+28); b.cyl('v',0,ze,6,VA+22,VA+28,CUT); gh=[(u,E(e)) for u in(-20,20) for e in(65,78)]; b.holes('v',gh,3.4,VA+22,VA+28); b.ext('v',[rect((-10,10),(E(74),E(44)))],VA+22,VA+28,CUT)
        hard_stop(b,'v',0,ze,150,0,105,VA+23,VA+27)
        j3507(A,'DM-J3507-2EC_gripper_'+sd,'z',0,gv,E(46),-1,k)
        b=Part(A,'gripper_plate_6061_'+sd,AL,k); b.ext('z',[rect((-31,31),(gv-26,VA+22.8))],E(86.9),E(82.9)); b.cyl('z',0,gv,16,E(88),E(82),CUT)
        for g in(1,-1): b.box(tuple(sorted((g*17,g*23.5))),(VA+16.8,VA+22.8),(E(83),E(60)),JOIN)
        b.holes('v',gh,2.5,VA+22.9,VA+16); b.holes('z',ring(4,20.5,45,0,gv),3.4,E(88),E(82)); b.holes('z',[(u,gv+8) for u in(-26.5,26.5)],2.5,E(88),E(82)); b.holes('z',[(u,gv-8) for u in(-26.5,26.5)],3.4,E(88),E(82))
        p=Part(A,'forearm_gauntlet_print_'+sd,PR,k); p.cyl('z',0,gv,27.8,E(82.7),E(40)); p.cyl('z',0,gv,25.8,E(83),E(32),CUT); p.box((-40,40),(VA+22.7,VA+40),(E(84),E(30)),CUT)
        p.box((-32,-12),(gv-9,gv+9),(E(59),E(42)),CUT); p.ext('u',[rect((gv-14,gv+10),(E(77-i*6),E(74-i*6))) for i in range(2)],15,35,CUT)
        p.box((-24.5,-16.5),(VA+15.5,VA+22.6),(E(82.7),E(59.5)),CUT); p.box((16.5,24.5),(VA+15.5,VA+22.6),(E(82.7),E(59.5)),CUT)
        for u in(-26.5,26.5): p.cyl('z',u,gv-8,3.7,E(82.7),E(71),JOIN)                    # M3x20 from the palm side
        p.holes('z',[(u,gv-8) for u in(-26.5,26.5)],2.5,E(83),E(72))
        q=Part(A,'forearm_band_'+sd,'accent',k); q.cyl('z',0,gv,28.7,E(63.5),E(60)); q.cyl('z',0,gv,27.85,E(65),E(59),CUT); q.box((-40,40),(VA+15.4,VA+40),(E(65),E(59)),CUT)
        p=Part(A,'gripper_palm_print_'+sd,PR,k); p.ext('z',[poly((-37,gv-20),(-29,gv-28.5),(29,gv-28.5),(37,gv-20),(37,gv+20),(29,gv+28.5),(-29,gv+28.5),(-37,gv+20))],E(99.5),E(87)); p.fillet(2.5,lambda e:abs(e.boundingBox.minPoint.z-e.boundingBox.maxPoint.z)<1e-5 and e.boundingBox.minPoint.z*10<E(99)+DZ+DW)
        p.cyl('z',0,gv,20.6,E(96.6),E(86),CUT)
        for g in(1,-1):
            sp=lambda a,b_: tuple(sorted((gv+g*a,gv+g*b_))); p.box((-35,35),sp(16,26.4),(E(96.2),E(86)),CUT); p.box(tuple(sorted((g*2,g*36))),sp(18.5,26.4),(E(100),E(95)),CUT)
        ph=[(u,gv+v) for u in(-26.5,26.5) for v in(-8,8)]; p.holes('z',ph,3.4,E(100),E(86)); p.holes('z',ph,6.2,E(100),E(96))
        # pinion m1 z36 on the motor output; two racks run left and right of it, so both jaws always move symmetrically
        g_=Part(A,'gripper_pinion_m1z36_'+sd,'al',k); T_=[]
        for i in range(36):
            for da,rr in((-3.1,16.75),(-1.5,19),(1.5,19),(3.1,16.75)): a=math.radians(10*i+da); T_.append((rr*math.cos(a),gv+rr*math.sin(a)))
        g_.cyl('z',0,gv,15.2,E(87.6),E(83.95)); g_.ext('z',[poly(*T_)],E(95.4),E(87.6),JOIN); g_.holes('z',ring(6,12,30,0,gv),3.4,E(96),E(83)); g_.holes('z',ring(6,12,30,0,gv),6,E(96),E(88)); g_.cyl('z',0,gv,5,E(96),E(83),CUT)
        for nm,g in(('a',1),('b',-1)):
            F=link('%s_finger_%s_link'%(sd,nm)); U=lambda a,b_: tuple(sorted((g*a,g*b_))); VV=lambda a,b_: tuple(sorted((gv+g*a,gv+g*b_)))
            R_=[]; 
            for i in range(-9,3): c0=(i+.5)*math.pi; R_+= [(c0-1.2,19.25),(c0-.42,17.05),(c0+.42,17.05),(c0+1.2,19.25)]
            t=Part(F,'gripper_rack_m1_%s_%s'%(nm,sd),'pom',k); t.ext('z',[poly(*[(g*u,gv+g*v) for u,v in [(-30,25.9),(-30,19.25)]+R_+[(10.5,19.25),(10.5,25.9)]])],E(95.4),E(88)); t.box(U(2.8,10.2),VV(19.3,25.9),(E(103),E(95.4)),JOIN); t.holes('z',[(g*6.5,gv+g*22.6)],2.5,E(104),E(92.5))
            t=Part(F,'gripper_finger_%s_%s'%(nm,sd),'print_dark',k); t.box(U(2.5,11.5),VV(-11,26.2),(E(107),E(101))); t.box(U(2.5,11.5),VV(16.5,26.2),(E(109),E(106)),JOIN)
            t.box(U(2.7,10.3),VV(19.2,27),(E(103.1),E(100)),CUT); t.holes('z',[(g*6.5,gv+g*22.6)],3.4,E(110),E(102)); t.holes('z',[(g*6.5,gv+g*22.6)],5.8,E(110),E(107))
            t.ext('v',[poly((g*2.5,E(107)),(g*11.5,E(107)),(g*10.5,E(126)),(g*6.5,E(150)),(g*2.5,E(150)))],gv-11,gv+11,JOIN); t.ext('v',[poly((g*4.5,E(112)),(g*9.3,E(112)),(g*8.6,E(125)),(g*4.5,E(125)))],gv-12,gv+12,CUT)
            t=Part(F,'gripper_pad_tpu_%s_%s'%(nm,sd),TP,k); t.box(U(.15,2.5),VV(-10,10),(E(149),E(108))); t.ext('v',[poly((g*.1,E(113+i*6-.9)),(g*1.1,E(113+i*6)),(g*.1,E(113+i*6+.9))) for i in range(6)],gv-11,gv+11,CUT)
    # ---------------- head ----------------
    N=link('neck_yaw_link')
    b=Part(N,'N1_neck_bracket_6061',AL); b.cyl('z',0,0,14.5,265,270); b.box((-20,20),(-16,22.5),(270,274),JOIN); b.ext('v',[poly((-20,270),(20,270),(20,ZN+14),(14,ZN+21),(-14,ZN+21),(-20,ZN+14))],18.5,22.5,JOIN); b.box((18,30),(0,6),(270,274),JOIN); b.box((-30,-18),(0,6),(270,274),JOIN)
    b.cyl('v',0,ZN,16,18,23,CUT); b.holes('v',ring(4,20.5,45,0,ZN),3.4,18,23); b.holes('z',ring(6,12,30),3.4,264,275); b.holes('z',ring(6,12,30),6,270.5,274)
    j3507(N,'DM-J3507-2EC_neck_pitch','v',0,ZN,18.5-36.9,1)
    H=link('head_link')
    ZH=ZN+29; hp=[(-10,-22),(-10,22),(8,-22),(8,22)]
    b=Part(H,'H1_head_bracket_6061',AL); b.cyl('v',0,ZN,14.5,19.5,24.5); b.ext('v',[poly((-16,ZN-15),(16,ZN-15),(16,ZH+3),(-16,ZH+3))],24.5,27.5,JOIN); b.box((-16,14),(-28,27.5),(ZH,ZH+3),JOIN)
    b.holes('v',ring(6,12,30,0,ZN),3.4,19,28); b.cyl('v',0,ZN,5,19,28,CUT); b.holes('z',hp,3.4,ZH-1,ZH+4)
    # inner skeleton: carries camera, RDK X5 tray and both helmet halves
    f=Part(H,'head_frame_print',PR+'_dark'); f.box((-27.5,14),(-62,62),(ZH+3,ZH+7)); f.holes('z',hp,3.4,ZH+2,ZH+8); f.ext('z',[rect((-22,8),(31,46)),rect((-22,8),(-46,-31))],ZH+2,ZH+8,CUT)
    f.box((-27.5,-25),(-45,45),(HZ-28.5,ZH+7),JOIN); f.ext('u',[rect((-34,14),(HZ-20,ZH-6)),rect((24,36),(HZ-20,ZH-6))],-28,-24.5,CUT)
    f.ext('u',[rect((-45,-33),(ZH+6,HZ+28.5)),rect((13,25),(ZH+6,HZ+28.5))],-27.5,-25,JOIN); xh=[(v,HZ+z) for v in(-39,19) for z in(-24.5,24.5)]      # RDK X5: 58 x 49 hole pattern, M2x10 into D1.6
    for v,z in xh: f.cyl('u',v,z,3.2,-32.5,-26,JOIN)
    f.holes('u',xh,1.6,-33,-25.6)
    eh=[(HU+su*7.5,HZ+sz*8.5) for su in(1,-1) for sz in(1,-1)]
    for g in(1,-1):
        sp=lambda a,b_: tuple(sorted((g*a,g*b_)))
        f.box((HU-13,HU+13),sp(58,68.2),(HZ-12,ZH+7),JOIN); f.box((HU+5,HU+13),sp(49.5,60),(CZ-5.5,CZ+5.5),JOIN); f.box((HU+5,46),sp(49.5,57),(CZ-5.5,CZ+5.5),JOIN)
        f.holes('v',eh,2.5,g*68.2,g*59); f.holes('u',[(g*53,CZ)],2.1,46,36)
    c=Part(H,'stereo_camera_RDK_GS130WI','camera'); c.box((46,58),(-50,50),(CZ-14.5,CZ+14.5)); c.fillet(3,lambda e:abs(e.length-1.2)<1e-3)
    c.box((46,50),(-56.5,56.5),(CZ-4,CZ+4),JOIN); c.holes('u',[(-53,CZ),(53,CZ)],2.7,45,51); c.c.attributes.add('hum','kg','0.060')
    for g,n in((1,'L'),(-1,'R')):
        b=Part(H,'camera_lens_'+n,'lens'); b.cyl('u',g*35,CZ,7.25,58.05,61.4); b.cyl('u',g*35,CZ,4.5,61.4,62.45,JOIN); b.c.attributes.add('hum','kg','0.001')
    x=Part(H,'RDK_X5_envelope_85x56','pcb'); x.box((-34.1,-32.5),(-42.5,42.5),(HZ-28,HZ+28)); x.holes('u',xh,2.5,-35,-32); x.box((-50.3,-34.1),(24,45.7),(HZ-27,HZ+27),JOIN); x.box((-44.7,-34.1),(-34,24),(HZ-20,HZ+27),JOIN); x.box((-32.6,-29.5),(-34,14),(HZ-19,HZ+19),JOIN); x.c.attributes.add('hum','kg','0.100')
    ZC=HZ-38                                               # helmet base plane
    def half(name,front):
        p=Part(H,name,PR); b=p.drum(0)
        inn=p.drum(-HT); lo=p.tool('z',[rect((-95,95),(-95,95))],ZC-60,ZC+2); p.bool(inn,lo,'cut'); p.bool(b,inn,'cut')
        if front:
            rim=p.drum(2.0); p.bool(rim,p.drum(-HT),'cut'); p.bool(rim,p.prism(5),'and'); p.bool(b,rim,'join'); p.bool(b,p.prism(.25),'cut')
        p.bool(b,p.tool('z',[rect((-95,95),(-95,95))],ZC-60,ZC),'cut')
        p.bool(b,p.tool('z',[rect((-95,HU+.2),(-95,95)) if front else rect((HU-.2,95),(-95,95))],ZC-70,ZC+140),'cut')
        p.body=b; p.cyl('z',0,0,38.5,ZC-1,ZC+3,CUT); p.holes('z',lr[:2]+lr[4:],3.4,ZC-1,ZC+3)
        if not front:
            for q_ in lr[2:4]: p.cyl('z',*q_,1.6,ZC-3.7,ZC+1,JOIN)                                # locating pegs, no driver access there
        p.holes('v',eh,3.4,-72,-60); p.holes('v',eh,3.4,72,60); return p
    lr=ring(6,45,30)
    half('helmet_front_print',True)
    p=half('helmet_back_print',False); p.ext('u',[rect((-26,26),(HZ-14+i*7,HZ-11+i*7)) for i in range(5)],-75,-55,CUT)
    v=Part(H,'visor_smoked_PC','visor'); b=v.drum(1.0); v.bool(b,v.drum(-.8),'cut'); v.bool(b,v.prism(0),'and'); v.body=b; v.holes('u',[(-35,CZ),(35,CZ)],25,40,80)
    for g,n in((1,'L'),(-1,'R')):
        e_=Part(H,'eye_ring_'+n,'accent'); b=e_.drum(1.8); e_.bool(b,e_.drum(1.02),'cut'); e_.bool(b,e_.tool('u',[('c',g*35,CZ,15.2)],30,80),'and'); e_.body=b; e_.cyl('u',g*35,CZ,12.5,30,80,CUT)
        d=Part(H,'ear_disc_'+n,PR+'_dark',g); d.cyl('v',HU,HZ,23,70,75); d.fillet(1.5,lambda e:abs(abs(e.pointOnEdge.y*10-CY)-75)<1e-3); d.holes('v',eh,3.4,69,76); d.holes('v',eh,6,72.5,76); d.cyl('v',HU,HZ,17.5,74,76,CUT)
        d.cyl('u',77.3,HZ+25,7,HU-10,HU+16,JOIN); d.cyl('u',77.3,HZ+25,5.6,HU+12,HU+17,CUT)          # EVA lamp pod
        d=Part(H,'ear_accent_'+n,'accent',g); d.cyl('v',HU,HZ,17.2,74.05,75.2); d.cyl('v',HU,HZ,13.6,74,76,CUT)
        d=Part(H,'eva_lamp_'+n,'light',g); d.cyl('u',77.3,HZ+25,5.4,HU+12.05,HU+15); d.c.attributes.add('hum','kg','0.003')
    k=Part(H,'neck_lock_ring',AL); k.cyl('z',0,0,53,ZC-4,ZC-1); k.cyl('z',0,0,40.5,ZC-6,ZC+1,CUT); k.holes('z',lr[:2]+lr[4:],2.5,ZC,ZC-5); k.holes('z',lr[2:4],3.6,ZC+.5,ZC-5.5)
    for i in range(12):
        t=math.radians(15+30*i); q=[(53*math.cos(t+w)*m_,53*math.sin(t+w)*m_) for w,m_ in((-.06,.955),(.06,.955),(.06,1.08),(-.06,1.08))]; k.ext('z',[poly(*q)],ZC-6,ZC+1,CUT)
    # collar: yaw stop, cable openings and the groove in which the bellows hem slides when the head turns
    g_=Part(T,'neck_collar_print','accent'); g_.cyl('z',0,0,40.5,268,272.5); g_.cyl('z',0,0,31.5,267,275,CUT); g_.box((-3,3),(-34,-27),(268,273.5),JOIN); g_.holes('z',ring(4,34.5,45),2.5,268,272.5)
    g_.ext('z',[sector(66,114,29,37.4),sector(-114,-98,29,37.4)],267,274,CUT)
    for u in((35.8,43),(-43,-35.8)): g_.box(u,(-30,30),(267,268.7),CUT)                                                     # clears the chest cover and the backpack frame
    w=g_.tool('z',[('c',0,0,45)],269.7,271.); g_.bool(w,g_.tool('z',[('c',0,0,39)],269,272),'cut'); g_.bool(g_.body,w,'cut')
    b=Part(N,'neck_boot_tpu','soft'); b.rev(boot_profile(270.35,ZC)); b.holes('z',lr,3.6,ZC-2,ZC+1); b.c.attributes.add('hum','kg','0.011')
COL={'pom':(205,208,212),'sztu':(0,53,146),'soft':(150,156,164),'battery':(44,46,50),'cable':(235,120,30),'boot':(232,234,238),'rack':(24,25,27),'accent':(245,120,25),'visor':(12,14,20),'lens':(30,50,110),'light':(255,250,225),'al':(74,78,84),'cf':(30,30,32),'print':(232,234,238),'motor':(28,29,31),'steel':(180,184,190),'tpu':(240,120,40),'pcb':(20,110,70),'camera':(60,62,66),'print_dark':(18,20,26)}
#@LOWER@
def paint(des):
    lib=app.materialLibraries.itemByName('Fusion Appearance Library').appearances.itemByName('Plastic - Matte (White)')
    if lib is None: return 'no base appearance'
    gl=app.materialLibraries.itemByName('Fusion Appearance Library').appearances.itemByName('Plastic - Glossy (White)'); cache={}
    for c in des.allComponents:
        at=c.attributes.itemByName('hum','mat')
        if not at: continue
        m=at.value
        if m not in cache:
            ap=des.appearances.addByCopy(gl if m in('visor','lens','print') else lib,'hum_'+m)
            for p in ap.appearanceProperties:
                if p.objectType==adsk.core.ColorProperty.classType() and not p.isReadOnly: p.value=adsk.core.Color.create(*COL[m],255)
            cache[m]=ap
        for b in c.bRepBodies: b.appearance=cache[m]
    return 'painted'
def run(_context:str):
    # drop earlier unsaved builds made by this script (never a saved document)
    for d in [d for d in app.documents if not d.isSaved]:
        ds=d.products.itemByProductType('DesignProductType')
        if not ds: continue
        if ds.rootComponent.bRepBodies.count==15 and ds.rootComponent.occurrences.count==0: d.close(False); continue      # temporary rack import
        if any(o.component.name=='waist_base_link' for o in ds.rootComponent.occurrences):
            at=ds.rootComponent.attributes.itemByName('hum','timeline')
            if (at and int(at.value)==ds.timeline.count) or (not at and ds.rootComponent.attributes.itemByName('hum','unfinished')): d.close(False)     # untouched, or an aborted run of this script
            else: print('KEPT a document that was edited by hand:',d.name)
    doc=app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    des=adsk.fusion.Design.cast(app.activeProduct); des.designType=adsk.fusion.DesignTypes.ParametricDesignType
    try: des.designIntent=adsk.fusion.DesignIntentTypes.HybridDesignIntentType
    except AttributeError: pass
    des.rootComponent.attributes.add('hum','unfinished','1')
    build(des.rootComponent); lower(des.rootComponent); print(paint(des))
    bad=[(t.entity.parentComponent.name if t.entity else '',t.name,t.errorOrWarningMessage[:40]) for t in des.timeline if t.healthState!=0]
    print('timeline',des.timeline.count,'bad',bad[:8])
    for c in des.allComponents:
        if c.attributes.itemByName('hum','mat'):
            if c.bRepBodies.count!=1 and not c.attributes.itemByName('hum','multi'): print('BODIES',c.name,c.bRepBodies.count)
    app.activeViewport.fit()
    des.rootComponent.attributes.add('hum','timeline',str(des.timeline.count))
