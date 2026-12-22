"""Adds the retained pelvis/leg structure (repo STL) to the open design and creates all revolute joints plus the four gripper sliders."""
import adsk.core, adsk.fusion, json, math
D=json.load(open('@JSON@'))
def run(_c):
    app=adsk.core.Application.get(); L=[]
    for d in app.documents:                    # only ever touch the build this pipeline just finished, whichever tab is in front
        ds=d.products.itemByProductType('DesignProductType'); q=ds.rootComponent.attributes.itemByName('hum','timeline') if ds else None
        if q and int(q.value)==ds.timeline.count and not ds.rootComponent.asBuiltJoints.count: L.append(d)
    if len(L)!=1: raise RuntimeError('expected one fresh build, found %d'%len(L))
    L[0].activate(); des=adsk.fusion.Design.cast(app.activeProduct); root=des.rootComponent; at_=root.attributes.itemByName('hum','timeline'); clean=bool(at_ and int(at_.value)==des.timeline.count)
    if not any(o.component.name=='waist_base_link' for o in root.occurrences): raise RuntimeError('open the upper body design first')
    lib=app.materialLibraries.itemByName('Fusion Appearance Library').appearances
    a=des.appearances.addByCopy(lib.itemByName('Plastic - Matte (White)'),'hum_structure')
    for p in a.appearanceProperties:
        if p.objectType==adsk.core.ColorProperty.classType() and not p.isReadOnly: p.value=adsk.core.Color.create(46,48,52,255)
    occ={o.component.name:o for o in root.occurrences}
    for l in D['links']:                       # retained load-bearing pieces and motors, already in base_link coordinates (mm)
        c=occ[l['name']].component.occurrences.addNewComponent(adsk.core.Matrix3D.create()).component; c.name=l['name']+'_structure_mesh'
        c.meshBodies.add(l['file'],adsk.fusion.MeshUnits.MillimeterMeshUnit); b=c.meshBodies.item(0); b.name=c.name; b.appearance=a
    n=0
    for lo in root.occurrences:                # Fusion only locks the first child of a component: lock all of them, or parts stay behind when a joint moves
        oc=lo.component.occurrences            # by index: the iterator skips items while flags are being set
        for c in [oc.item(i) for i in range(oc.count)]:
            if not c.isGroundToParent: c.isGroundToParent=True; n+=1
    print('locked to their link:',n)
    if des.snapshots.hasPendingSnapshot: des.snapshots.add()
    occ['base_link'].isGroundToParent=True
    sk=root.sketches.add(root.xYConstructionPlane); sk.name='joint_origins'; J=root.asBuiltJoints; X=adsk.fusion.JointDirections
    pts={j['name']:sk.sketchPoints.add(adsk.core.Point3D.create(*[v/10 for v in j['origin']])) for j in D['joints']}
    ri=J.createInput(occ['waist_base_link'],occ['base_link'],None); ri.setAsRigidJointMotion(); J.add(ri).name='waist_base_to_pelvis'
    for j in D['joints']:
        i=J.createInput(occ[j['child']],occ[j['parent']],adsk.fusion.JointGeometry.createByPoint(pts[j['name']]))
        k=max(range(3),key=lambda q:abs(j['axis'][q])); sl=j['type']=='prismatic'; (i.setAsSliderJointMotion if sl else i.setAsRevoluteJointMotion)([X.XAxisJointDirection,X.YAxisJointDirection,X.ZAxisJointDirection][k])
        jt=J.add(i); jt.name=j['name']; mo=jt.jointMotion; lo,hi=j['lim']; ax=mo.slideDirectionVector if sl else mo.rotationAxisVector; s=1 if (ax.x,ax.y,ax.z)[k]*j['axis'][k]>0 else -1
        lo,hi=sorted((s*lo,s*hi)); L=mo.slideLimits if sl else mo.rotationLimits; u_=100 if sl else 1; lo*=u_; hi*=u_; L.isMaximumValueEnabled=True; L.maximumValue=hi; L.isMinimumValueEnabled=True; L.minimumValue=lo
        jt.attributes.add('hum','sign',str(s)); jt.isLightBulbOn=False
    sk.isLightBulbOn=False
    for s in 'LR':                             # both jaws move together
        try:
            a,b=J.itemByName(f'J_{s}_finger_a'),J.itemByName(f'J_{s}_finger_b'); mi=root.motionLinks.createInput(a,b); sg=[int(q.attributes.itemByName('hum','sign').value) for q in(a,b)]
            mi.valueOne=adsk.core.ValueInput.createByReal(1.); mi.valueTwo=adsk.core.ValueInput.createByReal(1.); mi.isReversed=sg[0]*sg[1]<0; root.motionLinks.add(mi); print('jaws linked',s)
        except Exception as e_: print('motion link skipped:',str(e_)[:120])
    for j in D['joints']:                      # display pose; every joint can still be dragged inside its limits
        if j['pose']: jt=J.itemByName(j['name']); jt.jointMotion.rotationValue=int(jt.attributes.itemByName('hum','sign').value)*math.radians(j['pose'])
    if des.snapshots.hasPendingSnapshot: des.snapshots.add()
    bad=[(t.name,t.errorOrWarningMessage) for t in des.timeline if t.healthState!=0]
    print('links',len(D['links']),'as-built joints',J.count,'timeline',des.timeline.count,'bad',bad[:4])
    if clean: root.attributes.add('hum','timeline',str(des.timeline.count))
