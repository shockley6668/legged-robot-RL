"""Fusion B-rep interference between the battery racks and everything else in the open design (racks are not watertight as STL)."""
import adsk.core,adsk.fusion
def newest(app):
    """the finished build of this project (untouched since the script ended), whichever tab is in front"""
    L=[]
    for d in app.documents:
        ds=d.products.itemByProductType('DesignProductType'); a=ds.rootComponent.attributes.itemByName('hum','timeline') if ds else None
        if a and int(a.value)==ds.timeline.count and ds.rootComponent.asBuiltJoints.count: L.append((d,ds))
    if len(L)!=1: raise RuntimeError('expected exactly one finished build, found %d'%len(L))
    return L[0]
def run(_c):
    app=adsk.core.Application.get(); des=newest(app)[1]; oc=adsk.core.ObjectCollection.create(); R=[]
    for lo in des.rootComponent.occurrences:
        for o in lo.childOccurrences:
            n=o.component.name
            if any(k in n for k in('rack_A','rack_B','TB48','pack_','backpack','battery_latch','power_oring','dcdc')):
                for b in o.bRepBodies: oc.add(b)
    i=des.createInterferenceInput(oc); i.areCoincidentFacesIncluded=False; r=des.analyzeInterference(i)
    for k in range(r.count):
        x=r.item(k); a,b=x.entityOne,x.entityTwo; v=x.interferenceBody.volume*1000
        if v>.5: bb=x.interferenceBody.boundingBox; R.append((round(v,1),a.parentComponent.name,b.parentComponent.name,[round(q*10,1) for p in(bb.minPoint,bb.maxPoint) for q in p.asArray()]))
    print(oc.count,'bodies'); [print(x) for x in sorted(R,reverse=True)[:25]]
