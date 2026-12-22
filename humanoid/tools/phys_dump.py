"""Exact B-rep geometry of every solid body in the finished build: volume, centroid, inertia tensor about the centroid at unit density. Zero pose, base_link frame. Read only."""
import adsk.core,adsk.fusion,json
def newest(app):
    L=[]
    for d in app.documents:
        ds=d.products.itemByProductType('DesignProductType'); a=ds.rootComponent.attributes.itemByName('hum','timeline') if ds else None
        if a and int(a.value)==ds.timeline.count and ds.rootComponent.asBuiltJoints.count: L.append(ds)
    if len(L)!=1: raise RuntimeError('expected exactly one finished build, found %d'%len(L))
    return L[0]
def run(_c):
    app=adsk.core.Application.get(); des=adsk.fusion.Design.cast(app.activeProduct) if '@MODE@'=='active' else newest(app); R=[]      # active = fresh build, joints not added yet
    for lo in des.rootComponent.occurrences:
        for o in lo.childOccurrences:
            c=o.component
            for i,b in enumerate(c.bRepBodies):          # native bodies: zero pose whatever the joints show
                p=b.getPhysicalProperties(adsk.fusion.CalculationAccuracy.VeryHighCalculationAccuracy); x,y,z=p.centerOfMass.asArray(); V=p.volume; q=p.density
                ok,xx,yy,zz,xy,yz,xz=p.getXYZMomentsOfInertia()   # tensor components about the origin, kg cm2
                assert ok and b.isSolid,c.name
                I=[xx/q-V*(y*y+z*z),yy/q-V*(x*x+z*z),zz/q-V*(x*x+y*y),xy/q+V*x*y,xz/q+V*x*z,yz/q+V*y*z]
                R.append(dict(link=lo.component.name,part=c.name if i==0 else '%s_%d'%(c.name,i),cm3=V,com_mm=[10*x,10*y,10*z],I_cm5=I))
    json.dump(R,open('@OUT@','w'),indent=0); print(len(R),'bodies')
