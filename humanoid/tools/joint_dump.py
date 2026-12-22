"""Joint origins, axes (current pose), limits and values of the finished build. Read only."""
import adsk.core,adsk.fusion,json
def run(_c):
    app=adsk.core.Application.get(); des=None
    for d in app.documents:
        ds=d.products.itemByProductType('DesignProductType'); a=ds.rootComponent.attributes.itemByName('hum','timeline') if ds else None
        if a and int(a.value)==ds.timeline.count and ds.rootComponent.asBuiltJoints.count: des=ds
    o=[]
    for j in des.rootComponent.asBuiltJoints:
        m=j.jointMotion; r=dict(name=j.name,type=m.jointType,a=j.occurrenceOne.component.name,b=j.occurrenceTwo.component.name if j.occurrenceTwo else None)
        g=j.geometry
        if g: r['origin']=g.origin.asArray()
        for k,l in(('rotationAxisVector','rotationLimits'),('slideDirectionVector','slideLimits')):
            v=getattr(m,k,None)
            if v: L=getattr(m,l); r['axis']=v.asArray(); r['lim']=[L.minimumValue if L.isMinimumValueEnabled else None,L.maximumValue if L.isMaximumValueEnabled else None]; r['val']=getattr(m,'rotationValue',None) if 'rot' in k else getattr(m,'slideValue',None)
        o.append(r)
    json.dump(o,open('@OUT@','w'),indent=0); print(len(o),'joints')
