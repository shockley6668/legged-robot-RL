"""Exports every part as STL (base_link frame) + parts.json with volume, material, link."""
import adsk.core, adsk.fusion, json, os
OUT='@OUT@'
def run(_c):
    app=adsk.core.Application.get(); des=adsk.fusion.Design.cast(app.activeProduct); em=des.exportManager; rows=[]
    os.makedirs(OUT,exist_ok=True)
    for lo in des.rootComponent.occurrences:
        for o in lo.component.occurrences:
            c=o.component; g=lambda n:(c.attributes.itemByName('hum',n).value if c.attributes.itemByName('hum',n) else None)
            for i,b in enumerate(c.bRepBodies):
                n=c.name if i==0 else '%s_%d'%(c.name,i); fn=n+'.stl'
                op=em.createSTLExportOptions(b,os.path.join(OUT,fn)); op.meshRefinement=adsk.fusion.MeshRefinementSettings.MeshRefinementHigh if c.name[:4] in('helm','viso','boot','back') else adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
                op.unitType=adsk.fusion.DistanceUnits.MillimeterDistanceUnits; em.execute(op); bb=b.boundingBox; kg=g('kg')
                rows.append(dict(link=lo.component.name,part=n,mat=g('mat'),kg=kg if i==0 or not kg else '0.0001',cm3=b.volume,file=fn,bbox=[[round(v*10,2) for v in p.asArray()] for p in (bb.minPoint,bb.maxPoint)],bodies=1))
    json.dump(rows,open(os.path.join(OUT,'parts.json'),'w'),indent=1); print(len(rows),'parts')
