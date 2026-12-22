import adsk.core, adsk.fusion
def newest(app):
    """the finished build of this project (untouched since the script ended), whichever tab is in front"""
    L=[]
    for d in app.documents:
        ds=d.products.itemByProductType('DesignProductType'); a=ds.rootComponent.attributes.itemByName('hum','timeline') if ds else None
        if a and int(a.value)==ds.timeline.count and ds.rootComponent.asBuiltJoints.count: L.append((d,ds))
    if len(L)!=1: raise RuntimeError('expected exactly one finished build, found %d'%len(L))
    return L[0]
def run(_c):
    app=adsk.core.Application.get(); d=newest(app)[1]; e=d.exportManager
    print(e.execute(e.createSTEPExportOptions('@D@/humanoid_full.step',d.rootComponent)), e.execute(e.createFusionArchiveExportOptions('@D@/humanoid_full.f3d',d.rootComponent)))
    print(d.rootComponent.occurrences.count,'links',d.rootComponent.asBuiltJoints.count,'joints')
