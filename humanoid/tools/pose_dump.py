"""World transform of every part in the open build, in its current pose (all parts have identity transform at zero pose)."""
import adsk.core,adsk.fusion,json
def run(_c):
    app=adsk.core.Application.get(); des=adsk.fusion.Design.cast(app.activeProduct); o=[]
    for lo in des.rootComponent.occurrences:
        for q in lo.childOccurrences: o.append((lo.component.name,q.component.name,list(q.transform2.asArray())))
    json.dump(o,open('@OUT@','w')); print(len(o),'parts, joints',des.rootComponent.asBuiltJoints.count)
