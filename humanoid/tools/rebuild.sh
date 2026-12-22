# run from humanoid/ with Fusion open and its MCP server on. usage: rebuild.sh [all|upper|lower|<regex>]   regex = rebuild only the parts whose name matches, merged into the existing part set
set -e
W=${1:-all}; S="$PWD/.work"; mkdir -p "$S"
python3 - "$PWD" "$S" "$W" <<'P'
import sys
r,S,W=sys.argv[1:]; a=open(r+'/upper_body/cad/build_upper_body.py').read(); b=open(r+'/upper_body/cad/build_lower_body.py').read().replace('@CAD@',r+'/upper_body/cad'); s=a.replace('#@LOWER@',b)
k="    build(des.rootComponent); lower(des.rootComponent); print(paint(des))"; assert k in s
if W=='upper': s=s.replace(k,"    build(des.rootComponent); print(paint(des))")
if W=='lower': s=s.replace(k,"    des.rootComponent.occurrences.addNewComponent(adsk.core.Matrix3D.create()).component.name='waist_base_link'; lower(des.rootComponent); print(paint(des))")
if W not in('all','upper','lower'): assert s.count("ONLY=''")==1; s=s.replace("ONLY=''",'ONLY='+repr(W))
open(S+'/build.py','w').write(s); open(S+'/exp.py','w').write(open(r+'/upper_body/cad/export_parts.py').read().replace('@OUT@',S+'/parts_new'))
P
python3 tools/fx.py run "$S/build.py" | tee "$S/build.out"; grep -q '"success": true' "$S/build.out" || { echo BUILD FAILED; exit 1; }
rm -rf "$S/parts_new"; python3 tools/fx.py run "$S/exp.py"
python3 - "$S" "$W" <<'P'
import sys,json,os,shutil
S,W=sys.argv[1:]; O='upper_body/meshes/parts'; N=S+'/parts_new'; new=json.load(open(N+'/parts.json')); ln={r['link'] for r in new}; pn={r['part'] for r in new}; partial=W not in('all','upper','lower')
old=[] if W=='all' or not os.path.exists(O+'/parts.json') else [r for r in json.load(open(O+'/parts.json')) if (r['part'] not in pn if partial else r['link'] not in ln)]
os.makedirs(O,exist_ok=True); keep={r['file'] for r in old}
for f in os.listdir(O):
    if f.endswith('.stl') and f not in keep: os.remove(O+'/'+f)
for r in new: shutil.copy(N+'/'+r['file'],O)
json.dump(old+new,open(O+'/parts.json','w'),indent=1); print('parts',len(old),'+',len(new))
P
