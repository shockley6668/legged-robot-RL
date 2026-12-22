import sys,json,base64;sys.path.insert(0,'tools')
from fusion_mcp import call
def run(path_or_src,ro=False):
    s=open(path_or_src).read() if path_or_src.endswith('.py') else path_or_src
    r=call("fusion_mcp_execute",{"featureType":"script","object":{"script":s,"readOnly":ro}})
    for c in r.get("result",{}).get("content",[r]): print(c.get("text",str(c))[:6000])
def shot(d,f,w=1100,h=900):
    r=call("fusion_mcp_read",{"queryType":"screenshot","direction":d,"width":w,"height":h,"transparentBackground":False})
    for c in r["result"]["content"]:
        if c.get("type")=="image": open(f,'wb').write(base64.b64decode(c.get("data") or c.get("base64Data")));return
        try: j=json.loads(c["text"]);open(f,'wb').write(base64.b64decode(j["base64Data"]));return
        except Exception: print(c.get("text","")[:300])
if __name__=="__main__":
    run(sys.argv[2],len(sys.argv)>3) if sys.argv[1]=="run" else shot(sys.argv[2],sys.argv[3])
