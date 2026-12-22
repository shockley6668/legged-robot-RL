"""Minimal client for the Fusion MCP server. usage: fusion_mcp.py METHOD [params.json|-]"""
import json,sys,urllib.request
URL="http://127.0.0.1:27182/mcp"
def rpc(method,params=None,sid=None,notif=False,timeout=2400):
    b={"jsonrpc":"2.0","method":method}
    if params is not None:b["params"]=params
    if not notif:b["id"]=1
    h={"Content-Type":"application/json","Accept":"application/json, text/event-stream"}
    if sid:h["MCP-Session-Id"]=sid
    r=urllib.request.urlopen(urllib.request.Request(URL,json.dumps(b).encode(),h),timeout=timeout)
    t=r.read().decode()
    if t.startswith(("event:","data:")): t=[l[5:] for l in t.splitlines() if l.startswith("data:")][-1]
    return (json.loads(t) if t.strip() else None), r.headers.get("MCP-Session-Id")
def session():
    _,s=rpc("initialize",{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"client","version":"1"}})
    try: rpc("notifications/initialized",sid=s,notif=True)
    except Exception: pass
    return s
def call(name,args): 
    return rpc("tools/call",{"name":name,"arguments":args},session())[0]
if __name__=="__main__":
    p=json.load(sys.stdin if sys.argv[2]=="-" else open(sys.argv[2])) if len(sys.argv)>2 else {}
    print(json.dumps(rpc(sys.argv[1],p,session())[0],ensure_ascii=False,indent=1))
