# exits 0 once Fusion has been idle (no command dialog, timeline unchanged) for ~40 s; exits 1 after ~25 min
p=""; n=0
for i in $(seq 1 150); do
 s=$(python3 tools/fx.py run "
import adsk.core,adsk.fusion
def run(_c):
    app=adsk.core.Application.get(); ds=adsk.fusion.Design.cast(app.activeProduct); print('ST',app.userInterface.activeCommand,ds.timeline.count if ds else -1)
" ro 2>/dev/null | grep -o 'ST [A-Za-z]* [-0-9]*')
 if [[ "$s" == "ST SelectCommand "* && "$s" == "$p" ]]; then n=$((n+1)); else n=0; fi
 p="$s"; [ $n -ge 4 ] && { echo "idle: $s"; exit 0; }; sleep 10
done; echo "still busy: $p"; exit 1
