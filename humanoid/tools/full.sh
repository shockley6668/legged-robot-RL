# complete pipeline, run from humanoid/: Fusion build + export -> URDF -> leg structure + joints in Fusion -> position check of every part
# (no cables are drawn, only holes and slots). PY = python with requirements.txt installed
set -eo pipefail
S="$PWD/.work"; PY="${PY:-python3}"; mkdir -p "$S"
bash tools/rebuild.sh all
(cd upper_body && "$PY" build_robot.py)
"$PY" tools/prep_full.py
python3 tools/fx.py run "$S/asm.py"
sed "s#@OUT@#$S/pose.json#" tools/pose_dump.py > "$S/pose_dump.py"
python3 tools/fx.py run "$S/pose_dump.py" ro
"$PY" tools/pose_cmp.py "$S/pose.json"
sed "s#@D@#$PWD/upper_body/cad#g" upper_body/cad/export_cad.py > "$S/export_cad.py"
python3 tools/fx.py run "$S/export_cad.py"
