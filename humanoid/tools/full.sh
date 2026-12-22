# complete pipeline, run from humanoid/: Fusion build + export -> URDF -> leg structure + joints in Fusion -> position check of every part
# (no cables are drawn, only holes and slots). PY = python with requirements.txt installed
set -eo pipefail
S="$PWD/.work"; PY="${PY:-python3}"; mkdir -p "$S"
bash tools/rebuild.sh all
sed -e "s#@OUT@#$PWD/upper_body/cad/mass_props.json#" -e "s#@MODE@#active#" tools/phys_dump.py > "$S/phys_dump.py"      # exact volume / centroid / inertia of every solid
python3 tools/fx.py run "$S/phys_dump.py" ro
(cd upper_body && "$PY" build_robot.py && "$PY" build_biped.py)
"$PY" tools/prep_full.py
python3 tools/fx.py run "$S/asm.py"
sed "s#@OUT@#$S/pose.json#" tools/pose_dump.py > "$S/pose_dump.py"
python3 tools/fx.py run "$S/pose_dump.py" ro
"$PY" tools/pose_cmp.py "$S/pose.json"
sed "s#@OUT@#$PWD/upper_body/cad/joints.json#" tools/joint_dump.py > "$S/joint_dump.py"
python3 tools/fx.py run "$S/joint_dump.py" ro
(cd upper_body && "$PY" make_mjcf.py && "$PY" check_urdf.py && "$PY" check_biped.py)
sed "s#@D@#$PWD/upper_body/cad#g" upper_body/cad/export_cad.py > "$S/export_cad.py"
python3 tools/fx.py run "$S/export_cad.py"
