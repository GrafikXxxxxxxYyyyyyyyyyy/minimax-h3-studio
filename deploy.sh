#!/usr/bin/env bash
# Run on the workstation: bash deploy.sh ssh://root@GPU_HOST:SSH_PORT
set -euo pipefail

if [[ $# != 1 || $1 == -* || -z $1 || $1 == *[[:space:]]* ]]; then
    printf 'Usage: bash deploy.sh ssh://USER@GPU_HOST:SSH_PORT\n' >&2
    exit 2
fi
target=$1
port=${H3_LOCAL_PORT:-17868}
if ! [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    printf 'Invalid H3_LOCAL_PORT: %s\n' "$port" >&2
    exit 2
fi
cd "$(dirname "$0")"
source_files=(app.py studio_request.py local_engine.py studio.css requirements.txt
              requirements-gpu.txt download_weights.py install.sh)
remote=/workspace/minimax-h3-studio
opts=(-a -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)

# Transfer code only; do not forward GitHub credentials or package local weights.
printf 'Deploying to %s:%s\n' "$target" "$remote"
# First contact can ask for the host fingerprint; honor the user's trust policy.
ssh -S none "${opts[@]}" "$target" "mkdir -p -m 700 '$remote/.runtime'"
opts+=(-o BatchMode=yes)
# H3_SKIP_HARDWARE_CHECK=1 bash deploy.sh ... installs on hardware install.sh would refuse.
skip=0
if [[ ${H3_SKIP_HARDWARE_CHECK:-} == 1 ]]; then skip=1; fi
COPYFILE_DISABLE=1 tar -cf - "${source_files[@]}" | ssh -S none "${opts[@]}" "$target" \
    "set -e; cd '$remote'; exec 9>.runtime/install.lock; flock -n 9 || { echo 'Another installation is running' >&2; exit 1; }; tar -xf -; H3_SKIP_HARDWARE_CHECK=$skip exec bash install.sh"

# One SSH master per target and port; rerunning does not start a second forward.
control_dir="${HOME}/.ssh/h3-tunnels"
mkdir -m 700 -p "$control_dir"
socket="$control_dir/${port}-%C"
if ! ssh "${opts[@]}" -S "$socket" -O check "$target" >/dev/null 2>&1; then
    ssh "${opts[@]}" -M -S "$socket" -fNT -o ExitOnForwardFailure=yes \
        -L "127.0.0.1:${port}:127.0.0.1:7860" "$target"
fi
url="http://127.0.0.1:$port"
if ! curl --noproxy '*' -fsS --max-time 15 "$url/config" | python3 -c \
    'import json,sys;sys.exit(not any(x.get("api_name")=="generate" for x in json.load(sys.stdin)["dependencies"]))'; then
    printf 'UI not accessible through SSH at %s\n' "$url" >&2
    exit 1
fi
printf '\nMiniMax H3 Studio: %s/\n' "$url"
