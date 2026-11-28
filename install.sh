#!/usr/bin/env bash
# Run inside the Linux GPU container, from any working directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT=$(pwd -P)
BASE=/opt/conda/bin/python
PY="$ROOT/.venv/bin/python"
PROCESS_PY=$BASE

die() { echo "install.sh: $*" >&2; exit 1; }

# Stop before fetching ~200 GiB onto a machine that cannot run the full BF16
# weights: one 62 GiB transformer partition has to fit on the GPU, and about
# 134 GiB of weights sit in RAM while a checkpoint loads. Limits of the
# container count, not only those of the host.
check_hardware() {
    local vram ram limit file free models=0 fatal=() warn=()
    vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc 0-9) || true
    if [[ -z $vram ]]; then
        fatal+=("no NVIDIA GPU is visible to nvidia-smi")
    elif (( vram < 78000 )); then
        fatal+=("GPU 0 has $((vram / 1024)) GiB of memory; the unquantized model needs an 80 GB card or larger")
    elif (( vram < 94000 )); then
        warn+=("GPU 0 has $((vram / 1024)) GiB; only a 96 GB card has been tested, large canvases may not fit")
    fi
    ram=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) * 1024 ))
    for file in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
        limit=$(cat "$file" 2>/dev/null) || continue
        if [[ $limit =~ ^[0-9]+$ ]] && (( limit < ram )); then ram=$limit; fi
    done
    ram=$((ram / 1073741824))
    if (( ram < 140 )); then
        fatal+=("$ram GiB of RAM is available to this container; loading a checkpoint needs about 134 GiB for weights alone")
    elif (( ram < 200 )); then
        warn+=("$ram GiB of RAM; 256 GB is recommended and less than 341 GiB has not been tested")
    fi
    # Weights take about 202 GiB. Count what is already downloaded, so that an
    # installed or half-downloaded machine is not refused on a later run.
    if [[ -d models ]]; then models=$(du -sk models 2>/dev/null | tail -n 1 | cut -f1) || true; fi
    models=$(( ${models:-0} / 1048576 ))
    free=$(( $(df -Pk . | awk 'NR == 2 {print $4}') / 1048576 ))
    if (( models < 200 && free + models < 210 )); then
        fatal+=("$free GiB of disk is free and $models GiB of weights are present; about 210 GiB is needed in total (350 GB disk recommended)")
    fi
    echo "Hardware: GPU 0 $(( ${vram:-0} / 1024 )) GiB, RAM $ram GiB, disk $free GiB free, weights present $models GiB"
    if (( ${#warn[@]} )); then printf 'install.sh: warning: %s\n' "${warn[@]}" >&2; fi
    if (( ${#fatal[@]} )); then
        printf 'install.sh: unsuitable hardware: %s\n' "${fatal[@]}" >&2
        [[ ${H3_SKIP_HARDWARE_CHECK:-} == 1 ]] || die "set H3_SKIP_HARDWARE_CHECK=1 to install anyway"
    fi
}

[[ $(uname -s) == Linux ]] || die "expected a Linux GPU machine"
check_hardware
if [[ ${1:-} == --check ]]; then exit 0; fi
[[ -x $BASE ]] || die "expected $BASE (image pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime)"
if ! "$BASE" -c 'from os import pidfd_open; from signal import pidfd_send_signal' 2>/dev/null; then
    PROCESS_PY=/usr/bin/python3
    "$PROCESS_PY" -c 'from os import pidfd_open; from signal import pidfd_send_signal' ||
        die "Python with Linux pidfd support is required for process management"
fi
mkdir -p -m 700 .runtime
if ! [[ /proc/$$/fd/9 -ef .runtime/install.lock ]]; then
    exec 9>.runtime/install.lock
fi
flock -n 9 || die "another installer holds .runtime/install.lock"
for file in app.py requirements.txt requirements-gpu.txt download_weights.py; do
    [[ -r $file ]] || die "missing $file in $ROOT"
done

# Use Linux process and socket identities even when ss/lsof are not installed.
studio() {
    "$PROCESS_PY" - "$1" "$PY" <<'PYTHON'
import hashlib
import http.client
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

action, python = sys.argv[1:]
root = Path.cwd()
state = root / ".runtime/studio.pid"
argv = [python, str(root / "app.py"), "--port", "7860"]
boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def start_ticks(proc):
    # comm (field 2) may contain spaces or parentheses.
    return (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]


def managed_process(record):
    pid = record["pid"]
    if record["boot"] != boot or not isinstance(pid, int) or pid <= 1:
        return None
    proc = Path(f"/proc/{pid}")
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return None
    try:
        if (proc.stat().st_uid == os.geteuid()
                and start_ticks(proc) == record["start"]
                and (proc / "cmdline").read_bytes().split(b"\0") == [*map(os.fsencode, argv), b""]
                and (proc / "cwd").samefile(root)
                and (proc / "exe").samefile(python)):
            return fd
    except (FileNotFoundError, ProcessLookupError):
        pass
    os.close(fd)
    return None


def listening(pid):
    listeners = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        if not table.exists():
            continue
        for line in table.read_text().splitlines()[1:]:
            columns = line.split()
            local, status, inode = columns[1], columns[3], columns[9]
            address, port = local.split(":")
            if status == "0A" and int(port, 16) == 7860:
                if address != "0100007F" or pid is None:
                    raise SystemExit("port 7860 has an unrelated or non-loopback listener")
                listeners.add(f"socket:[{inode}]")
    if not listeners:
        return False
    for entry in Path(f"/proc/{pid}/fd").iterdir():
        try:
            listeners.discard(os.readlink(entry))
        except FileNotFoundError:
            pass
    if listeners:
        raise SystemExit("port 7860 is owned by another process")
    return True


def configured():
    conn = http.client.HTTPConnection("127.0.0.1", 7860, timeout=2)
    try:
        conn.request("GET", "/config")
        reply = conn.getresponse()
        if reply.status != 200:
            return False
        config = json.load(reply)
        return (any(dep.get("api_name") == "generate" for dep in config["dependencies"])
                and any(c.get("props", {}).get("label") == "Локальный чекпойнт"
                        and any(item[-1] == "H3" for item in c["props"].get("choices", []))
                        for c in config["components"]))
    except (OSError, http.client.HTTPException, ValueError, AttributeError, KeyError):
        return False
    finally:
        conn.close()


def stop(fd):
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            return
        if poller.poll(15000):
            return
    raise SystemExit("previous Studio process did not stop")


def revision():
    digest = hashlib.sha256()
    for pattern in ("*.py", "*.css", "requirements*.txt", "install.sh"):
        for path in sorted(root.glob(pattern)):
            digest.update(os.fsencode(path.name) + b"\0" + path.read_bytes() + b"\0")
    # Weights are large; detect replacements without re-reading their contents.
    for base, dirs, files in os.walk("models"):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(f for f in files if not f.startswith(".")):
            path = Path(base, name)
            stat = path.stat()
            digest.update(os.fsencode(path) + f"\0{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}\0".encode())
    return digest.hexdigest()


record = json.loads(state.read_text()) if state.exists() else None
fd = managed_process(record) if record is not None else None
active = listening(record["pid"] if fd is not None else None)
if action == "check":
    sys.exit(0)

version = revision()
if fd is not None:
    if active and record["revision"] == version and configured():
        print("H3 Studio already ready at http://127.0.0.1:7860")
        sys.exit(0)
    stop(fd)
    os.close(fd)
    listening(None)

with (root / ".runtime/studio.log").open("ab", buffering=0) as log:
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, close_fds=True,
                              env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                                       H3_CHECKPOINTS_DIR=str(root / "models/checkpoints"),
                                       H3_LORAS_DIR=str(root / "models/loras"),
                                      GRADIO_SERVER_NAME="127.0.0.1", GRADIO_SHARE="False",
                                      PYTHONUNBUFFERED="1"))
try:
    record = dict(pid=child.pid, boot=boot, start=start_ticks(Path(f"/proc/{child.pid}")), revision=version)
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(state)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise SystemExit(f"Studio exited ({child.returncode}); see .runtime/studio.log")
        if listening(child.pid) and configured() and child.poll() is None:
            break
        time.sleep(1)
    else:
        raise SystemExit("Studio readiness timed out; see .runtime/studio.log")
except BaseException:
    child.kill()
    child.wait()
    state.unlink(missing_ok=True)
    raise
print(f"H3 Studio ready at http://127.0.0.1:7860 (PID {child.pid})")
PYTHON
}

studio check
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    apt=(apt-get -o Acquire::Retries=3)
    if (( EUID != 0 )); then apt=(sudo -n "${apt[@]}"); fi
    "${apt[@]}" update
    "${apt[@]}" install -y --no-install-recommends ffmpeg
fi
encoders=$(ffmpeg -hide_banner -encoders)
for enc in libx264 aac; do
    grep -Eq "^[[:space:]]*[VA][^ ]* +${enc}( |$)" <<<"$encoders" || die "ffmpeg lacks encoder $enc"
done
ffprobe -version >/dev/null

if [[ ! -e .venv ]]; then
    "$BASE" -m venv --system-site-packages .venv
else
    [[ -x $PY && -f .venv/pyvenv.cfg ]] || die "incomplete .venv"
    "$PY" -c 'import os, sys; sys.exit(not os.path.samefile(sys._base_executable, sys.argv[1]))' "$BASE" ||
        die ".venv was created with a different Python"
    if ! grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*true[[:space:]]*$' .venv/pyvenv.cfg; then
        "$BASE" -m venv --without-pip --system-site-packages .venv
    fi
fi

missing=$("$PY" - <<'PYTHON'
from importlib.metadata import PackageNotFoundError, version
for name, pin in (("torch", "2.9.1+cu128"), ("torchvision", "0.24.1+cu128"), ("torchaudio", "2.9.1+cu128")):
    try:
        if version(name) == pin:
            continue
    except PackageNotFoundError:
        pass
    print(f"{name}=={pin}")
PYTHON
)
pip_install=("$PY" -m pip --disable-pip-version-check install --no-input --retries 5 --timeout 180)
if [[ -n $missing ]]; then
    mapfile -t wheels <<<"$missing"
    "${pip_install[@]}" --index-url https://download.pytorch.org/whl/cu128 "${wheels[@]}"
fi
"${pip_install[@]}" -r requirements.txt -r requirements-gpu.txt
"$PY" - <<'PYTHON'
import torch, torchvision, torchaudio
if (torch.__version__, torchvision.__version__, torchaudio.__version__) != (
        "2.9.1+cu128", "0.24.1+cu128", "2.9.1+cu128"):
    raise SystemExit("unexpected CUDA wheel versions")
if torch.version.cuda != "12.8" or not torch.cuda.is_available():
    raise SystemExit("CUDA 12.8 torch cannot access a GPU")
PYTHON

# Keep the same destination and Hub cache (including incomplete downloads)
# across attempts. Only the downloader needs Hub network access.
for attempt in 1 2 3; do
    if HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
            "$PY" download_weights.py models; then
        break
    fi
    (( attempt < 3 )) || die "weights download failed after $attempt attempts"
    sleep "$((attempt * 5))"
done
studio start
