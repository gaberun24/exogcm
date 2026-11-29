#!/bin/bash
# Run ExoGCM on a Windows PC's NVIDIA GPU in Docker, driven from the Mac over SSH.
# The GUI listens only on the PC's localhost; `gui` opens an SSH tunnel to it.
#
#   tools/remote.sh sync            copy the working tree (git-tracked + new files) to the PC
#   tools/remote.sh build           build the Docker image on the PC (Python + JAX CUDA)
#   tools/remote.sh fetch           download CIA + k-tables into the PC's data folder (~2.1 GB)
#   tools/remote.sh test [args]     full pytest suite on the GPU (args go to pytest); runs
#                                   detached, the log is runs\_teszt.log on the PC
#   tools/remote.sh start           start the GUI container if it is not running
#                                   (it comes back by itself when Docker Desktop starts)
#   tools/remote.sh stop|restart    stop / restart it; refuses while a run is active, because
#                                   runs are processes inside the container (FORCE=1 overrides)
#   tools/remote.sh gui             SSH tunnel + open http://localhost:8050 on the Mac
#   tools/remote.sh untunnel        close the tunnel
#   tools/remote.sh runs            list the runs on the PC (with size)
#   tools/remote.sh download ID|all copy run folders into <repo>/runs on the Mac
#   tools/remote.sh status          container, GPU memory, tunnel
#   tools/remote.sh logs            last lines of the GUI server log
#   tools/remote.sh up              sync + start + gui (the usual one)
#
# New runs always use the code as last synced (each run is a fresh process); only changes
# to the GUI server itself (exogcm/gui/server.py) need a restart. The static page
# (exogcm/gui/static) is read on every page load.
#
# Settings: environment variables, or the same lines in tools/remote.env (not in git):
#   EXOGCM_HOST     ssh host name of the PC                       (required)
#   EXOGCM_RDIR     folder on the PC, e.g. D:\\exogcm           (required)
#   EXOGCM_PORT     port of the GUI (8050)
#   EXOGCM_DOCKER   docker command on the PC. Docker Desktop's credential helper fails in
#                      SSH sessions; "docker --config <an empty folder>" avoids it.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$REPO/tools/remote.env" ] && . "$REPO/tools/remote.env"
HOST="${EXOGCM_HOST:?set EXOGCM_HOST (ssh host of the PC) or write tools/remote.env}"
RDIR="${EXOGCM_RDIR:?set EXOGCM_RDIR (folder on the PC) or write tools/remote.env}"
RDIR_FWD="${RDIR//\\//}"                      # forward slashes for tar/scp
PORT="${EXOGCM_PORT:-8050}"
DOCKER="${EXOGCM_DOCKER:-docker}"
IMAGE=exogcm-gpu
NAME=exogcm_gui
MOUNTS="-v $RDIR\\kod:/exogcm -v $RDIR\\data:/exogcm/data -v $RDIR\\runs:/runs -v $RDIR\\cache:/cache"
# Compiled XLA programs are kept between runs: compiling a model takes about half a minute on the GPU,
# a repeated configuration (same planet, resolution, radiation) then starts in seconds.
# (path and working folder are given here, not taken from the image: an older image works too)
RUNOPTS="$MOUNTS -e JAX_COMPILATION_CACHE_DIR=/cache/jax -e PYTHONPATH=/exogcm -w /exogcm"
SERVE="python -m exogcm.gui --host 0.0.0.0 --port 8050 --runs /runs --no-open"

pc() { ssh "$HOST" "$@"; }

ensure_dirs() {   # cmd.exe: an `if` would swallow the rest of the line, so plain mkdir
  pc "(mkdir $RDIR\\kod 2>nul) & (mkdir $RDIR\\data 2>nul) & (mkdir $RDIR\\runs 2>nul) & (mkdir $RDIR\\cache 2>nul) & exit 0"
}

tracked_files() {  # git-tracked + new (not ignored) files that exist, NUL-separated
  git -C "$REPO" ls-files -co --exclude-standard -z \
    | while IFS= read -r -d '' f; do if [ -e "$REPO/$f" ]; then printf '%s\0' "$f"; fi; done
}

container_running() {
  [ "$(pc "$DOCKER inspect -f {{.State.Running}} $NAME 2>nul" || true)" = "true" ]
}

active_runs() {    # runs that are still going, asked from the GUI server on the PC
  pc "curl -s http://127.0.0.1:$PORT/api/runs" 2>/dev/null | python3 -c '
import json, sys
try:
    runs = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
for r in runs:
    if r.get("state") in ("queued", "starting", "compiling", "running"):
        print(r["id"])' || true
}

guard_runs() {
  local act; act="$(active_runs)"
  if [ -n "$act" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "active runs would be killed:" >&2; echo "$act" | sed 's/^/  /' >&2
    echo "stop them in the GUI first, or run again with FORCE=1" >&2
    exit 1
  fi
}

tunnel_pid() { pgrep -f "ssh -f -N .*-L $PORT:127.0.0.1:$PORT $HOST" | head -1 || true; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  sync)
    ensure_dirs
    cd "$REPO"
    n=$(tracked_files | tr -cd '\0' | wc -c | tr -d ' ')
    tracked_files | COPYFILE_DISABLE=1 tar --null -T - -cf - | pc "tar -xf - -C $RDIR_FWD/kod"
    echo "sync: $n files -> $HOST:$RDIR\\kod"
    ;;
  build)
    pc "$DOCKER build -t $IMAGE $RDIR\\kod\\docker"
    ;;
  fetch)
    ensure_dirs
    pc "$DOCKER run --rm $RUNOPTS $IMAGE python -m exogcm.fetch all"
    ;;
  test)
    # detached, with the log in the runs folder: a dropped SSH connection must not lose the
    # result of an eight-minute suite
    pc "$DOCKER rm -f exogcm_test >nul 2>&1 & $DOCKER run -d --name exogcm_test --gpus all $RUNOPTS $IMAGE sh -c \"python -m pytest -q -p no:cacheprovider -rs $* > /runs/_teszt.log 2>&1\"" >/dev/null
    echo "test suite started on $HOST (container exogcm_test, log $RDIR\\runs\\_teszt.log)"
    while :; do
      names="$(pc "$DOCKER ps --format {{.Names}}" 2>/dev/null)" || { sleep 20; continue; }
      echo "$names" | grep -q '^exogcm_test' || break
      sleep 20
    done
    pc "type $RDIR\\runs\\_teszt.log" | tail -n 40
    pc "$DOCKER rm exogcm_test >nul 2>&1" || true
    ;;
  start)
    if container_running; then echo "GUI container already running on $HOST"; exit 0; fi
    ensure_dirs
    pc "$DOCKER rm -f $NAME >nul 2>&1 & $DOCKER run -d --name $NAME --gpus all --restart unless-stopped -p 127.0.0.1:$PORT:8050 $RUNOPTS $IMAGE $SERVE"
    echo "GUI container started on $HOST (127.0.0.1:$PORT there); open it with: tools/remote.sh gui"
    ;;
  stop)
    guard_runs
    pc "$DOCKER rm -f $NAME"
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  gui)
    if [ -z "$(tunnel_pid)" ]; then
      if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        echo "port $PORT is already in use on the Mac; set EXOGCM_PORT" >&2; exit 1
      fi
      ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "$PORT:127.0.0.1:$PORT" "$HOST"
    fi
    for _ in $(seq 1 30); do
      curl -fs -o /dev/null "http://localhost:$PORT/api/presets" && break
      sleep 1
    done
    curl -fs -o /dev/null "http://localhost:$PORT/api/presets" \
      || { echo "tunnel is up, but the GUI does not answer (tools/remote.sh logs)" >&2; exit 1; }
    echo "GUI: http://localhost:$PORT"
    [ "${NO_OPEN:-0}" = 1 ] || open "http://localhost:$PORT"
    ;;
  untunnel)
    pid="$(tunnel_pid)"; [ -n "$pid" ] && kill "$pid" && echo "tunnel closed" || echo "no tunnel"
    ;;
  runs)
    pc "$DOCKER exec $NAME python -c \"import pathlib; [print(f'{sum(f.stat().st_size for f in d.rglob(chr(42)) if f.is_file())/1e6:9.1f} MB  {d.name}') for d in sorted(pathlib.Path('/runs').iterdir()) if d.is_dir()]\""
    ;;
  download)
    id="${1:?usage: tools/remote.sh download RUN_ID|all}"
    mkdir -p "$REPO/runs"
    if [ "$id" = all ]; then
      pc "tar -cf - -C $RDIR_FWD runs" | tar -xf - -C "$REPO"
    else
      pc "tar -cf - -C $RDIR_FWD/runs $id" | tar -xf - -C "$REPO/runs"
    fi
    du -sh "$REPO/runs/${id/all/}" 2>/dev/null | sed "s|$REPO/||"
    ;;
  status)
    pc "$DOCKER ps -a --filter name=$NAME --format \"{{.Names}}  {{.Status}}  {{.Ports}}\" & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"
    pid="$(tunnel_pid)"
    if [ -n "$pid" ]; then echo "tunnel: up (pid $pid), http://localhost:$PORT"; else echo "tunnel: down"; fi
    ;;
  logs)
    pc "$DOCKER logs --tail ${1:-40} $NAME"
    ;;
  up)
    "$0" sync
    "$0" start
    "$0" gui
    ;;
  *)
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    ;;
esac
