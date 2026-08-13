#!/usr/bin/env bash
# Copyright (c) 2026 CogniwareAI. All rights reserved.
#
# Prove the confidential posture of the built image and the running container,
# rather than asserting it. Every check is an adversary action: what an operator
# (access level A1) or a cluster admin (A2) would actually try.
#
#   verify/verify_confidential.sh [image] [gateway-port]
#
# Exits non-zero if any MUST-hold check fails. Checks that are honest limitations
# rather than failures are reported as NOTE and do not fail the run.
set -uo pipefail

IMAGE="${1:-cogniforge-protected:latest}"
PORT="${2:-8000}"
CTR="cogniforge"

# The image installs into a venv at /opt/cogniforge rather than a system path, so the
# base distribution can change (it moved from python:3.12-slim to ubuntu:22.04, to match
# the vLLM engine image) without every probe below needing an edit. Overridable so this
# script can also verify an image built on a different layout.
PYBIN="${CW_IMAGE_PYTHON:-/opt/cogniforge/bin/python3}"
SITE="${CW_IMAGE_SITE:-/opt/cogniforge/lib/python3.12/site-packages}"

BOLD=$'\e[1m'; DIM=$'\e[2m'; GRN=$'\e[32m'; YEL=$'\e[33m'; RED=$'\e[31m'; RST=$'\e[0m'
pass=0; fail=0; note=0
ok()   { echo "  ${GRN}PASS${RST}  $*"; pass=$((pass+1)); }
bad()  { echo "  ${RED}FAIL${RST}  $*"; fail=$((fail+1)); }
inf()  { echo "  ${YEL}NOTE${RST}  $*"; note=$((note+1)); }

echo; echo "${BOLD}==> verifying confidential posture${RST}"
echo "  ${DIM}image: $IMAGE${RST}"

# A container is required for the runtime checks; fall back to a throwaway one.
# A merely-PRESENT container is not enough: exec into an exited container fails and
# every probe silently returns empty, which reads as a posture failure. Require RUNNING.
RUNNING=1
if [[ "$(docker inspect -f '{{.State.Running}}' "$CTR" 2>/dev/null)" != "true" ]]; then
  RUNNING=0
  CTR="cogniforge-verify-$$"
  docker run -d --name "$CTR" --entrypoint "$PYBIN" "$IMAGE" \
    -c "import time;time.sleep(300)" >/dev/null 2>&1 || true
  trap 'docker rm -f "$CTR" >/dev/null 2>&1 || true' EXIT
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CTR" 2>/dev/null)" != "true" ]]; then
  echo "  ${RED}FAIL${RST}  no running container to inspect (image may be broken)" >&2
  exit 1
fi

pyx() {
  local out
  if ! out=$(docker exec "$CTR" "$PYBIN" -c "$1" 2>&1); then
    echo "__PROBE_FAILED__"
    return 1
  fi
  printf '%s' "$out"
}
SP="$SITE/cogniware/platform"

echo
echo "${BOLD}1. crown-jewel source is absent${RST}"
MODS="routing cognikv janus kv_fabric kv_compression autotuner apollo hydra ares \
cassandra admission qos workload_classifier metadata_cache benchmark_core benchmark_lab"
N_SO=$(pyx "
import pathlib
p = pathlib.Path('$SP')
print(sum(len(list((p/m).rglob('*.so'))) for m in '''$MODS'''.split() if (p/m).is_dir()))
")
# The LIST, not just a count. Comparing counts cannot tell a recorded exposure from an
# unrecorded one of the same size, and that is the distinction this check exists to make.
EXPOSED=$(pyx "
import pathlib
p = pathlib.Path('$SP')
out = []
for m in '''$MODS'''.split():
    d = p/m
    if d.is_dir():
        out += [str(f.relative_to(p)) for f in d.rglob('*.py') if f.name != '__init__.py']
print('\n'.join(sorted(out)))
")
[[ "$EXPOSED" == "__PROBE_FAILED__" ]] && EXPOSED=""
N_PY=$([[ -z "$EXPOSED" ]] && echo 0 || grep -c . <<<"$EXPOSED")

if [[ "${N_SO:-0}" -gt 0 ]]; then
  ok "compiled modules present as native objects: $N_SO .so"
else
  bad "no .so found in the compiled module set"
fi

# Readable .py inside a compiled module is only acceptable if THAT FILE is on the
# recorded quarantine list. Anything else is an unexplained exposure and must fail.
# Set comparison, because the failure this guards against is a readable module whose
# reason nobody wrote down — and a count check passes that as long as the arithmetic
# happens to work out.
# The recorded list comes from the development tree when there is one, and otherwise
# from inside the image being verified — the customer host has no copy, by design.
# Reading it from the image is also the stronger check: the amnesty list and the modules
# it excuses then come from the same artifact and cannot be mismatched.
#
# If neither source yields it the check must SAY so. An empty RECORDED silently
# reclassifies every readable module as "unexplained", which reads as a posture failure
# rather than a missing file.
QFILE="$(dirname "$0")/../build/quarantined_modules.txt"
RECORDED=""
if [[ -f "$QFILE" ]]; then
  RECORDED=$(grep -oE '^[a-z_][a-z0-9_/]*\.py' "$QFILE" | sort -u)
else
  FROM_IMAGE=$(docker run --rm --entrypoint /opt/cogniforge/bin/python3 "$IMAGE" \
                 /app/bootstrap/cw.py quarantine 2>/dev/null || true)
  if [[ -n "$FROM_IMAGE" ]]; then
    RECORDED=$(grep -oE '^[a-z_][a-z0-9_/]*\.py' <<<"$FROM_IMAGE" | sort -u)
  elif [[ "${N_PY}" -gt 0 ]]; then
    inf "the recorded quarantine list could not be read from the working tree or the"
    inf "    image; readable modules are reported as unexplained below"
  fi
fi
if [[ "${N_PY}" -eq 0 ]]; then
  ok "zero readable .py in compiled modules (excluding __init__.py re-exports)"
else
  UNEXPLAINED=$(comm -23 <(sort -u <<<"$EXPOSED") <(printf '%s\n' "$RECORDED" | sort -u))
  UN_N=$([[ -z "$UNEXPLAINED" ]] && echo 0 || grep -c . <<<"$UNEXPLAINED")
  if [[ "$UN_N" -eq 0 ]]; then
    inf "$N_PY readable .py in compiled modules, every one of them recorded in"
    inf "    build/quarantined_modules.txt. An ACCEPTED, DOCUMENTED exposure, not an"
    inf "    unexplained one. Clear them to reach zero."
  else
    bad "$UN_N readable .py inside compiled modules with NO recorded reason:"
    while read -r f; do [[ -n "$f" ]] && bad "    $f"; done <<<"$UNEXPLAINED"
    bad "    Either compile them, or record why they ship readable. A file that is"
    bad "    readable and unexplained is the one outcome this pipeline must never have."
  fi
  # The reverse direction is a staleness check: the manifest is regenerated on every
  # build, so an entry for a file that is NOT readable means this manifest did not come
  # from the image being verified.
  STALE=$(comm -13 <(sort -u <<<"$EXPOSED") <(printf '%s\n' "$RECORDED" | sort -u) | grep -c . || true)
  [[ "${STALE:-0}" -gt 0 ]] && inf "$STALE quarantine entr(ies) name files that are not "\
"readable in this image; the manifest may predate this build"
fi

echo
echo "${BOLD}2. no generated C, no bytecode, no debug symbols${RST}"
NC=$(pyx "import pathlib;print(len(list(pathlib.Path('$SP').rglob('*.c'))))")
NPYC=$(pyx "import pathlib;print(len(list(pathlib.Path('$SP').rglob('*.pyc'))))")
[[ "${NC:-1}" -eq 0 ]]   && ok "no .c files (C translation of the logic)" || bad "$NC .c files present"
[[ "${NPYC:-1}" -eq 0 ]] && ok "no .pyc files" || bad "$NPYC .pyc files present"
SYM=$(docker exec "$CTR" "$PYBIN" -c "
import pathlib,subprocess
so=next(pathlib.Path('$SP/cognikv').rglob('*.so'),None)
print(so if so else '')" 2>/dev/null)
if [[ -n "$SYM" ]]; then
  # a stripped .so has no .symtab; readelf is absent, so use the ELF section names
  HAS=$(docker exec "$CTR" "$PYBIN" -c "
d=open('$SYM','rb').read()
print('yes' if b'.symtab' in d else 'no')" 2>/dev/null)
  [[ "$HAS" == "no" ]] && ok "symbol table stripped from .so" || inf "symbol table present in .so (strip -s did not run)"
fi

echo
echo "${BOLD}3. authored docstrings stripped from compiled modules${RST}"
DOCS=$(pyx "
import importlib, pkgutil
import cogniware.platform.cognikv as ck
n = 0
for m in pkgutil.walk_packages(ck.__path__, ck.__name__ + '.'):
    try: mod = importlib.import_module(m.name)
    except Exception: continue
    if mod.__doc__: n += 1
    for name, obj in vars(mod).items():
        if name.startswith('_'): continue
        if callable(obj) and getattr(obj, '__module__', '') == mod.__name__:
            if getattr(obj, '__doc__', None): n += 1
print(n)
")
if [[ "${DOCS:-1}" -eq 0 ]]; then
  ok "no authored docstrings recoverable from cognikv"
else
  inf "$DOCS docstrings recoverable (dataclass/Pydantic auto-generated __doc__ is expected)"
fi
SRC=$(pyx "
import inspect, cogniware.platform.cognikv.scoring as s
try:
    inspect.getsource(s); print('RECOVERED')
except Exception: print('blocked')
")
[[ "$SRC" == "blocked" ]] && ok "inspect.getsource() cannot recover source" || bad "inspect.getsource() returned source"

echo
echo "${BOLD}4. shell, package manager and network tools removed${RST}"
for exe in /bin/sh /bin/bash /bin/dash /usr/bin/env /bin/su; do
  if docker exec "$CTR" "$exe" -c 'echo x' >/dev/null 2>&1; then
    bad "$exe is present and executable"
  else
    ok "$exe absent"
  fi
done
for exe in pip pip3 curl wget; do
  if docker exec "$CTR" "$exe" --version >/dev/null 2>&1; then
    bad "$exe is present"
  else
    ok "$exe absent"
  fi
done

echo
echo "${BOLD}5. runtime identity and filesystem${RST}"
UID_IN=$(pyx "import os;print(os.getuid())")
[[ "${UID_IN:-0}" != "0" ]] && ok "runs as non-root (uid $UID_IN)" || bad "runs as root"
if [[ "$RUNNING" -eq 1 ]]; then
  RO=$(docker inspect -f '{{.HostConfig.ReadonlyRootfs}}' "$CTR" 2>/dev/null)
  [[ "$RO" == "true" ]] && ok "root filesystem is read-only" || bad "root filesystem is writable"
  CAPS=$(docker inspect -f '{{.HostConfig.CapDrop}}' "$CTR" 2>/dev/null)
  [[ "$CAPS" == *ALL* ]] && ok "all capabilities dropped" || inf "capabilities not fully dropped: $CAPS"
  NNP=$(docker inspect -f '{{.HostConfig.SecurityOpt}}' "$CTR" 2>/dev/null)
  [[ "$NNP" == *no-new-privileges* ]] && ok "no-new-privileges set" || inf "no-new-privileges not set"
  W=$(pyx "
open('/app/_probe','w').write('x')
print('WRITABLE')" 2>/dev/null || echo blocked)
  [[ "$W" == "WRITABLE" ]] && bad "/app is writable" || ok "/app is not writable"
fi

echo
echo "${BOLD}6. honest limitations (not failures)${RST}"
inf "python3 remains and is a full code-execution path: \`docker exec $CTR python3 -c ...\`"
inf "    it is the runtime and cannot be removed. Restrict who holds exec rights."
# Counted the same way check 1 counts, and reported separately from the __init__ shims.
# These two lines previously disagreed inside a single run: check 1 says "zero readable
# .py (excluding __init__.py re-exports)" and this said "97 .py remain readable", because
# it counted every .py including 88 re-export shims that hold no logic. A reader would
# reasonably conclude 97 modules of logic ship readable when the real figure is 9.
REMAIN=$(pyx "
import pathlib
p = pathlib.Path('$SP')
print(len([f for f in p.rglob('*.py') if f.name != '__init__.py']))")
SHIMS=$(pyx "
import pathlib
p = pathlib.Path('$SP')
print(len([f for f in p.rglob('*.py') if f.name == '__init__.py']))")
inf "$SHIMS __init__.py re-export shims are readable; they hold no logic"
inf "$REMAIN .py files remain readable by design (security, observability, persistence,"
inf "    config, install, the OpenAI surface, entry points). See build/tier1_modules.txt."
LEAK=$(pyx "
from cogniware.platform.cognikv.config import CogniKVConfig
print(len([k for k in CogniKVConfig.model_fields]))
" 2>/dev/null || echo "?")
inf "Pydantic reconstructs field names and defaults at runtime: CogniKVConfig still"
inf "    exposes $LEAK fields with their values. Compilation hides the mechanism, not"
inf "    the tuning surface. Tracked as risk RR-9."

echo
echo "${BOLD}==> $pass passed, $fail failed, $note notes${RST}"
[[ "$fail" -eq 0 ]] || { echo "  ${RED}confidential posture NOT satisfied${RST}"; exit 1; }
echo "  ${GRN}confidential posture verified${RST}"
