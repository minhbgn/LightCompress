# Recover from the Decord wheel tag mismatch

On 27 December the user reported that V0 stopped at the runtime `pip check` with `decord 0.6.0 is not supported on this platform`. The inventory checks selected versions. The launcher then checks all installed packages, runtime first. This failure precedes group creation and both GPU workers. The export environment was still unverified. The [published wheel](https://pypi.org/project/decord/0.6.0/#files) has a [conflicting internal tag](https://github.com/dmlc/decord/issues/356). See also the November environment notes in the parent repository.

**Prepare and inspect.** For this exact failure, use the step 1 shell and approved package source. The first block retrieves one 13.6 MB wheel, checks the published digest, builds a private copy and compares all payloads. It leaves both environments untouched. Use the same shell for the next block only after this one succeeds. Keep the private directory and the original setup reports. No repository update is required to paste these blocks.

```bash
FIX=$(mktemp -d "${INPUTS:?}/decord-XXXXXXXX") && (
  set -euo pipefail
  umask 077
  echo "$FIX"
  cd "$FIX"
  py="${RUNTIME_PY:?}"
  whl=decord-0.6.0-py3-none-manylinux2010_x86_64.whl
  mkdir original corrected
  "$py" -B -m pip download --only-binary=:all: --no-deps -d original decord==0.6.0
  echo "51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976  original/$whl" | sha256sum -c -
  "$py" -B - "$whl" <<'PY'
import base64, hashlib, sys, zipfile
name = sys.argv[1]
wheel = 'decord-0.6.0.dist-info/WHEEL'
record = 'decord-0.6.0.dist-info/RECORD'
def entry(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=')
    return wheel.encode() + b',sha256=' + digest + b',' + str(len(data)).encode()
with zipfile.ZipFile('original/' + name) as src:
    old = src.read(wheel)
    new = old.replace(b'Tag: cp36-cp36m-manylinux2010_x86_64', b'Tag: py3-none-manylinux2010_x86_64')
    rows = src.read(record)
    if old == new or rows.count(entry(old)) != 1:
        raise SystemExit('Unexpected wheel metadata')
    updates = {wheel: new, record: rows.replace(entry(old), entry(new))}
    with zipfile.ZipFile('corrected/' + name, 'x') as out:
        for item in src.infolist():
            out.writestr(item, updates.get(item.filename, src.read(item)))
with zipfile.ZipFile('original/' + name) as src, zipfile.ZipFile('corrected/' + name) as out:
    if out.namelist() != src.namelist() or any(
            out.read(k) != updates.get(k, src.read(k)) for k in src.namelist()):
        raise SystemExit('Wheel verification failed')
print(new.decode())
PY
  sha256sum original/*.whl corrected/*.whl > wheels.sha256
  cat wheels.sha256
)
```

**Apply only after reviewing both hashes and approving the metadata repair.** This checks both prefixes before installing anything. It skips already corrected copies and stops on unexpected payloads. Only the matching Decord package is reinstalled offline. An interrupted installation can leave different states across the two prefixes. Inspect both before retrying.

```bash
(
  set -eu
  export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  unset PYTHONPATH PYTHONHOME
  cd "${FIX:?}"
  sha256sum -c wheels.sha256
  whl=decord-0.6.0-py3-none-manylinux2010_x86_64.whl
  [[ "$RUNTIME_PY" == "${ENVROOT:?}/exp025v-vllm085/bin/python" &&
     "$EXP025V_EXPORT_PY" == "$ENVROOT/exp025v-export/bin/python" ]] || exit 1
  pending=()
  for py in "${RUNTIME_PY:?}" "${EXP025V_EXPORT_PY:?}"; do
    state=$("$py" -B - "$whl" <<'PY'
import importlib.metadata as md, pathlib, platform, sys, zipfile
d = md.distribution('decord')
root = pathlib.Path(d.locate_file('')).resolve()
if (sys.version_info[:2] != (3, 11) or sys.platform != 'linux' or platform.machine() != 'x86_64'
        or d.version != '0.6.0' or not root.is_relative_to(pathlib.Path(sys.prefix).resolve())):
    raise SystemExit('Unexpected interpreter, package or location')
with zipfile.ZipFile('original/' + sys.argv[1]) as src, zipfile.ZipFile('corrected/' + sys.argv[1]) as fix:
    for k in src.namelist():
        if k.endswith(('/', '.dist-info/RECORD', '.dist-info/WHEEL')):
            continue
        if (root / k).read_bytes() != src.read(k):
            raise SystemExit('Unexpected installed file ' + k)
    key = 'decord-0.6.0.dist-info/WHEEL'
    installed = (root / key).read_bytes()
    if installed not in (src.read(key), fix.read(key)):
        raise SystemExit('Unrecognized installed WHEEL')
    print('repair' if installed == src.read(key) else 'corrected')
PY
    )
    echo "$py $state"
    "$py" -B -c 'import decord'
    if [[ "$state" == repair ]]; then pending+=("$py"); fi
  done
  for py in "${pending[@]}"; do
    "$py" -B -m pip install --no-index --no-deps --force-reinstall "corrected/$whl"
  done
  for py in "$RUNTIME_PY" "$EXP025V_EXPORT_PY"; do
    "$py" -B -m pip check
    "$py" -B -c 'import decord, numpy as np; a=np.arange(8,dtype=np.float32); np.testing.assert_array_equal(decord.ndarray.array(a).asnumpy(),a)'
  done
  echo 'Decord and pip checks passed in both environments'
)
```

Repeat [step 4](../MANUAL.md#4-verify-both-environments) in full. A successful preview alone skips preflight. For this specific failure there is no group to resume. Use a fresh V0 command only within an approved allocation. No model assets are needed.

## Local CPU evidence · 27 December 2026

Two disposable Linux x86-64 environments with Python 3.11.15 and pip 26.1.2 reproduced the reported failure using the published wheel. Both passed `pip check` and the native array round trip after repair. Tests with one and then both copies already corrected skipped those installations. The local corrected SHA-256 was `c922ba061e53c50e4c7b1951071ad1caa7c9ce90dd72b51a9ca12a3c6a93d834`. Compression libraries can change the archive hash. Retain the actual hashes and require the file comparison to pass. The user's runtime reported Python 3.11.18. These local tests cover neither the full server environments nor CUDA.
