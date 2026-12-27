# EXP-025V manual protocol · 27 December 2026

## Setup in order

Run these Bash blocks manually on the asset machine, one at a time. Stop on the first failure. This guide gives commands for future approved work. It grants no permission to install, acquire assets, access calibration or benchmark data, run GPUs or score. Preserve existing environments and any checkout in use.

| Goal | Steps |
|---|---|
| V0, no weights or datasets | [1. Paths](#1-paths-and-source-checks) → [2. Environments](#2-create-two-fresh-environments) → [3. Resolve and install](#3-review-and-install-dependencies) → [4. Verify](#4-verify-both-environments) → [V0](#three-gpu-commands) |
| V1 | [5. Acquire next7](#5-shared-model-assets) → [6. Prepare V1 inputs](#6-private-layout-for-v1-and-v2) → [V1](#three-gpu-commands) |
| V2 | Repeat steps 5–6 for the approved 1.5 sizes and suites → [V2](#three-gpu-commands) |
| Existing setup or interrupted run | Repeat steps 1 and 4, then [inspect](#manual-inspection) or [resume](#interruption-and-resume). Skip environment creation and downloads. |

### 1. Paths and source checks

Use the same shell throughout. Change the storage roots here if the allocation differs. Keep inputs, environments and setup records outside Git. No Conda activation is needed. The launcher starts the runtime interpreter and switches to the export interpreter for calibration and simulated quality workers.

```bash
cd /raid/bgnminh/Distillation/reproduction/LLMC
umask 077
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export ENVROOT=/raid/bgnminh/envs
export EXP025V_EXPORT_PY="$ENVROOT/exp025v-export/bin/python"
export RUNTIME_PY="$ENVROOT/exp025v-vllm085/bin/python"
export INPUTS=/raid/bgnminh/exp025v-private
export VLM_MODEL_ROOT=/raid/bgnminh/model_assets/llava
export BATCH=experiments.exp025v.batch
export VDIR="$PWD/experiments/exp025v"
command -v conda && command -v git && command -v cuobjdump && command -v cu++filt
df -h /raid/bgnminh
git -C ../.. ls-tree HEAD reproduction/GRACE reproduction/LLMC
git -C ../GRACE rev-parse HEAD
git rev-parse HEAD
test -f "$VDIR/batch.py" &&
  test -f ../../integration/exp025v/operator_comparison.py &&
  test -f ../GRACE/experiments/native_ptq/kernels.py &&
  echo 'Launcher, adapter and kernels present'
```

Compare both child HEADs with the parent Gitlinks. Stop on a mismatch or missing file. V0-C needs the **parent** adapter in addition to the LLMC and GRACE checkouts. CUDA disassembly tools must be on PATH. Use the site's CUDA toolkit module if needed. An installed Torch wheel alone does not supply all inspection tools.

### 2. Create two fresh environments

Only after environment approval, create these new prefixes. This example uses Conda with Python 3.11 on Linux x86-64. Never repurpose an existing prefix. If it already exists, inspect it in step 4 or select new paths in step 1.

```bash
(
  set -eu
  for role in export vllm085; do
    prefix="$ENVROOT/exp025v-$role"
    if [[ -e "$prefix" || -L "$prefix" ]]; then echo "Already exists $prefix"; exit 1; fi
  done
  mkdir -p "$ENVROOT" "$INPUTS"
  for role in export vllm085; do
    conda create --yes --prefix "$ENVROOT/exp025v-$role" 'python=3.11' 'pip>=24'
  done
)
"$EXP025V_EXPORT_PY" -V && "$RUNTIME_PY" -V
```

### 3. Review and install dependencies

**Candidate recipe, pending resolution on the server.** The [export pins](environments/export.constraints.txt) and [runtime pins](environments/vllm085.constraints.txt) are not complete locks. Both roles need LightCompress imports. The runtime also needs the pinned evaluator for packed V2. Use the checked-out LLMC package from this directory. The generic upstream requirements include qtorch and a different evaluator version. The earlier environment had an import abort with qtorch, which these integer paths do not require.

**3a. Stage the CUDA wheels and prepare a private setup directory.** This needs download approval. The following uses the [PyTorch 2.6 CUDA 12.4 index](https://pytorch.org/get-started/previous-versions/) and the [vLLM 0.8.5 CUDA build](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html). The download command fetches only the named wheels. Pip resolves dependencies in the following step.

```bash
export SETUP_DIR="$(mktemp -d "$INPUTS/setup-XXXXXXXX")"
echo "$SETUP_DIR"
(
  set -eu
  test -d "$SETUP_DIR"
  mkdir "$SETUP_DIR/wheels"
  "$RUNTIME_PY" -m pip download --only-binary=:all: --no-deps \
    --index-url https://download.pytorch.org/whl/cu124 \
    --dest "$SETUP_DIR/wheels" 'torch==2.6.0+cu124' \
    'torchvision==0.21.0+cu124' 'torchaudio==2.6.0+cu124'
  sha256sum "$SETUP_DIR"/wheels/*.whl > "$SETUP_DIR/wheels.sha256"
  cat "$SETUP_DIR/wheels.sha256"
)
```

**3b. Resolve both stacks first.** Pip dry runs can download packages and execute build metadata hooks. Use only approved package sources. Keep reports private. The [evaluator revision](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6/pyproject.toml) declares version 0.3.4. The runner verifies the VCS commit via `direct_url.json`. The extra compatibility pins below are starting choices for the historical Transformers and NumPy stack.

```bash
exp025v_packages() (
  set -eu
  test -n "${SETUP_DIR:?}" && test -d "$SETUP_DIR/wheels" || exit 1
  role="$1"
  action="$2"
  case "$role" in
    export) py="$EXP025V_EXPORT_PY" ;;
    vllm085) py="$RUNTIME_PY" ;;
    *) exit 2 ;;
  esac
  case "$action" in
    preview) opts=(--dry-run) ;;
    install) test -s "$SETUP_DIR/$role-preview.json" || exit 1; opts=() ;;
    *) exit 2 ;;
  esac
  report="$SETUP_DIR/$role-$action.json"
  test ! -e "$report" || exit 1
  sha256sum -c "$SETUP_DIR/wheels.sha256" || exit 1
  "$py" -m pip install "${opts[@]}" --report "$report" \
    --find-links "$SETUP_DIR/wheels" --only-binary=vllm,xformers,torch,torchvision,torchaudio \
    -r "$VDIR/environments/$role.constraints.txt" \
    'lmms-eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6' \
    'numpy==1.26.4' 'opencv-python-headless==4.11.0.86' \
    'datasets==3.5.0' 'pyarrow==19.0.1' 'peft==0.15.2' \
    'diffusers==0.33.1' 'sentence-transformers==4.1.0' \
    'qwen-vl-utils==0.0.11' 'librosa>=0.10.2' \
    accelerate safetensors pillow loguru psutil easydict sentencepiece imageio \
    einops timm tiktoken protobuf zstandard
)
exp025v_packages export preview && exp025v_packages vllm085 preview
```

Inspect both `*-preview.json` reports, particularly wheel sources, hashes, the CUDA suffix, evaluator commit, vLLM and xformers. Avoid sharing reports with private URLs. If resolution fails, keep the error for review. Do not bypass dependency checks. The `-r` switch intentionally installs all the role pins. A constraints-only `-c` switch would leave some absent.

**3c. After reviewing the plans and obtaining installation approval**, run in the same shell. A preview does not lock the resolver. Compare the final reports to the previews.

```bash
(
  set -eu
  exp025v_packages export install
  exp025v_packages vllm085 install
  for role in export vllm085; do
    "$ENVROOT/exp025v-$role/bin/python" -m pip freeze --all > "$SETUP_DIR/$role-freeze.txt"
  done
)
```

### 4. Verify both environments

If `pip check` reports `decord 0.6.0 is not supported on this platform`, follow the [Decord metadata repair](environments/DECORD.md), then repeat this entire step. A successful inventory or preview alone does not establish that both dependency checks passed.

The launcher inventories both roles even for V0. These checks hide the GPU for each import process only. They do not load weights. The GPU extension and actual kernel launches are checked separately by V0.

```bash
(
  set -eu
  for role in export vllm085; do
    py="$ENVROOT/exp025v-$role/bin/python"
    "$py" -m pip check
    "$py" -B -m experiments.exp025v.run inventory "$role"
    CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$py" -B - "$role" <<'PY'
import sys, torch
from experiments.exp025v.environment import inventory, scorer_identity
role = sys.argv[1]
errors = inventory(role)['errors']
if errors or torch.version.cuda != '12.4':
    raise SystemExit((errors, torch.version.cuda))
from llmc.compression.token_reduction.fastv import FastV
from llmc.compression.quantization import GPTQ, IntegerQuantizer, SmoothQuant
if role == 'export':
    from llmc.models.llama import Llama
    from llmc.data.dataset.specified_preproc import txt_general_preproc, wikitext2_gptq
else:
    import vllm
print(role, sys.executable, torch.__version__, scorer_identity())
PY
  done
  "$RUNTIME_PY" -B -m "$BATCH" v0 --preview
)
```

Expect both `pip check` calls to pass, `errors` to be empty and two preview workers. `gpu_verified: false` is expected. Stop on errors including Decord metadata or registry imports. Record the exact failure before changing any pin. **V0 is now the next GPU command.** [Jump to V0](#three-gpu-commands) after approval. No model downloads are needed for it.

<a id="shared-model-assets"></a>

### 5. Shared model assets

Only after download approval, check model terms, disk quota and project access to `$VLM_MODEL_ROOT`. Use an approved shared directory outside Git. Keep cached and raw assets off the laptop. The current shell uses a private umask. If the models must be shared across lab accounts, use the lab's approved group permissions on the model root and snapshots only.

| Phase | Key | Hugging Face repository |
|---|---|---|
| V1 | next7 | [llava-hf/llava-v1.6-vicuna-7b-hf](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/tree/main) |
| V2 | v15-7 | [llava-hf/llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/main) |
| V2-C | v15-13 | [llava-hf/llava-1.5-13b-hf](https://huggingface.co/llava-hf/llava-1.5-13b-hf/tree/main) |

**5a. Resolve and review one revision.** Repeat 5a–5c separately for each needed key. Use the same shell for these blocks. Set `MODEL_KEY` to `next7` first. For an existing approved snapshot you can set its stored revision directly and skip the download.

```bash
export MODEL_KEY=next7
"$RUNTIME_PY" -B - <<'PY'
import os
from huggingface_hub import HfApi
from experiments.exp025v.contracts import MODELS
repo = MODELS[os.environ['MODEL_KEY']][0]
info = HfApi().model_info(repo, files_metadata=True)
print(repo, info.sha)
for f in info.siblings:
    print(f.rfilename, f.size)
PY
read -rp 'Reviewed 40-hex commit > ' REVIEWED_REVISION
export REVIEWED_REVISION
```

**5b. Download the selected files at the reviewed commit** with [Hugging Face snapshot_download](https://huggingface.co/docs/huggingface_hub/v0.30.2/en/guides/download). The command refuses an existing destination. Inspect any partial download before deciding how to recover it.

```bash
"$RUNTIME_PY" -B - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
from experiments.exp025v.contracts import MODELS
import os, re
repo = MODELS[os.environ['MODEL_KEY']][0]
revision = os.environ['REVIEWED_REVISION']
if not re.fullmatch('[a-f0-9]{40}', revision):
    raise ValueError('Expected an immutable revision')
out = Path(os.environ['VLM_MODEL_ROOT']) / repo.split('/')[-1] / revision
out.mkdir(parents=True, exist_ok=False)
snapshot_download(repo_id=repo, revision=revision, local_dir=out,
                  allow_patterns=['*.safetensors','*.json','*.model','*.txt','*.jinja','*.md'])
print(out)
PY
```

**5c. Verify the offline snapshot and save its receipt.** This calls the same scanner as `run assets`. It reads every shard and can take time. Compare the file list and available hashes with acquisition records. A local directory name alone cannot prove remote origin. Keep the printed identity separate from the revision.

```bash
"$RUNTIME_PY" -B - <<'PY'
import os
from pathlib import Path
from experiments.exp025v.assets import inspect
from experiments.exp025v.contracts import write
key = os.environ['MODEL_KEY']
path, meta = inspect(key, os.environ['VLM_MODEL_ROOT'], os.environ['REVIEWED_REVISION'])
receipt = Path(os.environ['INPUTS']) / (key + '-assets.json')
print(path, meta['identity'], sorted(meta['files']))
write(receipt, meta)
print(receipt)
PY
```

### 6. Private layout for V1 and V2

**6a. Generate the phase config** after inspecting its model receipts. Use `PHASE=v1` for NeXT or `PHASE=v2` for both 1.5 sizes. To restrict V2 to 7B set `ONLY_7B=1`. The generator fills in the revision and model identity automatically and refuses to overwrite files. If a config already exists, review it in place.

```bash
export PHASE=v1
export ONLY_7B=0
mkdir -p "$INPUTS"/{next7,v15-7,v15-13,pilot,full}
"$RUNTIME_PY" -B - <<'PY'
import json, os
from pathlib import Path
from experiments.exp025v.contracts import HERE, MODELS, read
from experiments.exp025v.batch import layout
base = Path(os.environ['INPUTS'])
phase = os.environ['PHASE']
if phase not in ('v1', 'v2'):
    raise ValueError('Expected v1 or v2')
cfg = read(HERE/'examples'/(phase+'.json'))
cfg['root'] = os.environ['VLM_MODEL_ROOT']
if phase == 'v2' and os.environ['ONLY_7B'] == '1':
    del cfg['models']['v15-13']
for key in cfg['models']:
    receipt = read(base/(key+'-assets.json'))
    if receipt['repo'] != MODELS[key][0]:
        raise ValueError('Wrong asset receipt')
    cfg['models'][key] = dict(revision=receipt['revision'], model_id=receipt['identity'])
layout(phase, cfg)
with (base/(phase+'.json')).open('x') as out:
    print(json.dumps(cfg, indent=2), file=out)
print(json.dumps(cfg, indent=2))
PY
```

**6b. Prepare private inputs** only for the approved phase. The model downloads do not supply evaluation data. Use the same exclusion manifest for calibration and evaluation.

1. For each model, create [image.json](#private-request-format) with the image and its rendered prompt.
2. Run the [calibration helper](#calibration-and-export) once for each approved pair. Use `next7` with `sq` for V1. For V2 use `sq` and `gptq` separately on each selected 1.5 model.
3. Only for V2, run [suite preparation](#table-10-inputs-and-aggregation) once for the pilot and once per full suite. Reuse those six files across the selected models and modes.

```text
$INPUTS/
  next7-assets.json                    verified model receipt
  v1.json                              generated V1 config
  next7/{image,sq}.json
  v15-7-assets.json
  v15-13-assets.json                   only for the larger scope
  v2.json                              generated V2 config
  v15-7/{image,sq,gptq}.json
  v15-13/{image,sq,gptq}.json          only for the larger scope
  pilot/gqa.json                       scope pilot, original arm
  full/{gqa,mmbench_en_dev,mme,pope,textvqa_val}.json
```

Review [V1](examples/v1.json) and [V2](examples/v2.json) timeout defaults before use. They are illustrative per-worker ceilings in minutes. Geometry and ladder are capped at 20 and 30 minutes respectively. The sum of all ceilings is neither expected cost nor authorization. Set `modes` to `["packed"]` to omit simulated scoring. The parity diagnostic still checks both representations.

**6c. Check the config and required files.** This block only checks that each input exists and is nonempty. It does not validate the benchmark content or start a worker.

```bash
"$RUNTIME_PY" -B -m "$BATCH" "$PHASE" "$INPUTS/$PHASE.json" --preview
"$RUNTIME_PY" -B - <<'PY'
import os
from pathlib import Path
from experiments.exp025v.batch import input_name, layout, schedule
from experiments.exp025v.contracts import read
base, phase = Path(os.environ['INPUTS']), os.environ['PHASE']
models, modes, _ = layout(phase, read(base/(phase+'.json')))
for name in sorted({input_name(j) for j in schedule(phase, models, modes)}):
    path = base/name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f'Missing or empty {path}')
    print('Found', path)
PY
```

## Three GPU commands

Run one phase at a time in the shell from step 1. Use an approved idle A100 40 GB, six assigned CPU cores and more than 52 GiB available host and cgroup memory. See [resource checks](#resource-checks-and-individual-diagnostics). Use the physical GPU index authorized by the scheduler. The [launcher](batch.py) starts a fresh worker per measurement, passes verified export locations forward, checks receipts and aggregates each completed matrix. Read the schedule, input hashes and environment inventories before typing the phase name. An empty response stops progression. Never pipe answers into the launcher.

```bash
read -rp 'Assigned physical GPU index > ' GPU_INDEX
```

The V1/V2 budget starts after phase confirmation and includes subsequent review time. The launcher checks that the next worker's ceiling fits before dispatch. Allow extra time for process startup, checks and shutdown. The scheduler allocation is the outer limit. If budget runs short, use the [resume instructions](#interruption-and-resume).

**1 · V0 — kernel feasibility and matched operators**

```bash
"$RUNTIME_PY" -B -m "$BATCH" v0 --gpu "${GPU_INDEX:?}" --approve gpu
```

Type `v0` after inspection. Two workers have separate 15-minute ceilings. V0-C starts only after a verified V0-B receipt. Check the [V0 review](#manual-inspection) before V1.

**2 · V1 — NeXT 7B, SmoothQuant and Figure 3**

```bash
read -rp 'Approved V1 minutes available > ' V1_MIN
"$RUNTIME_PY" -B -m "$BATCH" v1 "$INPUTS/v1.json" --gpu "${GPU_INDEX:?}" \
  --budget "${V1_MIN:?}" --approve gpu calibration
```

Type `v1` to run geometry, export and parity. Review the diagnostics, then type `ladder` to time both orders. The A100 command sets q8 to false. The candidate q8 vision extension requires separate SM89 hardware, source review and authorization. There is no automatic substitute.

**3 · V2 — LLaVA-1.5 7B and 13B, Table 10**

```bash
read -rp 'Approved V2 minutes available > ' V2_MIN
"$RUNTIME_PY" -B -m "$BATCH" v2 "$INPUTS/v2.json" --gpu "${GPU_INDEX:?}" \
  --budget "${V2_MIN:?}" --approve gpu calibration scoring 13b
```

Use this scope only with separate permission for both sizes and scoring. Type `v2` to start. Each model has five setup workers for geometry, SQ export and parity, GPTQ export and parity. For each mode, inspect parity before typing `pilot-packed` or `pilot-simulated`. The pilot uses a separate original-model GQA sample. Inspect the measured pilot before typing `full-packed` or `full-simulated` for the corresponding 30 cells. The launcher requests `13b` after the 7B matrices and before the first 13B worker. Decline if that cost or scope has not been approved. The pilot cannot estimate all task lengths or quantized throughput.

The two-size, two-mode example runs **134 workers** in sequence. Packed-only runs 72. For 7B alone remove the `v15-13` entry and the `13b` approval word. Change `modes` to `["packed"]` for packed-only. A smaller group is a separate scope. Keep both sizes in the original config if planning to pause and resume at the 13B checkpoint. The launcher fingerprints all configured input manifests before the first worker, so only include approved inputs.

### Manual inspection

Save the printed `Group` path under `experiments/exp025v/outputs/` for inspection and resume on the asset machine. Each worker writes a private `receipt.json`. Failed, paused and interrupted phases leave no new report to synchronize. A completed phase prints `Verified report` with one self-contained directory under `reports/exp025v/`. Use that path for review and transfer. The same inspection command reads either path offline and still supports older groups with sibling attempts.

```bash
read -rp 'Group path printed by launcher > ' GROUP
"$RUNTIME_PY" -B -m "$BATCH" inspect "$GROUP"
```

- **V0** — Expect 114 signed launch cases and both comparison orders. Compare the extension hash, conversion edge behavior and numerical checks. Review all tail and decode rows in the receipts. A faster projection group alone cannot establish prefill speed.
- **V1** — Check the grid, realized retention, two decode updates, 64 SQ folds, 224 covered decoder projections, top-1 changes and logit errors. Examine the two order-specific incremental LLM and total-prefill ratios, peak memory, KV and all samples. The optional vision row remains absent on A100.
- **V2** — Check the 576 to 192 visual-token transition, 224 or 280 projections, SQ and GPTQ diagnostics, template and split identities, count, seconds per item, peak memory and cutoffs. Check 30 unique cells per completed matrix in `complete.json`. Review native scores, deltas and normalized ratios separately by model and mode. A receipt verifies completion and consistency. It cannot decide whether a parity difference or scoring adaptation is scientifically acceptable.
- **Any phase** — Stop on unexplained discrepancies. `Verified complete` exits 0. `Verified partial` exits 2. A failed integrity check raises an error. The group records verified successes in order. Inspect the last private attempt on failure. Keep logs on the server and share only the redacted exception and relevant counters for debugging.

### V0-B bias check on 27 December

The operator reported that group `group_v0_20261227T130136_153951Z` passed preflight. Attempt `20261227T130152_317175Z_probe` stopped at `Bias epilogue drift` after 192.71 s (exit 1, sampled device peak 572 MiB, host peak 2,749,272,064 bytes). Its preview digest `57ce490a4c7a79e5c5f49853b21a57e695ccc815835beb893af4ad07a2478ad5` matches local LLMC `dd866b6`. Server HEAD and binary hash were not independently verified. GPU 0 passed the A100 40 GB and SM80 checks. The seed-42 synthetic probe reached the first FP16 bias comparison at M/K/N 512/2048/1024 after passing conversion and unbiased GEMM. The operator found signed symbols and zero completed rows. Launch tracing and V0-C were never reached.

The [vLLM 0.8.5 SM80 epilogue](https://github.com/vllm-project/vllm/blob/v0.8.5/csrc/cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp#L140-L160) applies the weight scale in FP32, then combines the activation scale and bias with multiply-add. [Torch 2.6 CUDA addcmul](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/PointwiseOpsKernel.cu#L48-L55) can round the inner product first. The revised [reference](cutlass_probe.py) uses FP64 for the final product and sum, then rounds through FP32 to FP16 or BF16. The native call and exact equality requirement are unchanged.

After approved synchronization, repeat steps 1 and 4. Use a **fresh V0 group** after GPU approval because the source digest changed. Preserve the failed group. Check the new probe's private log for `Bias check`. Zero `mismatches` with positive `old_addcmul_mismatches` supports the rounding explanation on that build. If both counts are zero, the original difference remains unexplained. Any new mismatch or nonfinite result stops the probe. Retain the line and final exception for review. Only a verified full group covers both V0 workers.

### V0-B launch name check on 27 December

The [second receipt](../../reports/exp025v/20261227T140359_092779Z_probe/receipt.json) and its manifest verified locally. The [group](../../reports/exp025v/group_v0_20261227T140334_353381Z/group.json) has 0/2 verified workers. Probe source and plan digests matched local LLMC `42461a3` before this change. The receipt records server checkout `535d100` as dirty, Python 3.11.18, Torch 2.6.0+cu124, vLLM 0.8.5, driver 535.247.01, elapsed 188.90 s, sampled device peak 586 MiB, host peak 2,744,590,336 bytes and exit 1.

The operator's private log confirms exact FP16 bias output on the first 512/2048/1024 case with 14 old-reference differences. The first unbiased launch could not be matched using the old name comparison. The operator found **one exact match among 32 signed symbols** using [PyTorch's profiler demangler](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/autograd/profiler_util.py#L673-L679). The updated matcher checks that complete spelling and the original symbol before trying the existing CUDA tool fallback. It rejects ambiguity and keeps hashing the original symbol.

After approved synchronization, run this read-only replay from LLMC root with the step 1 environment. It reads the saved trace and disassembly index without CUDA or a fresh probe.

```bash
CUDA_VISIBLE_DEVICES='' "$RUNTIME_PY" -B - <<'PY'
from pathlib import Path
from experiments.exp025v.contracts import read
from experiments.exp025v.cutlass_probe import bind_launch
p = Path('experiments/exp025v/outputs/20261227T140359_092779Z_probe')
print(bind_launch(read(p/'launch-000.json'), list(read(p/'signed.json'))))
PY
```

Expect a single 64-character symbol hash. Stop on failure. Replay checks name binding only. It cannot complete the failed group or independently prove the binary identity. Preserve both attempts. After steps 1 and 4 and separate GPU approval, use a fresh V0 group because the source changed. Review all 114 launch cases and both comparison orders.

### Interruption and resume

Use the private `Group` path for `--resume`. Ctrl+C or a declined prompt stops progression. After reviewing the cause and obtaining approval to continue, repeat the **same phase command** with `--resume "$GROUP"` appended, using the newly available allocation for `--budget`. Type the printed resume confirmation. Keep the same paths, config, source, model snapshots, manifests, environments, GPU and private export shards. Previously indexed successes are reverified and skipped. The next unindexed worker is a fresh attempt. A crash between worker completion and indexing can leave an unindexed receipt. Inspect that receipt before authorizing any repeat. No automatic retries, edits of old evidence or automatic continuation into another phase.

For example, to resume the two-size V2 group after reviewing a pilot, use its inspected path and the current allocation.

```bash
read -rp 'Renewed V2 minutes available > ' V2_MIN
"$RUNTIME_PY" -B -m "$BATCH" v2 "$INPUTS/v2.json" --gpu "${GPU_INDEX:?}" \
  --budget "${V2_MIN:?}" --resume "${GROUP:?}" --approve gpu calibration scoring 13b
```

If a worker timed out, increasing the invocation budget leaves its individual ceiling unchanged. Reassess the per-worker limits and protocol before retrying. A changed config requires a new group.

## Stage reference

| Stage | Request | Evidence to review |
|---|---|---|
| V0-A | inventory and preview | Resolve dependencies, review hashes and check import paths |
| V0-B | probe | One verified SM80 signed INT8 launch per shape and output dtype, edge cases, GEMM and conversion timings |
| V0-C | compare | Matched synthetic projections from the parent adapter, no checkpoints |
| V1-A/B | geometry on next7 | One image, baseline and FastV, exact no-op logits, full cache plus two decode updates |
| V1-C | export with sq | Calibration identities, two folds per layer, packed decoder delta |
| V1-D | parity then ladder | Simulated versus packed diagnostics, both orders, seven samples per arm |
| V1-E | ladder with q8 | Optional candidate, separate SM89 host only |
| V2-A | geometry, export and parity on v15-7 | Independent SQ and GPTQ deltas, cache and logit diagnostics |
| V2-B | quality on v15-7 | Separate pilot and full matrix decisions per mode |
| V2-C | repeat V2-A/B on v15-13 | New revision, export, time and memory review, separate 13B approval |

### Safe local commands

```bash
module=experiments.exp025v.run
python -B -m experiments.exp025v.batch v0 --preview
python -B -m experiments.exp025v.batch v1 experiments/exp025v/examples/v1.json --preview
python -B -m experiments.exp025v.batch v2 experiments/exp025v/examples/v2.json --preview
python -B experiments/exp025v/plan.py
python -B -m "$module" inventory export
python -B -m "$module" inventory vllm085
python -B -m "$module" preview experiments/exp025v/examples/probe.json
python -B -m "$module" preview experiments/exp025v/examples/compare.json
python -B -m "$module" matrix v15-7
python -B -m "$module" matrix v15-13
python -B -m unittest discover -s experiments/exp025v/tests -t .
```

Batch previews expand the schedule from the config alone. Individual request previews also hash code. They do not open its referenced data or require GPU libraries. Inventory reports missing packages without trying to install anything. Torch tests skip on a Python interpreter without Torch. The local CPU run used a separate existing CPU Torch environment. Tests use fabricated data only. They exercise the pinned FastV hook and integer quantizer with unrelated imports stubbed.

### Resource checks and individual diagnostics

Use six assigned CPU cores, one idle assigned A100 40 GB, and more than 52 GiB available host and cgroup memory. Enforce the approved scheduler allocation. The parent checks device ownership, host RSS, device usage and elapsed time. Stop with Ctrl+C. The worker caps allocations at the lower of 36 GiB and 90% of capacity. Stop and review any resource pressure, changed identities, missing native launch proof, numerical mismatch, invalid media geometry, failed cache checks or nonfinite output. Preserve failures. The following low-level commands are for a separately approved diagnostic. Skip them when using the three phase commands.

```bash
module=experiments.exp025v.run
request=experiments/exp025v/examples/probe.json
python -B -m "$module" preview "$request"
# Only for an approved V0-B attempt, using its reviewed preview digest
python -B -m "$module" execute "$request" --gpu "${GPU_INDEX:?}" \
  --digest "${REVIEWED_DIGEST:?}" --approve gpu
python -B -m "$module" verify "${PRIVATE_RECEIPT:?printed receipt.json path}"
```

Replace the request for subsequent approved stages. Supply exactly the approval words displayed by its preview. These switches document manual authorization. They do not confer permission. Stop if preview and the reviewed digest differ. V0-B and V0-C have separate 15-minute ceilings. Geometry has 20 minutes and ladder 30 minutes. Export, parity and quality need their own budget after review. Measure the pilot cost and estimate remaining cost before expanding. Do not infer that 13B fits from weight size alone.

V0-B checks all four Qwen shapes at 512, ten tails and 1, plus three Vicuna shapes at synthetic 2,487, 1,243 and 1. FP16 and BF16 output are separate. A trace must map uniquely to signed IMMA in the SM80 binary. Profiler symbol truncation, stripped symbols or an unsupported tooling version can stop this check. Review the private trace and disassembly before changing it. V0-C uses the same validated runtime binary and the unchanged GRACE kernel file. Review the binary hash against V0-B. It compares seven synthetic GEMMs with precomputed codes, independent conversion and shared conversion. Native vLLM conversion is a separate arm. Repeated CUDA event timing uses five warmups and seven batches of twenty. This stage measures no video or trained model.

## Private request format

For grouped runs, use this command once per model with a reviewed local image and exact UTF-8 prompt file. Newlines in the file are preserved. The prompt must contain one `<image>` marker followed by text and must omit the answer.

```bash
read -rp 'Model key (next7, v15-7 or v15-13) > ' MODEL_KEY
read -rp 'Approved image path > ' IMAGE
read -rp 'Reviewed rendered prompt file > ' PROMPT
"$RUNTIME_PY" -B - "$MODEL_KEY" "$IMAGE" "$PROMPT" <<'PY'
import os, sys
from pathlib import Path
from experiments.exp025v.contracts import MODELS, require, sha, write
key, image, prompt = sys.argv[1:]
require(key in MODELS, 'Unknown model')
image = Path(image).resolve(strict=True)
text = Path(prompt).read_bytes().decode('utf-8')
require(text.count('<image>') == 1 and text.split('<image>')[1].strip(), 'Bad prompt')
write(Path(os.environ['INPUTS'])/key/'image.json',
      dict(image=str(image), media=sha(image), prompt=text))
PY
```

The following request envelope is only for individual diagnostic runs. The batch launcher generates it automatically. Use private absolute paths and fresh names under approved storage. Keep requests containing private paths, prompts or predictions out of source control. `input_sha` is the byte-level SHA-256 from `sha256sum`. `model_id` is the identity printed by `assets`.

```json
{
  "stage": "geometry", "minutes": 20, "model": "next7",
  "root": "/raid/bgnminh/model_assets/llava",
  "revision": "<40 hex>", "model_id": "<64 hex>",
  "input": "<private JSON path>", "input_sha": "<64 hex>"
}
```

| Stage | Additional JSON fields | Private input file |
|---|---|---|
| geometry | None | Single image row |
| export | `method` of `sq` or `gptq` | Approved calibration manifest |
| parity | `method`, `folder`, `export` | Single image row |
| ladder | `folder`, `export`, `q8` boolean | Same NeXT row |
| quality | `arm`, `suite`, `mode`, plus `folder` and `export` for quantized arms | One reviewed evaluation suite |

A single image row contains `image` as an absolute path, `media` as its file SHA-256 and `prompt` as the exact rendered template with one `<image>` and trailing text. Use the same approved media and prompt across timing arms. Do not include an answer. `folder` points to a completed private `delta/` directory and `export` is the manifest identity printed in the export summary.

### Calibration and export

Separate approval is required for each source, sampling and exclusion manifest. The implemented calibration input is a reviewed text-only, pretokenized JSON object containing `model_id`, `method`, `source` and `preprocessing` SHA-256 identities, `seed`, `excluded` as the complete sorted list of development and confirmation media or source IDs, and `rows` with unique SHA-256 `id` and nonpadded integer `ids` per example. The upstream text examples suggest Pileval 512 × 512 with seed 42 and WikiText2 128 × 2,048 with seed 0. These are hypotheses. Select and tokenize the approved private sample separately. Review the actual count, source hashes and leakage exclusions. The loader detects declared overlap but cannot authenticate an omitted identity. No multimodal calibration recipe is implied.

The [optional preparation command](calibration.py) expects an approved ordered JSON array of text strings from one split, with the original order and blank lines preserved. It requires the datasets library in the export environment. The exclusion file is an array of SHA-256 values for media bytes, source files, canonical JSON strings for documents or canonical JSON token lists for windows. Keep this list identical across calibration and evaluation. Review source and split provenance separately. A hash check cannot detect paraphrases or near duplicates.

```bash
# Only after approval of the exact private source, exclusions, method and count
read -rp 'Model key > ' MODEL_KEY
read -rp 'Method (sq or gptq) > ' METHOD
read -rp 'Approved ordered source JSON path > ' SOURCE
read -rp 'Reviewed source SHA-256 > ' SOURCE_SHA
read -rp 'Complete exclusion JSON path > ' EXCLUDED
read -rp 'Approved sample count > ' COUNT
DEST="$INPUTS/$MODEL_KEY/$METHOD.json"
REVIEWED_REVISION=$("$EXP025V_EXPORT_PY" -B -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$INPUTS/$MODEL_KEY-assets.json")
"$EXP025V_EXPORT_PY" -B -m experiments.exp025v.calibration "$MODEL_KEY" "$VLM_MODEL_ROOT" "$REVIEWED_REVISION" \
  "$METHOD" "$SOURCE" "$SOURCE_SHA" "$EXCLUDED" "$COUNT" "$DEST" \
  --approved-calibration-preparation
```

Use model keys `next7`, `v15-7` or `v15-13`. Method `sq` uses the pinned shuffled and truncated text preprocessor. Method `gptq` uses the pinned concatenated WikiText sampler. Review the printed file digest before opening an export attempt. The export invokes the pinned LLMC block loop on the Llama decoder. SQ uses alpha 0.5, per-channel W8 and dynamic token A8. GPTQ uses G128, act-order, static groups, damping 0.01, sequential blocks and FP16 activations. The exporter verifies both SQ folds per layer, packs weights via LLMC and reloads each safetensors shard. It stores a private decoder delta, including original W4 shapes. This avoids replacing the multimodal config with an ambiguous generic Linear target. A delta is consumed by this HF adapter and cannot be passed directly as a standalone checkpoint to vLLM serve.

SQ executes the CUDA converter and scaled CUTLASS GEMM. GPTQ transposes packed offset words and permutes scales for vLLM Marlin W4A16. The simulated mode reconstructs the exported weights and uses the LLMC activation quantizer for SQ. It measures a reconstruction of the delta. Original paper fake-quant arithmetic remains unresolved. The parity stage compares prefill logits on one image with and without pruning and exercises the cache. Review each difference, changed top-1, cutoffs and repeated traces before scoring. A completed diagnostic alone does not certify numerical equivalence.

### Figure 3 adaptations

The processor's image span drives FastV. The upstream fifth-block interpretation uses index 4, with the attention probe at index 3. Keep floor(visual/2) for NeXT and exactly 192 of 576 for 1.5. Standard 24 × 24 patches plus symmetric unpadding yield an even NeXT span. Record actual spatial and newline counts. No artificial 2,487-position image is created.

Run base, FastV, FastV plus SQ, optional q8, unpruned SQ, then reverse. Each arm is freshly loaded. Five warmups precede seven synchronized prefill samples from prepared device inputs to first logits. Language time includes FastV. The merge interval and residual overlap, so never sum them. Peak, reserved, resident tensors, live KV, residual allocation and end-of-window device usage are bytes. The residual includes other live allocations and peak temporaries. Inspect all samples and both order ratios.

On A100 set `q8` false. The [candidate q8 implementation](https://github.com/KONAKONA666/q8_kernels) builds for SM89. The optional vision wrapper uses its Hadamard-enabled Q8Linear under separate approval on an RTX 4090 with a reviewed build. This candidate has no established paper identity. The A100 ladder is partial.

### Table 10 inputs and aggregation

Use a reviewed private suite manifest. The optional helper accepts an already curated local JSON source containing `suite`, `scope` of `pilot` or `full`, `limit` for greedy generation and `rows`. Each row contains a unique `id`, absolute `image` path and `question` including any reviewed suffix, OCR context or hint. The template file contains exactly one `<image>` and one `{question}`. Supply the same full exclusion JSON list used for calibration.

| Suite | Other row fields | Metric |
|---|---|---|
| gqa | answer | Lowercase punctuation-stripped exact match |
| mmbench_en_dev | choices as strings in order, answer as original letter | All generated circular rotations correct, strict letter only |
| mme | answer yes/no, group for a question pair, category | Sum of category points, complete pairs |
| pope | answer yes/no | lmms-eval F1 |
| textvqa_val | answers as ten references | lmms-eval consensus |

MMBench is an explicit local adaptation. No external judge or submission API is called. Review the split, expected IDs, completeness, option order, normalization, template, generation limits and metric choice before approving scoring. A declared full scope is a supplied assertion. The runner cannot reconstruct an absent official benchmark inventory.

```bash
# Only after approval for benchmark preparation on the asset machine
read -rp 'Curated suite JSON path > ' SOURCE
read -rp 'Reviewed template file path > ' TEMPLATE
read -rp 'Same complete exclusion JSON path > ' EXCLUDED
DEST=$("$EXP025V_EXPORT_PY" -B - "$INPUTS" "$SOURCE" <<'PY'
import sys
from pathlib import Path
from experiments.exp025v.contracts import SUITES, read, require
data = read(sys.argv[2])
scope, suite = data['scope'], data['suite']
require((scope == 'pilot' and suite == 'gqa') or (scope == 'full' and suite in SUITES),
        'Expected GQA pilot or full suite')
print(Path(sys.argv[1])/scope/(suite+'.json'))
PY
)
"$EXP025V_EXPORT_PY" -B -m experiments.exp025v.prepare "$SOURCE" "$TEMPLATE" "$EXCLUDED" "$DEST" \
  --approved-benchmark-preparation
```

The helper records `source`, `template`, `count`, `excluded`, `excluded_digest` and prepared rows with rendered prompts and media hashes. It creates rotations from unrotated choices. V2 constructs each request and summarizes each full matrix automatically. The individual diagnostic runner also supports standalone requests using the matrix fields except `keep` and a `mode` of `packed` or `simulated`. Use the same exact suite file across arms. Preserve cutoffs and private predictions. Compare each deployment mode separately.

```bash
python -B -m experiments.exp025v.run summarize "${BUNDLES[@]}"
```

For standalone diagnostics only, supply exactly 30 verified full private receipt paths or legacy bundles in the Bash array for one model and mode. The summary checks matched identities, computes native-score differences against baseline or FastV, and averages five per-suite ratios to original. It never pools raw MME points with percentages.

## Handoff

After a complete V0, V1 or V2, the launcher replays the private group, builds a candidate in ignored storage and verifies it before publishing. Return only the printed `reports/exp025v/group_<phase>_<timestamp>/` directory, including `workers/`. It contains only the referenced successful attempts. Private request files, deltas, logs, failed attempts and unindexed work stay under `experiments/exp025v/outputs/`. Standalone diagnostics stay private.

If packaging was interrupted **after** private `complete.json` was written, recover without repeating any GPU work. Set `GROUP` to the original private group. Publication refuses incomplete, altered or already published groups.

```bash
"$RUNTIME_PY" -B -m "$BATCH" inspect "$GROUP" &&
  "$RUNTIME_PY" -B -m "$BATCH" publish "$GROUP"
```

Keep outputs and reports on the same filesystem for atomic publication. Inspect the verified report again and review every file for confidentiality, redistribution, size and scope before any approved transfer. Verification checks hashes, numeric invariants and derived summaries. It cannot independently replay missing private assets, scoring or CUDA instructions. No automatic synchronization or scientific approval follows.
