# EXP-025V manual protocol · 26 December 2026

## Three GPU commands

Use one foreground command per phase from the LightCompress root on the asset machine. The [launcher](batch.py) switches interpreters, starts a fresh worker per measurement, passes verified export locations forward, checks receipts, and aggregates each completed matrix. It stops at the first failure. The three commands are interactive. Never pipe a sequence of answers into them.

These instructions grant no permission for installation, asset acquisition, GPU work, calibration, scoring or 13B. Use each command only after the relevant scope, inputs, budget and allocation have been approved. Leave existing environments and any checkout in use untouched. Keep V3 separate.

### One-time setup

Use the two isolated environments described [below](#environment-design-for-later-review). Set the following in the same Bash session, replacing the example interpreter paths with the actual absolute paths. Use the physical GPU index authorized by the scheduler. Keep enough time for setup, review and shutdown outside the worker ceilings.

```bash
cd /raid/bgnminh/Distillation/reproduction/LLMC
export RUNTIME_PY=/raid/bgnminh/envs/exp025v-vllm085/bin/python
export EXP025V_EXPORT_PY=/raid/bgnminh/envs/exp025v-export/bin/python
export INPUTS=/raid/bgnminh/exp025v-private
export BATCH=experiments.exp025v.batch
umask 077
test -x "$RUNTIME_PY" && test -x "$EXP025V_EXPORT_PY" &&
  test -f ../../integration/exp025v/operator_comparison.py &&
  test -f ../GRACE/experiments/native_ptq/kernels.py &&
  command -v cuobjdump && command -v cu++filt
read -rp 'Assigned physical GPU index > ' GPU_INDEX
# Set these before the respective phase, using the approved allocation
read -rp 'V1 minutes available > ' V1_MIN
read -rp 'V2 minutes available > ' V2_MIN
```

Stop if any prerequisite check fails. V0-C needs the parent-owned operator adapter as well as both pinned submodules. V0 needs no model or data. Before V1 and V2, prepare the corresponding [private layout](#private-layout-for-v1-and-v2) and set `V1_MIN` and `V2_MIN` to approved minutes available for that invocation. Read the generated schedule, input hashes and environment inventories before typing the phase name. An empty response stops the sequence.

**1 · V0 — kernel feasibility and matched operators**

```bash
"$RUNTIME_PY" -B -m "$BATCH" v0 --gpu "${GPU_INDEX:?}" --approve gpu
```

Type `v0` after inspection. Two workers have separate 15-minute ceilings. V0-C starts only after a verified V0-B receipt. Check the [V0 review](#manual-inspection) before V1.

**2 · V1 — NeXT 7B, SmoothQuant and Figure 3**

```bash
"$RUNTIME_PY" -B -m "$BATCH" v1 "$INPUTS/v1.json" --gpu "${GPU_INDEX:?}" \
  --budget "${V1_MIN:?}" --approve gpu calibration
```

Type `v1` to run geometry, export and parity. Review the diagnostics, then type `ladder` to time both orders. The A100 command sets q8 to false. The candidate q8 vision extension requires separate SM89 hardware, source review and authorization. There is no automatic substitute.

**3 · V2 — LLaVA-1.5 7B and 13B, Table 10**

```bash
"$RUNTIME_PY" -B -m "$BATCH" v2 "$INPUTS/v2.json" --gpu "${GPU_INDEX:?}" \
  --budget "${V2_MIN:?}" --approve gpu calibration scoring 13b
```

Use this scope only with separate permission for both sizes and scoring. Type `v2` to start. Each model has five setup workers for geometry, SQ export and parity, GPTQ export and parity. For each mode, inspect parity before typing `pilot-packed` or `pilot-simulated`. The pilot uses a separate original-model GQA sample. Inspect the measured pilot before typing `full-packed` or `full-simulated` for the corresponding 30 cells. The launcher requests `13b` after the 7B matrices and before the first 13B worker. Decline if that cost or scope has not been approved. The pilot cannot estimate all task lengths or quantized throughput.

The two-size, two-mode example runs **134 workers** in sequence. Packed-only runs 72. For 7B alone remove the `v15-13` entry and the `13b` approval word. Change `modes` to `["packed"]` for packed-only. A smaller group is a separate scope. Keep both sizes in the original config if planning to pause and resume at the 13B checkpoint. The launcher fingerprints all configured input manifests before the first worker, so only include approved inputs.

### Private layout for V1 and V2

```bash
# On the asset machine after approval for private input preparation
mkdir -p "$INPUTS"/{next7,v15-7,v15-13,pilot,full}
cp -n experiments/exp025v/examples/v1.json "$INPUTS/v1.json"
cp -n experiments/exp025v/examples/v2.json "$INPUTS/v2.json"
```

Outside the repositories, place each approved JSON file as shown. Only the config paths are passed to the corresponding commands. Use the [model acquisition instructions](#shared-model-assets), [single-image format](#private-request-format), [calibration helper](#calibration-and-export) and [suite preparation](#table-10-inputs-and-aggregation) below.

```text
$INPUTS/
  v1.json                         copy examples/v1.json and edit
  next7/{image,sq}.json
  v2.json                         copy examples/v2.json and edit
  v15-7/{image,sq,gptq}.json
  v15-13/{image,sq,gptq}.json
  pilot/gqa.json                  scope pilot, original arm
  full/{gqa,mmbench_en_dev,mme,pope,textvqa_val}.json
```

[Example V1](examples/v1.json) and [example V2](examples/v2.json) contain dummy snapshot identities. Replace each revision and model_id with the reviewed commit and the identity printed by `run assets`. The zero placeholders work only for previews. Review every example timeout. They are illustrative per-worker ceilings in minutes. Geometry and ladder are capped at 20 and 30 minutes respectively. A full run can be expensive. The summed ceilings are neither expected cost nor authorization.

The V1/V2 budget starts after initial phase confirmation and includes subsequent review time. The launcher checks that the next worker's ceiling fits before dispatch. Allow extra margin for process startup, checks and shutdown. Each existing worker watchdog remains active. The scheduler allocation is the outer limit. If budget runs short, use the verified prefix and resume instructions below.

### Manual inspection

Save the printed `Group` path after each launch. Verification needs the group directory and the referenced sibling attempt bundles. It runs offline without importing CUDA, loading assets or scoring.

```bash
read -rp 'Group path printed by launcher > ' GROUP
"$RUNTIME_PY" -B -m "$BATCH" inspect "$GROUP"
```

- **V0** — Expect 114 signed launch cases and both comparison orders. Compare the extension hash, conversion edge behavior and numerical checks. Review all tail and decode rows in the receipts. A faster projection group alone cannot establish prefill speed.
- **V1** — Check the grid, realized retention, two decode updates, 64 SQ folds, 224 covered decoder projections, top-1 changes and logit errors. Examine the two order-specific incremental LLM and total-prefill ratios, peak memory, KV and all samples. The optional vision row remains absent on A100.
- **V2** — Check the 576 to 192 visual-token transition, 224 or 280 projections, SQ and GPTQ diagnostics, template and split identities, count, seconds per item, peak memory and cutoffs. Check 30 unique cells per completed matrix in `complete.json`. Review native scores, deltas and normalized ratios separately by model and mode. A receipt verifies completion and consistency. It cannot decide whether a parity difference or scoring adaptation is scientifically acceptable.
- **Any phase** — Stop on unexplained discrepancies. `Verified complete` exits 0. `Verified partial` exits 2. A failed integrity check raises an error. The group records verified successes in order. Inspect the last attempt printed in the console and its private log separately on failure.

### Interruption and resume

Ctrl+C or a declined prompt stops progression. After reviewing the cause and obtaining approval to continue, repeat the **same phase command** with `--resume "$GROUP"` appended, using the newly available allocation for `--budget`. Type the printed resume confirmation. Keep the same paths, config, source, model snapshots, manifests, environments, GPU and private export shards. Previously indexed successes are reverified and skipped. The next unindexed worker is a fresh attempt. A crash between worker completion and indexing can leave an unindexed bundle. Inspect that bundle before authorizing any repeat. No automatic retries, edits of old evidence or automatic continuation into another phase.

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

### Environment design for later review

Use two new Linux x86-64 Python 3.11 environments under an approved external storage root. [Export constraints](environments/export.constraints.txt) and [runtime constraints](environments/vllm085.constraints.txt) are candidate pins. Resolve and inspect the complete dependency plan before installation. Preserve all existing locks. The export environment needs the historical LLMC import stack including EasyDict, accelerate, loguru, safetensors, numpy, Pillow, psutil, the model registry dependencies and compatible lmms-eval. Preserve the earlier qtorch exclusion. The upstream generic lmms-eval 0.3.0 pin differs from our historical revision. For quality, require the VCS installation of lmms-eval at commit `f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6` with direct_url.json in each scoring environment. The runner binds that commit and the scorer file hashes. Review scorer imports offline before use.

The runtime uses the vLLM 0.8.5 CUDA 12.4 extension directly with the HF graph. Include dependencies for the pinned token reduction registry, LLMC quantization modules for simulated parity, loguru, Pillow, numpy, safetensors, psutil and accelerate. Verify `pip check`, cuobjdump and cu++filt availability, the CUDA driver, profiler permissions, and the wheel SHA-256. Keep a private package lock. The direct operator path allocates no vLLM engine pool. A vLLM server or native engine run would be a different comparison.

### Resource checks and individual diagnostics

Use six assigned CPU cores, one idle assigned A100 40 GB, and more than 52 GiB available host and cgroup memory. Enforce the approved scheduler allocation. The parent checks device ownership, host RSS, device usage and elapsed time. Stop with Ctrl+C. The worker caps allocations at the lower of 36 GiB and 90% of capacity. Stop and review any resource pressure, changed identities, missing native launch proof, numerical mismatch, invalid media geometry, failed cache checks or nonfinite output. Preserve failures. The following low-level commands are for a separately approved diagnostic. Skip them when using the three phase commands.

```bash
module=experiments.exp025v.run
request=experiments/exp025v/examples/probe.json
python -B -m "$module" preview "$request"
# Only for an approved V0-B attempt, using its reviewed preview digest
python -B -m "$module" execute "$request" --gpu "${GPU_INDEX:?}" \
  --digest "${REVIEWED_DIGEST:?}" --approve gpu
python -B -m "$module" verify "${RETURNED_BUNDLE:?}"
```

Replace the request for subsequent approved stages. Supply exactly the approval words displayed by its preview. These switches document manual authorization. They do not confer permission. Stop if preview and the reviewed digest differ. V0-B and V0-C have separate 15-minute ceilings. Geometry has 20 minutes and ladder 30 minutes. Export, parity and quality need their own budget after review. Measure the pilot cost and estimate remaining cost before expanding. Do not infer that 13B fits from weight size alone.

V0-B checks all four Qwen shapes at 512, ten tails and 1, plus three Vicuna shapes at synthetic 2,487, 1,243 and 1. FP16 and BF16 output are separate. A trace must map uniquely to signed IMMA in the SM80 binary. Profiler symbol truncation, stripped symbols or an unsupported tooling version can stop this check. Review the private trace and disassembly before changing it. V0-C uses the same validated runtime binary and the unchanged GRACE kernel file. Review the binary hash against V0-B. It compares seven synthetic GEMMs with precomputed codes, independent conversion and shared conversion. Native vLLM conversion is a separate arm. Repeated CUDA event timing uses five warmups and seven batches of twenty. This stage measures no video or trained model.

## Shared model assets

Proposed root on the asset machine is `/raid/bgnminh/model_assets/llava`. Grant only the intended project access. The [NeXT Vicuna candidate](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf), [1.5 7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) and [1.5 13B](https://huggingface.co/llava-hf/llava-1.5-13b-hf) have separate revision directories. Confirm redistribution terms and disk capacity first. Keep these files off the laptop and out of Git.

Only after separate download approval, use a pre-existing approved HF client on the server. Resolve and review the revision before acquiring one snapshot. This example covers the first model. Repeat with the other reviewed IDs only when needed.

```bash
export VLM_MODEL_ROOT=/raid/bgnminh/model_assets/llava
export MODEL_ID=llava-hf/llava-v1.6-vicuna-7b-hf
python -B -c 'from huggingface_hub import HfApi; import os; print(HfApi().model_info(os.environ["MODEL_ID"]).sha)'
read -rp 'Reviewed 40-hex commit > ' REVIEWED_REVISION
export REVIEWED_REVISION
python -B - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import os, re
repo, revision = os.environ['MODEL_ID'], os.environ['REVIEWED_REVISION']
if not re.fullmatch('[a-f0-9]{40}', revision):
    raise ValueError('Expected an immutable revision')
out = Path(os.environ['VLM_MODEL_ROOT']) / repo.split('/')[-1] / revision
out.mkdir(parents=True, exist_ok=False)
snapshot_download(repo_id=repo, revision=revision, local_dir=out,
                  allow_patterns=['*.safetensors','*.json','*.model','*.txt','*.jinja','*.md'])
PY
python -B -m experiments.exp025v.run assets next7 "$VLM_MODEL_ROOT" "$REVIEWED_REVISION"
```

Review the file list and identity against the acquisition receipt. The scanner checks the index, geometry, expected file set and hashes. It cannot authenticate the remote origin from an offline directory name.

## Private request format

Use private absolute paths and fresh names under approved storage. Do not put requests containing private paths, prompts or predictions under source control. A model request has the following common fields. Replace placeholders with approved values. `input_sha` is the byte-level SHA-256 from `sha256sum`. `model_id` is the identity printed by `assets`.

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
"$EXP025V_EXPORT_PY" -B -m experiments.exp025v.prepare "$SOURCE" "$TEMPLATE" "$EXCLUDED" "$DEST" \
  --approved-benchmark-preparation
```

The helper records `source`, `template`, `count`, `excluded`, `excluded_digest` and prepared rows with rendered prompts and media hashes. It creates rotations from unrotated choices. V2 constructs each request and summarizes each full matrix automatically. The individual diagnostic runner also supports standalone requests using the matrix fields except `keep` and a `mode` of `packed` or `simulated`. Use the same exact suite file across arms. Preserve cutoffs and private predictions. Compare each deployment mode separately.

```bash
python -B -m experiments.exp025v.run summarize "${BUNDLES[@]}"
```

For standalone diagnostics only, supply exactly 30 verified full bundles in the Bash array for one model and mode. The summary checks matched identities, computes native-score differences against baseline or FastV, and averages five per-suite ratios to original. It never pools raw MME points with percentages.

## Handoff

Private outputs live under `experiments/exp025v/outputs/<attempt>/`. For grouped runs retain the entire `reports/exp025v/group_<phase>_<timestamp>/` and every sibling attempt referenced by its step files. Curated candidate bundles live under `reports/exp025v/<attempt>/`. Preserve each failed attempt and its private progress log. A hard kill may leave only partial private records. Review the manifest, receipt and summary for confidentiality, completeness and scope before any authorized transfer. Verification checks file hashes, numeric invariants and derived summaries. It cannot independently rerun missing weights, private predictions, scorer inputs, calibration or CUDA instruction inspection. No transfer, scoring decision or scientific gate follows automatically.
