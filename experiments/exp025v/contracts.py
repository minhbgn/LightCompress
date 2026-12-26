"""Small, offline contracts for the adapted LLaVA comparison."""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {
    'next7': ('llava-hf/llava-v1.6-vicuna-7b-hf', 32, 4096, 11008),
    'v15-7': ('llava-hf/llava-1.5-7b-hf', 32, 4096, 11008),
    'v15-13': ('llava-hf/llava-1.5-13b-hf', 40, 5120, 13824),
}
SUITES = ('gqa', 'mmbench_en_dev', 'mme', 'pope', 'textvqa_val')
ARMS = ('base', 'fastv', 'gptq', 'gptq_fastv', 'sq', 'sq_fastv')
TAILS = (210, 209, 212, 338, 341, 331, 67, 279, 345, 416)
SHAPES = ((2048, 1024), (2048, 2048), (2048, 6144), (6144, 2048))
LOC = 4  # first shortened block, zero-based
LINEARS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
           'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
NORMS = ('input_layernorm', 'post_attention_layernorm')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def read(path):
    def unique(pairs):
        require(len(set(k for k, v in pairs)) == len(pairs), 'Duplicate JSON keys')
        return dict(pairs)
    data = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    canonical(data)
    return data


def write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value) + b'\n')


def sources():
    files = [*HERE.glob('*.py'), *HERE.glob('environments/*.txt'),
             *(ROOT/'llmc').rglob('*.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def recipe(method):
    require(method in ('sq', 'gptq'), 'Unknown method')
    q = dict(method='SmoothQuant' if method == 'sq' else 'GPTQ', modality='language')
    if method == 'sq':
        return dict(q, weight=dict(bit=8, symmetric=True, granularity='per_channel'),
                    act=dict(bit=8, symmetric=True, granularity='per_token'),
                    special=dict(alpha=0.5))
    return dict(q, weight=dict(bit=4, symmetric=True, granularity='per_group',
                               group_size=128, need_pack=True),
                special=dict(actorder=True, static_groups=True, percdamp=0.01,
                             blocksize=128, true_sequential=True), quant_out=True)


def matrix(model):
    require(model in MODELS and model != 'next7', 'Expected LLaVA 1.5')
    return [dict(model=model, arm=a, suite=s, keep=192 if a.endswith('fastv') else 576)
            for a in ARMS for s in SUITES]


def geometry(indices, total, model, prune):
    require(model in MODELS and indices and indices[0] >= 0 and indices[-1] < total - 1
            and indices == list(range(indices[0], indices[0]+len(indices))),
            'Expected one contiguous image and trailing text')
    count = len(indices)
    require(count >= 2 and (model == 'next7' or count == 576), 'Unexpected image length')
    keep = (count//2 if model == 'next7' else 192) if prune else count
    return dict(start=indices[0], visual=count, text=total-count, keep=keep)


def cache_lengths(g, layers, decoded):
    return [g['text'] + (g['visual'] if i < LOC else g['keep']) + decoded
            for i in range(layers)]


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def stages(q8=False):
    row = ['base', 'fastv', 'sq_fastv'] + (['sq_fastv_q8'] if q8 else []) + ['sq']
    return row + row[::-1]


def probe_shapes():
    for k, n in SHAPES:
        for m in (512, *TAILS, 1):
            yield m, k, n
    for k, n in [(4096, 4096), (4096, 11008), (11008, 4096)]:
        for m in (2487, 1243, 1):
            yield m, k, n
