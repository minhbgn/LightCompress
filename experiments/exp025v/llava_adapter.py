"""One unpadded HF image. Adapt LLMC hook arguments without modifying Transformers."""
import hashlib
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import torch
from .contracts import LOC, MODELS, cache_lengths, geometry, require, sha


def load(path, model):
    from transformers import (AutoProcessor, LlavaForConditionalGeneration,
                              LlavaNextForConditionalGeneration)
    cls = LlavaNextForConditionalGeneration if model == 'next7' else LlavaForConditionalGeneration
    hf = cls.from_pretrained(path, local_files_only=True, use_safetensors=True,
                             torch_dtype=torch.float16, attn_implementation='sdpa',
                             low_cpu_mem_usage=True).eval()
    require(len(hf.language_model.model.layers) == MODELS[model][1]
            and hf.language_model.config._attn_implementation == 'sdpa', 'Decoder drift')
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    return hf, processor


def prepare(hf, processor, model, row, prune):
    from PIL import Image
    require(sha(row['image']) == row['media'] and row['prompt'].count('<image>') == 1,
            'Image or rendered prompt drift')
    with Image.open(row['image']) as image:
        width, height = image.size
        batch = processor(text=row['prompt'], images=image.convert('RGB'), return_tensors='pt')
    ids = batch['input_ids']
    require(ids.size(0) == 1 and batch['attention_mask'].all(), 'Padding or batching unsupported')
    idx = (ids[0] == hf.config.image_token_index).nonzero().flatten().tolist()
    g = geometry(idx, ids.size(1), model, prune)
    h = hashlib.sha256()
    for key, value in sorted(batch.items()):
        h.update(str((key, value.dtype, list(value.shape))).encode())
        h.update(value.contiguous().view(torch.uint8).numpy())
    crops = batch['pixel_values'].shape[1] if model == 'next7' else 1
    grid = {}
    if model == 'next7':
        from transformers.models.llava_next.modeling_llava_next import get_anyres_image_grid_shape
        gh, gw = get_anyres_image_grid_shape([height, width], hf.config.image_grid_pinpoints, 336)
        require(crops == gh*gw+1, 'Unexpected crop grid')
        spatial, newlines = processor._get_unpadded_features(height, width, 24, 24, gh, gw)
        require(g['visual'] == 576 + spatial + newlines, 'Expanded image span mismatch')
        grid = dict(grid=[gh, gw], base=576, spatial=spatial, newlines=newlines)
    info = dict(input=h.hexdigest(), width=width, height=height, crops=crops, **grid, **g)
    return dict(batch.to('cuda', torch.float16)), info


@contextmanager
def fastv(hf, g, active):
    if not active:
        yield
        return
    from llmc.compression.token_reduction.fastv import FastV
    layers = hf.language_model.model.layers
    # Capture the two upstream callables. LLMC normally resizes the shared
    # positional tensors in place. HF also needs their original lengths later.
    hooks = {}
    class Capture:
        def __init__(self, i):
            self.i = i

        def register_forward_pre_hook(self, fn, with_kwargs):
            require(with_kwargs, 'FastV API drift')
            hooks[self.i] = fn

    proxy = SimpleNamespace(first_turn_question=True, pruning_config={
        'is_video_model': False, 'image_token_length': g['visual'],
        'vision_token_start_index': g['start']})
    config = dict(special=dict(pruning_loc=LOC, rate=1 - g['keep']/g['visual']))
    reducer = FastV(config, proxy, [Capture(i) for i in range(len(layers))])
    require(set(hooks) == {LOC-1, LOC}, 'FastV hook layout drift')
    short = {}

    def select(module, args, kwargs):
        if args[0].size(1) == 1:
            return
        short.clear()
        kw = dict(kwargs)
        for key in ('position_ids', 'cache_position', 'attention_mask'):
            if kw[key] is not None:
                kw[key] = kw[key].clone()
        kw['position_embeddings'] = tuple(x.clone() for x in kw['position_embeddings'])
        updated, kw = hooks[LOC](module, args, kw)
        reducer.pruning_paras.pop('attn_scores', None)
        require(updated[0].size(1) == g['keep']+g['text'], 'Wrong realized retention')
        for key in ('position_ids', 'cache_position', 'attention_mask', 'position_embeddings'):
            short[key] = kw[key]
        return updated, kw

    def propagate(module, args, kwargs):
        if args[0].size(1) > 1:
            require(short and args[0].size(1) == g['text']+g['keep'], 'Short layer drift')
            return args, dict(kwargs, **short)

    with ExitStack() as stack:
        for i in range(LOC-1, len(layers)):
            fn = hooks[LOC-1] if i == LOC-1 else select if i == LOC else propagate
            stack.enter_context(layers[i].register_forward_pre_hook(fn, with_kwargs=True))
        try:
            yield
        finally:
            if hasattr(layers[LOC], 'top_attention_rank_index'):
                del layers[LOC].top_attention_rank_index


def forward(hf, batch):
    return hf(**batch, use_cache=True, return_dict=True, logits_to_keep=1)


def check_cache(cache, g, decoded, layers):
    lengths = cache_lengths(g, layers, decoded)
    require(len(cache) == layers, 'Incomplete KV')
    size = 0
    for i, length in enumerate(lengths):
        k, v = cache[i]
        require(k.shape == v.shape and k.size(-2) == length and k.dtype == v.dtype == torch.float16,
                'KV geometry or dtype drift')
        size += 2*k.numel()*k.element_size()
    return size


def greedy(hf, batch, g, limit, audit=False):
    require(1 <= limit <= 256 and g['text']+g['visual']+limit <=
            hf.config.text_config.max_position_embeddings, 'Context limit')
    layers = hf.language_model.model.layers
    end = hf.generation_config.eos_token_id
    stop = end if isinstance(end, list) else [end]
    tokens, cache = [], None
    for step in range(limit):
        current = batch if step == 0 else dict(input_ids=token, past_key_values=cache)
        out = forward(hf, current)
        cache = out.past_key_values
        check_cache(cache, g, step, len(layers))
        require(torch.isfinite(out.logits).all(), 'Nonfinite logits')
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        if not step and audit and hasattr(layers[LOC], 'top_attention_rank_index'):
            kept = layers[LOC].top_attention_rank_index.tolist()
            require(len(set(kept)) == g['keep'] == len(kept)
                    and all(g['start'] <= i < g['start']+g['visual'] for i in kept),
                    'Selection escaped image span')
        if not audit and tokens[-1] in stop:
            break
    return tokens, tokens[-1] not in stop and len(tokens) == limit


def gate(hf, batch, info, prune, modules):
    full = dict(info, keep=info['visual'])
    ref = forward(hf, batch).logits
    with fastv(hf, full, True):
        require(torch.equal(ref, forward(hf, batch).logits), 'FastV no-op logits differ')
    before = [p.calls for p in modules]
    with fastv(hf, info, prune):
        greedy(hf, batch, info, 3, audit=True)
    for i, (p, start) in enumerate(zip(modules, before, strict=True)):
        # One extra full-block attention probe during FastV prefill.
        require(p.calls-start == 3+int(prune and i//7 == LOC-1), 'Projection coverage drift')
