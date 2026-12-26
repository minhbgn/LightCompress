"""LightCompress transforms on HF LLaVA's Llama decoder. Private delta shards only."""
from pathlib import Path
import torch
from .contracts import (LINEARS, NORMS, MODELS, digest, identity, read, recipe,
                        require, sha, write)


def check_calibration(data, model_id, method):
    rows = data['rows']
    require(data['model_id'] == model_id and data['method'] == method and rows
            and identity(data['preprocessing']) and identity(data['source'])
            and data['seed'] == (42 if method == 'sq' else 0), 'Calibration provenance drift')
    excluded = set(data['excluded'])
    ids = [r['id'] for r in rows]
    require(excluded and all(map(identity, [*ids, *excluded]))
            and len(set(ids)) == len(rows) and excluded.isdisjoint(ids), 'Calibration overlap')
    require(all(1 < len(r['ids']) <= (512 if method == 'sq' else 2048)
                and all(type(x) is int and x >= 0 for x in r['ids']) for r in rows),
            'Invalid unpadded calibration tokens')
    return dict(samples=len(rows), tokens=sum(len(r['ids']) for r in rows),
                source=data['source'], preprocessing=data['preprocessing'], seed=data['seed'],
                excluded=digest(sorted(excluded)), calibration=digest(data))


class Captured(Exception):
    pass


def first_layer_inputs(language, rows):
    inputs = dict(data=[], kwargs=[])
    def capture(module, args, kwargs):
        require(len(args) == 1 and args[0].size(0) == 1 and kwargs.get('past_key_value') is None,
                'Expected unpadded batch one')
        inputs['data'].append(args[0].cpu())
        inputs['kwargs'].append(kwargs)
        raise Captured
    with language.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True):
        for row in rows:
            ids = torch.tensor([row['ids']], device='cuda')
            require(ids.max() < language.config.vocab_size, 'Calibration IDs outside model vocabulary')
            try:
                language.model(input_ids=ids, use_cache=False)
            except Captured:
                continue
            raise ValueError('First block did not execute')
    return inputs


def dimensions(model, name):
    _, _, h, i = MODELS[model]
    return (h, i) if name == 'mlp.down_proj' else (i if name.startswith('mlp.') else h, h)


def validate_shard(tensors, model, method):
    expected = set(NORMS)
    for key in NORMS:
        t = tensors[key]
        require(t.shape == (MODELS[model][2],) and t.dtype == torch.float16 and
                torch.isfinite(t).all(), 'Bad normalization tensor')
    for name in LINEARS:
        n, k = dimensions(model, name)
        sq = method == 'sq'
        weight = name + ('.weight' if sq else '.weight_packed')
        scale = name + '.weight_scale'
        expected.update((weight, scale))
        w, s = tensors[weight], tensors[scale]
        require(w.shape == (n, k if sq else k//8)
                and w.dtype == (torch.int8 if sq else torch.int32)
                and s.shape == (n, 1 if sq else k//128)
                and s.dtype == (torch.float32 if sq else torch.float16)
                and torch.isfinite(s).all() and (s > 0).all(), 'Bad packed weights or scales')
        if not sq:
            expected.add(name+'.weight_shape')
            require(name+'.weight_shape' in tensors and tensors[name+'.weight_shape'].tolist() == [n, k], 'GPTQ logical shape drift')
    require(expected == set(tensors), 'Missing or extra decoder tensors')


@torch.no_grad()
def export(model, model_id, hf, method, data, path):
    from easydict import EasyDict
    from safetensors.torch import save_file, load_file
    from llmc.models.llama import Llama
    from llmc.compression.quantization import GPTQ, SmoothQuant
    from llmc.compression.quantization.module_utils import VllmRealQuantLinear

    receipt = check_calibration(data, model_id, method)
    require(model != 'next7' or method == 'sq', 'NeXT is the SQ ladder')
    language = hf.language_model
    class Decoder(Llama):
        def build_model(self):
            self.model = language
            self.model_config = language.config

        def build_tokenizer(self):
            pass

    cfg = EasyDict(model=dict(type='Llama', path='local', torch_dtype='torch.float16'),
                   quant=recipe(method))
    decoder = Decoder(cfg)
    first = first_layer_inputs(language, data['rows'])
    hf.cpu()
    path.mkdir()
    # GPTQ.add_batch reduces its Hessian even for one rank. Use a private rendezvous.
    import torch.distributed as dist
    require(not dist.is_initialized(), 'Unexpected distributed job')
    if method == 'gptq':
        dist.init_process_group('nccl', init_method=(path/'rendezvous').resolve().as_uri(),
                                rank=0, world_size=1)
    try:
        # Audit the actual LLMC factors and every consumer before packing.
        folds = []
        class AuditedSQ(SmoothQuant):
            def apply_scale(self, scales, prev_op, layers):
                norm = prev_op[0]
                original = norm.weight.clone()
                consumers = [layer.weight.clone() for layer in layers]
                require(len(layers) in (2, 3) and torch.isfinite(scales).all()
                        and (scales > 0).all(), 'Invalid SQ group')
                super().apply_scale(scales, prev_op, layers)
                d = scales.float()
                torch.testing.assert_close(norm.weight.float()*d, original.float(),
                                           atol=1e-6, rtol=1e-3)
                max_error = 0.
                for before, layer in zip(consumers, layers, strict=True):
                    require(torch.equal(layer.weight, before*scales)
                            and torch.isfinite(layer.weight).all(), 'SQ consumer drift')
                    max_error = max(max_error, (before.float()*original.float() -
                        layer.weight.float()*norm.weight.float()).abs().amax().item())
                folds.append(dict(block=self.block_idx, consumers=len(layers),
                                  minimum=d.min().item(), maximum=d.max().item(),
                                  weight_norm_product_error=max_error))

        cls = AuditedSQ if method == 'sq' else GPTQ
        opt = cls(decoder, cfg.quant, first, None, cfg)
        opt.run_block_loop()
        if method == 'sq':
            require([(r['block'], r['consumers']) for r in folds] ==
                    [(i, count) for i in range(len(decoder.blocks)) for count in (3, 2)],
                    'Incomplete SQ folding')
        del first
        opt.input = None
        files = {}
        for i, block in enumerate(decoder.blocks):
            block.cuda()
            tensors = {n: getattr(block, n).weight.detach().cpu() for n in NORMS}
            require(set(decoder.get_block_linears(block)) == set(LINEARS), 'Projection drift')
            for name in LINEARS:
                layer = block.get_submodule(name)
                require(layer.bias is None, 'Unexpected Llama bias')
                w, s = VllmRealQuantLinear.quant_pack(
                    layer, lambda mod: opt.w_q(mod, opt.wquantizer), cfg.quant)
                if method == 'gptq':
                    tensors[name+'.weight_packed'] = w.cpu()
                    tensors[name+'.weight_shape'] = torch.tensor(layer.weight.shape, dtype=torch.int32)
                else:
                    tensors[name+'.weight'] = w.cpu()
                    s = s.float()  # preserve exporter rounding, widen for the runtime
                tensors[name+'.weight_scale'] = s.cpu()
            validate_shard(tensors, model, method)
            out = path/f'layer-{i:02}.safetensors'
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(out))
            back = load_file(str(out))
            require(all(torch.equal(back[k], v) for k, v in tensors.items()), 'Serialization drift')
            files[out.name] = sha(out)
            block.cpu()
        manifest = dict(format='llmc_decoder_delta_v1', model=model, model_id=model_id,
                        method=method, recipe=recipe(method), files=files, folds=folds, **receipt)
        write(path/'manifest.json', manifest)
        return manifest
    finally:
        if method == 'gptq':
            dist.destroy_process_group()


def check_export(path, model, model_id, method, expected):
    path = Path(path)
    meta = read(path/'manifest.json')
    require(meta['format'] == 'llmc_decoder_delta_v1' and digest(meta) == expected
            and (meta['model'], meta['model_id'], meta['method']) == (model, model_id, method)
            and meta['recipe'] == recipe(method), 'Export identity or method mismatch')
    names = {f'layer-{i:02}.safetensors' for i in range(MODELS[model][1])}
    require(set(meta['files']) == names and all(sha(path/n) == meta['files'][n] for n in names),
            'Missing or changed layer')
    return meta
