"""One approved request per fresh private worker. No automatic advancement."""
import os
import re
from pathlib import Path
from .contracts import (ARMS, MODELS, ROOT, SUITES, digest, identity, read, require, sha,
                        sources, write)

PARENT = ROOT.parents[1]
JOINT = PARENT/'integration/exp025v/operator_comparison.py'
KERNEL = ROOT.parent/'GRACE/experiments/native_ptq/kernels.py'
STAGES = ('probe', 'compare', 'geometry', 'export', 'ladder', 'parity', 'quality')


def method_for(req):
    if req['stage'] == 'ladder':
        return 'sq'
    if req['stage'] in ('parity', 'export'):
        return req['method']
    arm = req.get('arm', '')
    return arm.split('_')[0] if arm.startswith(('sq', 'gptq')) else None


def plan(req):
    stage = req['stage']
    require(stage in STAGES, 'Unknown stage')
    keys = {'stage', 'minutes'}
    permissions = ['gpu']
    mode = req.get('mode', 'packed')
    require(mode in ('packed', 'simulated'), 'Invalid execution mode')
    if stage in ('probe', 'compare', 'geometry', 'ladder'):
        require(req['minutes'] <= dict(probe=15, compare=15, geometry=20, ladder=30)[stage],
                'Pilot time ceiling exceeded')
    require(type(req['minutes']) is int and req['minutes'] > 0, 'Need a finite reviewed budget')
    if stage not in ('probe', 'compare'):
        keys.update(('model', 'root', 'revision', 'model_id', 'input', 'input_sha'))
        model = req['model']
        require(model in MODELS and re.fullmatch('[0-9a-f]{40}',req['revision'])
                and identity(req['model_id']) and identity(req['input_sha']),
                'Need model and private input digests')
        if stage == 'ladder':
            keys.add('q8')
            require(model == 'next7' and type(req['q8']) is bool, 'Expected NeXT')
            if req['q8']:
                permissions.append('q8')
        if model == 'v15-13':
            permissions.append('13b')
        if stage == 'quality':
            keys.update(('arm', 'suite', 'mode'))
            require(model != 'next7' and req['arm'] in ARMS and req['suite'] in SUITES,
                    'Unknown Table 10 cell')
            permissions.append('scoring')
        if stage in ('export', 'parity'):
            keys.add('method')
            require(method_for(req) in ('sq', 'gptq') and
                    (model != 'next7' or method_for(req) == 'sq'), 'Invalid export method')
        if stage == 'export':
            permissions.append('calibration')
        elif method_for(req):
            keys.update(('folder', 'export'))
            require(identity(req['export']), 'Missing reviewed export digest')
    require(set(req) == keys, 'Unexpected or missing request keys')
    role = 'export' if stage == 'export' or mode == 'simulated' else 'vllm085'
    files = sources()
    if stage == 'compare':
        files.update(joint=sha(JOINT), triton=sha(KERNEL))
    return dict(contract='exp025v_adapted_v1', stage=stage, request=digest(req),
                source=digest(files), role=role, required=permissions, minutes=req['minutes'],
                mode=mode, model=req.get('model'), model_id=req.get('model_id'),
                revision=req.get('revision'), input_sha=req.get('input_sha'),
                export=req.get('export'), method=method_for(req), seed=42,
                arm=req.get('arm'), suite=req.get('suite'))


def execute(req, private, emit):
    import torch
    stage = req['stage']
    if stage == 'probe':
        from .cutlass_probe import probe
        return probe(private, emit)
    if stage == 'compare':
        import sys
        sys.path.insert(0, str(PARENT))
        from integration.exp025v.operator_comparison import compare
        return compare()
    from .assets import inspect
    from .backend import install
    from .export import check_export, export
    from .llava_adapter import forward, fastv, gate, load, prepare
    model = req['model']
    path, manifest = inspect(model, req['root'], req['revision'])
    model_id = manifest['identity']
    require(model_id == req['model_id'] and req['input_sha'] == sha(req['input']),
            'Model snapshot or input drift')
    write(private/'assets.json', manifest)
    data = read(req['input'])
    require(sha(req['input']) == req['input_sha'], 'Input changed during read')
    method = method_for(req)
    if method and stage != 'export':
        folder = Path(req['folder'])
        metadata = check_export(folder, model, model_id, method, req['export'])
    if stage == 'ladder':
        from .prefill import ladder
        return ladder(path, data, folder, req['q8'], emit)
    hf, processor = load(path, model)
    if stage == 'export':
        hf.cuda()
        os.environ['WORLD_SIZE'] = '1'
        os.environ['RANK'] = '0'
        os.environ['LOCAL_RANK'] = '0'
        info = export(model, model_id, hf, method, data, private/'delta')
        return dict(export=digest(info), samples=info['samples'], tokens=info['tokens'],
                    calibration=info['calibration'], excluded=info['excluded'], layers=len(info['files']), folds=info['folds'])
    if stage == 'quality':
        from .quality import evaluate
        if method:
            require(metadata['excluded'] == data['excluded_digest'], 'Exclusion manifest drift')
            require(digest(sorted(set(data['excluded']))) == metadata['excluded']
                    and set(r['media'] for r in data['rows']) <= set(data['excluded']),
                    'Evaluation media missing from exclusion manifest')
        modules = install(hf, model, folder, method, req['mode']) if method else []
        hf.cuda()
        return evaluate(hf, processor, model, req['arm'], modules, data, req['suite'], private, emit)
    rows = []
    modes = ['original'] if stage == 'geometry' else ['simulated', 'packed']
    refs = []
    for mode in modes:
        modules = [] if mode == 'original' else install(hf, model, folder, method, mode)
        hf.cuda()
        for i, prune in enumerate((False, True)):
            batch, info = prepare(hf, processor, model, data, prune)
            gate(hf, batch, info, prune, modules)
            with fastv(hf, info, prune):
                logits = forward(hf, batch).logits.float().cpu()
            require(torch.isfinite(logits).all(), 'Logits invalid')
            if mode != 'packed':
                refs.append(logits)
            diff = (refs[i]-logits).abs()
            row = dict(mode=mode, geometry=info, projections=len(modules),
                       max_abs=diff.max().item(), mean_abs=diff.mean().item(),
                       same_top1=refs[i].argmax().item() == logits.argmax().item())
            rows.append(row)
            emit(row)
        hf.cpu()
        del modules
    return dict(rows=rows)


def worker(req, proposed, private, emit):
    import torch
    require(torch.cuda.device_count() == 1, 'Expected one assigned device')
    cap = torch.cuda.get_device_capability()
    require(cap == ((8, 9) if req.get('q8') else (8, 0)), 'Hardware drift')
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*2**30, int(.9*total))
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    require(not torch.is_autocast_enabled('cuda') and torch.version.cuda == '12.4', 'Precision or CUDA drift')
    if proposed['role'] == 'vllm085':
        import vllm._C as ext
        for op in ('cutlass_scaled_mm', 'dynamic_scaled_int8_quant'):
            require(torch._C._dispatch_has_kernel_for_dispatch_key('_C::'+op, 'CUDA'), 'CUDA op missing')
        proposed['binary'] = sha(ext.__file__)
    with torch.no_grad():
        result = execute(req, private, emit)
    torch.cuda.synchronize()
    return dict(result=result, capability=list(cap), gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, total=total, limit=limit,
                peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
