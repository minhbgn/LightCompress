"""Recompute experiment invariants from curated numeric payloads, without CUDA."""
from pathlib import Path
from statistics import median
from .contracts import (ARMS, MODELS, SHAPES, SUITES, TAILS, digest, identity, positive,
                        probe_shapes, read, require, sha, stages, write)
from .quality import METRICS


def timing(values):
    require(len(values) == 7 and all(map(positive, values)), 'Invalid timing samples')


def validate(state):
    p = state['plan']
    stage = p['stage']
    reviewed = {k: v for k, v in p.items() if k != 'binary'}
    require(p['contract'] == 'exp025v_adapted_v1' and identity(p['source'])
            and digest(reviewed) == state['reviewed_digest']
            and identity(p['request']) and identity(state['environment']['package_digest'])
            and positive(state['seconds']), 'Invalid run provenance')
    if state['status'] != 'completed':
        require(state['status'] in ('failed', 'timeout', 'interrupted', 'resource_stop')
                and 'device' not in state, 'Invalid partial receipt')
        return
    d = state['device']
    require(state['exit_code'] == 0 and (p['role'] != 'vllm085' or identity(p['binary'])),
            'Missing native extension identity or successful exit')
    require(d['limit'] == min(36*2**30, int(.9*d['total'])) and 0 < d['peak'] <= d['limit']
            and d['reserved'] >= d['peak'] and not state['environment']['errors']
            and d['capability'] == ([8, 9] if 'q8' in p['required'] else [8, 0]),
            'Resource or environment drift')
    r = d['result']
    if stage == 'probe':
        require(r['binary'] == p['binary'] and identity(r['binary'])
                and identity(r['disassembly']), 'Binary or disassembly drift')
        cases = [(t, list(s)) for t in ('torch.float16', 'torch.bfloat16') for s in probe_shapes()]
        for row, case in zip(r['rows'], cases, strict=True):
            require((row['dtype'], row['shape']) == case and identity(row['kernel'])
                    and identity(row['trace']) and row['exact'] is True, 'Native coverage drift')
            for k in ('gemm', 'conversion', 'complete'):
                timing(row[k])
    elif stage == 'compare':
        require(identity(r['kernels']) and set(r['trials']) == {f'{k}x{n}' for k,n in SHAPES},
                'Missing Triton trials')
        for trials in r['trials'].values():
            require(trials, 'Empty tile list')
            for trial in trials:
                timing(trial['ms'])
        arms = [(b, m, False) for m in ('gemm','independent','shared')
                for b in ('triton','cutlass')] + [('cutlass', m, True) for m in ('independent','shared')]
        expected = [(m,j,*a) for m in (512,*TAILS,1) for j in (0,1) for a in (arms[::-1] if j else arms)]
        for row, case in zip(r['rows'], expected, strict=True):
            require(tuple(row[k] for k in ('m','order','backend','mode','native')) == case,
                    'Missing operator or wrong order')
            timing(row['ms'])
    elif stage == 'export':
        require(r['layers'] == MODELS[p['model']][1] and r['tokens'] >= 2*r['samples'] > 0
                and all(identity(r[k]) for k in ('export','calibration','excluded')), 'Invalid delta')
        expected = [(i, n) for i in range(r['layers']) for n in (3,2)] if p['method'] == 'sq' else []
        require([(f['block'],f['consumers']) for f in r['folds']] == expected,
                'Missing SQ fold evidence')
    elif stage == 'quality':
        require(r['suite'] == p['suite'] and r['arm'] == p['arm']
                and r['suite'] in SUITES and r['arm'] in ARMS and p['model'] != 'next7'
                and r['metric'] == METRICS[r['suite']] and r['scope'] in ('pilot','full')
                and r['keep'] == (192 if r['arm'].endswith('fastv') else 576)
                and 0 <= r['value'] <= (2800 if r['suite'] == 'mme' else 100)
                and all(identity(r[k]) for k in ('manifest','inputs','predictions'))
                and r['count'] == len(r['lengths']) > 0
                and all(0 < v <= r['limit'] and flag in (0,1) and (not flag or v == r['limit'])
                        for v, flag in r['lengths'])
                and r['cutoffs'] == sum(v[1] for v in r['lengths']), 'Invalid quality cell')
    else:
        require(stage in ('ladder','geometry','parity'), 'Unknown stage')
        if stage == 'ladder':
            from .summary import ratios
            require(r['q8'] == ('q8' in p['required']) and r['ratios'] == ratios(r['rows']),
                    'Ladder summary drift')
            expected = stages(r['q8'])
        else:
            expected = ['original']*2 if stage == 'geometry' else ['simulated']*2+['packed']*2
        for i, (row, label) in enumerate(zip(r['rows'], expected, strict=True)):
            g = row['geometry']
            require(identity(g['input']) and g['input'] == r['rows'][0]['geometry']['input']
                    and 0 <= g['start'] < g['text'] and g['visual'] >= 2
                    and (p['model'] == 'next7' or g['visual'] == 576), 'Input drift')
            prune = 'fastv' in label if stage == 'ladder' else i % 2
            keep = (g['visual']//2 if p['model'] == 'next7' else 192) if prune else g['visual']
            quantized = label.startswith('sq') or label in ('simulated','packed')
            require(g['keep'] == keep and row['projections'] ==
                    (7*MODELS[p['model']][1] if quantized else 0), 'Retention or projection drift')
            if stage != 'ladder':
                require(row['mode'] == label and row['max_abs'] >= row['mean_abs'] >= 0
                        and type(row['same_top1']) is bool, 'Invalid parity')
                continue
            require(row['arm'] == label and positive(row['setup']) and len(row['samples']) == 7
                    and row['vision_int8'] == (144 if label.endswith('_q8') else 0), 'Arm drift')
            for s in row['samples']:
                require(all(positive(s[k]) for k in ('vision','llm','wall','total','resident','kv'))
                        and s['peak'] <= s['reserved'] and s['peak'] <= d['limit']
                        and s['resident'] == s['parameters']+s['buffers']
                        and s['peak'] == s['other']+s['resident']+s['kv'] and s['other'] >= 0
                        and s['remaining'] == s['total']-s['vision']-s['llm'], 'Memory or timing drift')


def summary(state):
    p = state['plan']
    lines = ['# EXP-025V · adapted '+p['stage'], '', state['status'],
             f"Elapsed {state['seconds']:.2f} seconds. No paper parity decision."]
    if state['status'] == 'completed':
        r = state['device']['result']
        if p['stage'] == 'ladder':
            for j, ratios in enumerate(r['ratios'], 1):
                lines.append(f"Order {j} · " + ' · '.join(f'{k} {v:.4f}×' for k,v in sorted(ratios.items())))
        if p['stage'] == 'compare':
            for j in (0,1):
                times = {v['backend']: median(v['ms']) for v in r['rows']
                         if v['m'] == 512 and v['order'] == j and not v['native'] and v['mode'] == 'shared'}
                lines.append(f"Shared 512-row group order {j+1} · Triton/CUTLASS {times['triton']/times['cutlass']:.4f}×")
        if p['stage'] == 'quality':
            lines.append(f"{r['scope']} · {r['arm']} · {r['suite']} · {r['metric']} {r['value']:.4f} · {r['cutoffs']} cutoffs")
        if p['stage'] == 'export':
            lines.append('Private export identity '+r['export'])
    return '\n\n'.join(lines)+'\n'


def checkpoint(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size < 8*2**20,
            'Invalid private receipt')
    state = read(path)
    validate(state)
    return state


def publish(path, state):
    validate(state)
    require(state['status'] == 'completed', 'Incomplete attempt stays private')
    path.mkdir(parents=True)
    write(path/'receipt.json', state)
    (path/'summary.md').write_text(summary(state))
    write(path/'manifest.json', {n: sha(path/n) for n in ('receipt.json','summary.md')})
    verify(path)


def verify(path):
    path = Path(path)
    require(not path.is_symlink() and {p.name for p in path.iterdir()} ==
            {'receipt.json','summary.md','manifest.json'} and all(
                p.is_file() and not p.is_symlink() and p.stat().st_size < 8*2**20 for p in path.iterdir()),
            'Unexpected or oversized bundle')
    require(read(path/'manifest.json') == {n: sha(path/n) for n in ('receipt.json','summary.md')},
            'Bundle integrity drift')
    state = read(path/'receipt.json')
    validate(state)
    require((path/'summary.md').read_text() == summary(state), 'Summary drift')
    return state
