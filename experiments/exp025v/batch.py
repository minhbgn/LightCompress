"""One foreground command per A100 phase. Workers keep their original isolation."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

from . import evidence
from .contracts import (HERE, ROOT, SUITES, digest, identity, matrix, read, require,
                        sha, sources, write)
from .quality import summarize, validate
from .workflow import JOINT, KERNEL, method_for, plan

REPORTS = ROOT/'reports'/'exp025v'
PRIVATE = HERE/'outputs'
RUNNER = 'experiments.exp025v.run'
PHASES = ('v0', 'v1', 'v2')


def schedule(phase, models, modes):
    """Deterministic ordering also used to replay the public group index."""
    require(phase in PHASES, 'Unknown phase')
    if phase == 'v0':
        require(models == modes == [], 'V0 accepts no models')
        return [dict(stage='probe'), dict(stage='compare')]
    if phase == 'v1':
        require(models == ['next7'] and modes == [], 'V1 requires NeXT')
    else:
        require(models in (['v15-7'], ['v15-7','v15-13']) and
                modes in (['packed'], ['simulated'], ['packed','simulated']), 'Invalid V2 scope')
    jobs = []
    for model in models:
        jobs.append(dict(stage='geometry', model=model))
        for method in (['sq'] if phase == 'v1' else ['sq','gptq']):
            for stage in ('export','parity'):
                jobs.append(dict(stage=stage, model=model, method=method))
        if phase == 'v1':
            jobs.append(dict(stage='ladder', model=model, q8=False))
        for mode in modes:
            jobs.append(dict(stage='quality', model=model, mode=mode, scope='pilot',
                             arm='base', suite='gqa'))
            for cell in matrix(model):
                cell.pop('keep')
                jobs.append(dict(cell, stage='quality', mode=mode, scope='full'))
    return jobs


def layout(phase, config):
    if phase == 'v0':
        require(config == {}, 'V0 needs no config')
        return [], [], dict(probe=15, compare=15)
    require(set(config) == {'root','models','minutes','modes'} and
            Path(config['root']).is_absolute(), 'Check phase config and absolute model root')
    models = sorted(config['models'], key=lambda m: m == 'v15-13')
    modes = config['modes']
    schedule(phase, models, modes)
    for model in models:
        spec = config['models'][model]
        require(set(spec) == {'model_id','revision'} and identity(spec['model_id'])
                and re.fullmatch('[a-f0-9]{40}',spec['revision']), 'Check model identity')
    minutes = config['minutes']
    require(set(minutes) == ({'export','parity'} if phase == 'v1'
                              else {'export','parity','pilot','full'})
            and all(type(v) is int and v > 0 for v in minutes.values()), 'Check worker ceilings')
    return models, modes, dict(minutes, geometry=20, ladder=30)


def input_name(job):
    if job['stage'] in ('probe','compare'):
        return None
    if job['stage'] == 'quality':
        return job['scope']+'/'+job['suite']+'.json'
    stem = job['method'] if job['stage'] == 'export' else 'image'
    return job['model']+'/'+stem+'.json'


def permissions(phase, models):
    words = ['gpu']
    if phase != 'v0':
        words.append('calibration')
    if phase == 'v2':
        words.append('scoring')
    if 'v15-13' in models:
        words.append('13b')
    return words


def request(job, group, config, base, exports):
    req = dict(job)
    key = req.pop('scope', job['stage'])
    req['minutes'] = group['minutes'][key]
    name = input_name(job)
    if name:
        req.update(config['models'][job['model']], root=config['root'],
                   input=str(base/name), input_sha=group['inputs'][name])
    method = method_for(req)
    if method and job['stage'] != 'export':
        attempt, receipt = exports[job['model'],method]
        req.update(folder=str(PRIVATE/attempt/'delta'), export=receipt)
    return req


def preflight(interpreters, modes):
    packages = {}
    for role, exe in interpreters.items():
        command = [exe,'-B','-m',RUNNER,'inventory',role]
        env = json.loads(subprocess.check_output(command, text=True))
        print(role, env, flush=True)
        require(not env['errors'], 'Incomplete environment')
        subprocess.run([exe,'-m','pip','check'], check=True)
        if ('packed' if role == 'vllm085' else 'simulated') in modes:
            code = 'from experiments.exp025v.environment import scorer_identity; scorer_identity()'
            subprocess.run([exe,'-B','-c',code], check=True)
        packages[role] = env['package_digest']
    return packages


def bind_inputs(base, jobs):
    bound = {}
    for job in jobs:
        name = input_name(job)
        if not name or name in bound:
            continue
        path = base/name
        bound[name] = sha(path)
        if job['stage'] == 'quality':
            data = read(path)
            require(data['scope'] == job['scope'], 'Wrong pilot/full file')
            validate(data, job['suite'])
            print(name, data['count'], 'items, token limit', data['limit'])
    return bound


def make_group(phase, config, base, packages):
    models, modes, minutes = layout(phase, config)
    jobs = schedule(phase, models, modes)
    files = sources()
    joint = dict(files, joint=sha(JOINT), triton=sha(KERNEL)) if phase == 'v0' else None
    return dict(format='exp025v_group_v2', phase=phase, models=models, modes=modes,
                minutes=minutes, config=digest(config), packages=packages,
                source=digest(files), compare_source=digest(joint) if joint else None,
                inputs=bind_inputs(base, jobs))


def check_step(group, job, state, exports, shared):
    p = state['plan']
    result = state['device']['result']
    stage = job['stage']
    model = job.get('model')
    name = input_name(job)
    method = method_for(job)
    role = 'export' if stage == 'export' or job.get('mode') == 'simulated' else 'vllm085'
    require(state['status'] == 'completed' and p['stage'] == stage and p['model'] == model
            and p['mode'] == job.get('mode','packed') and p['method'] == method
            and p['minutes'] == group['minutes'][job.get('scope',stage)]
            and p['source'] == group['compare_source' if stage == 'compare' else 'source']
            and p['input_sha'] == group['inputs'].get(name)
            and p['role'] == role and state['environment']['package_digest'] == group['packages'][role]
            and state['device']['capability'] == [8,0], 'Unexpected worker result')
    def match(key, value):
        require(shared.setdefault(key,value) == value, 'Changed group identity '+str(key))
    match('hardware', (state['gpu_id'], state['driver']))
    if role == 'vllm085':
        match('extension', p['binary'])
    if model:
        match(model, (p['model_id'],p['revision']))
    if stage in ('geometry','parity','ladder'):
        match(('image',model), result['rows'][0]['geometry']['input'])
    if method and stage != 'export':
        require(exports[model,method][1] == p['export'], 'Export substitution')
    if stage == 'quality':
        require(result['scope'] == job['scope'] and p['suite'] == job['suite']
                and p['arm'] == job['arm'], 'Unexpected quality cell')
        match((model,name), (result['manifest'],result['inputs'],result['count']))
    if stage == 'export':
        match(('exclusions',model), result['excluded'])


def display(state):
    p, d = state['plan'], state['device']
    result = d['result']
    print(evidence.summary(state).strip(), flush=True)
    print(f"Peak {d['peak']/2**30:.2f} GiB, device sample {state['sampled_device_mib']} MiB")
    if p['stage'] == 'probe':
        print(len(result['rows']), 'verified cases, extension', p['binary'])
    if p['stage'] in ('geometry','parity'):
        for row in result['rows']:
            g = row['geometry']
            print(row['mode'], g['keep'], '/', g['visual'], 'grid', g.get('grid','single'),
                  'quantized projections', row['projections'], 'max/mean absolute error',
                  row['max_abs'], row['mean_abs'], 'same top-1', row['same_top1'])
    if p['stage'] == 'ladder':
        print('Arm medians in ms and peak allocated GiB')
        for row in result['rows']:
            samples = row['samples']
            times = {k:round(median(s[k] for s in samples),3)
                     for k in ('vision','llm','total','wall')}
            print(row['arm'], times, round(max(s['peak'] for s in samples)/2**30,3))
    if p['stage'] == 'export':
        print(result['samples'], 'samples,', result['tokens'], 'tokens,', len(result['folds']), 'SQ folds')
    if p['stage'] == 'quality':
        print(result['count'], 'items,', round(state['seconds']/result['count'],3), 's/item including setup')


def confirm(word):
    if not sys.stdin.isatty() or input(f'Type {word} to continue, otherwise stop > ').strip() != word:
        raise SystemExit('Stopped at manual review. No next worker started.')


def checkpoint(job):
    if job.get('model') == 'v15-13' and job['stage'] == 'geometry':
        print('Review 7B matrices, cost and independent 13B authorization.')
        confirm('13b')
    if job['stage'] == 'ladder' or job.get('scope') == 'pilot':
        print('Review geometry, export and parity above before proceeding.')
        confirm('ladder' if job['stage'] == 'ladder' else 'pilot-'+job['mode'])
    if job.get('scope') == 'full' and job['arm'] == 'base' and job['suite'] == SUITES[0]:
        print('Review the pilot, scoring and remaining 30-cell allocation for this model and mode.')
        confirm('full-'+job['mode'])


def launch(req, proposed, interpreter, gpu, work, hardware=None):
    if hardware is not None:
        from .run import device
        uuid, _, driver, _, _ = device(gpu)
        require(hardware == (digest(uuid), driver), 'Assigned GPU or driver changed before dispatch')
    write(work/'request.json', req)
    record = work/'record.json'
    subprocess.run([interpreter,'-B','-m',RUNNER,'execute',str(work/'request.json'),
                    '--gpu',str(gpu),'--digest',digest(proposed),'--batch-record',str(record),
                    '--approve',*proposed['required']], check=True)
    return read(record)['attempt']


def process(folder, group, execute=None, deadline=None):
    """Verify a contiguous prefix. Only an explicit launch may extend it."""
    jobs = schedule(group['phase'], group['models'], group['modes'])
    legacy = group['format'] == 'exp025v_group_v1'
    private = not legacy and folder.absolute().parent == PRIVATE
    require((legacy or group['format'] == 'exp025v_group_v2') and not folder.is_symlink()
            and all(not (folder/name).is_symlink() for name in ('workers','group.json','complete.json')),
            'Invalid group')
    entries = sorted(folder.glob('step-*.json'))
    complete = folder/'complete.json'
    require(len(entries) <= len(jobs) and
            [f.name for f in entries] == [f'step-{i:03}.json' for i in range(len(entries))]
            and (not complete.exists() or len(entries) == len(jobs)), 'Broken group sequence')
    exports, shared, links, summaries = {}, {}, [], {}
    cells = defaultdict(list)
    seconds = 0.
    for i, job in enumerate(jobs):
        ref = folder/f'step-{i:03}.json'
        prior = i < len(entries)
        if not prior and not execute:
            break
        print(f"[{i+1}/{len(jobs)}]", 'replay' if prior else 'start', *job.values(), flush=True)
        if execute:
            config, base, interpreters, gpu, scratch = execute
            req = request(job, group, config, base, exports)
            proposed = plan(req)
            expected_source = group['compare_source' if job['stage'] == 'compare' else 'source']
            require(proposed['source'] == expected_source, 'Source drift since phase review')
        if prior:
            require(not ref.is_symlink(), 'Invalid step link')
            link = read(ref)
            attempt = link['attempt']
        else:
            checkpoint(job)
            if deadline is not None:
                require(monotonic()+60*req['minutes'] <= deadline,
                        'Remaining allocation cannot fit the next ceiling. Inspect and resume later.')
            work = Path(mkdtemp(prefix=f'step-{i:03}-',dir=scratch))
            attempt = launch(req, proposed, interpreters[proposed['role']], gpu, work,
                             shared.get('hardware'))
        require(re.fullmatch(r'[0-9]{8}T[0-9]{6}_[0-9]{6}Z_'+job['stage'], attempt),
                'Invalid attempt identifier')
        bundle = (folder.parent if legacy or private else folder/'workers')/attempt
        require(not bundle.is_symlink(), 'Invalid attempt directory')
        print('Attempt', bundle, flush=True)
        state = evidence.checkpoint(bundle/'receipt.json') if private else evidence.verify(bundle)
        actual = (dict(attempt=attempt, manifest=sha(bundle/'manifest.json')) if legacy
                  else dict(attempt=attempt, receipt=sha(bundle/'receipt.json')))
        require(not prior or link == actual, 'Changed worker bundle')
        require(state['status'] == 'completed' and
                (not execute or state['reviewed_digest'] == digest(proposed)), 'Worker plan mismatch')
        check_step(group, job, state, exports, shared)
        seconds += state['seconds']
        display(state)
        p, result = state['plan'], state['device']['result']
        if job['stage'] == 'export':
            exports[job['model'],job['method']] = (attempt,result['export'])
        if job.get('scope') == 'full':
            key = job['model']+'-'+job['mode']
            cells[key].append(dict(p, result=result, packages=digest(
                [state['environment'],state['driver'],p.get('binary')])))
            if len(cells[key]) == 30:
                summaries[key] = summarize(cells[key])
                print(key, json.dumps(summaries[key],indent=2), flush=True)
        if not prior:
            write(ref,actual)
        links.append(actual)
    done = dict(group=digest(group), steps=digest(links), count=len(links),
                worker_seconds=seconds, matrices=summaries)
    if not legacy and not private:
        require(complete.is_file() and {f.name for f in folder.iterdir()} ==
                {'group.json', 'complete.json', 'workers', *(step.name for step in entries)}
                and {f.name for f in (folder/'workers').iterdir()} == {link['attempt'] for link in links},
                'Incomplete or unexpected report contents')
    if complete.exists():
        require(read(complete) == done, 'Group summary drift')
    elif execute:
        write(complete,done)
    status = 'Verified complete' if complete.exists() else 'Verified partial'
    print(f'{status} · {len(links)}/{len(jobs)} workers · {seconds:.1f} worker seconds · {folder}')
    return complete.exists()


def publish_group(folder):
    """Replay before and after packaging. Only a complete group becomes visible."""
    folder = folder.absolute()
    require(folder.parent == PRIVATE and not folder.is_symlink() and
            re.fullmatch(r'group_v[012]_[0-9]{8}T[0-9]{6}_[0-9]{6}Z', folder.name),
            'Expected a private phase group')
    group = read(folder/'group.json')
    target = REPORTS/folder.name
    require(not target.exists() and not target.is_symlink(), 'Report already exists')
    require(group['format'] == 'exp025v_group_v2' and folder.name.startswith('group_'+group['phase']+'_')
            and (folder/'complete.json').is_file(), 'Need a completed private group')
    with TemporaryDirectory(dir=folder) as tmp, redirect_stdout(None):
        require(process(folder, group), 'Incomplete group')
        stage = Path(tmp)/folder.name
        stage.mkdir()
        write(stage/'group.json', group)
        write(stage/'complete.json', read(folder/'complete.json'))
        for step in sorted(folder.glob('step-*.json')):
            link = read(step)
            attempt = link['attempt']
            require(re.fullmatch(r'[0-9]{8}T[0-9]{6}_[0-9]{6}Z_[a-z]+', attempt), 'Invalid attempt')
            state = evidence.checkpoint(PRIVATE/attempt/'receipt.json')
            evidence.publish(stage/'workers'/attempt, state)
            write(stage/step.name, link)
        require(process(stage, group), 'Incomplete staged group')
        REPORTS.mkdir(parents=True, exist_ok=True)
        stage.rename(target)
    print('Verified report', target, flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    sub.add_parser('publish').add_argument('folder', type=Path)
    sub.add_parser('inspect').add_argument('folder', type=Path)
    for phase in PHASES:
        command = sub.add_parser(phase)
        if phase != 'v0':
            command.add_argument('config', type=Path)
        command.add_argument('--preview',action='store_true')
        command.add_argument('--gpu',type=int)
        command.add_argument('--budget',type=int,help='Available minutes for this invocation')
        command.add_argument('--export-python',default=os.environ.get('EXP025V_EXPORT_PY'))
        command.add_argument('--approve',nargs='+',default=[])
        command.add_argument('--resume',type=Path)
    args = parser.parse_args()
    phase = args.action
    if phase == 'publish':
        publish_group(args.folder)
        return
    if phase == 'inspect':
        if not process(args.folder,read(args.folder/'group.json')):
            raise SystemExit(2)
        return
    base = args.config.resolve().parent if phase != 'v0' else None
    config = read(args.config) if base else {}
    models, modes, minutes = layout(phase,config)
    jobs = schedule(phase,models,modes)
    needed = permissions(phase,models)
    ceiling = sum(minutes[job.get('scope',job['stage'])] for job in jobs)
    print(phase, len(jobs), 'workers, summed worker ceiling', ceiling, 'min, approvals', *needed)
    for i, job in enumerate(jobs,1):
        print(i,*job.values(),minutes[job.get('scope',job['stage'])],'min',input_name(job) or '')
    if args.preview:
        return
    require((phase == 'v0' and args.budget is None) or (args.budget and args.budget > 0),
            'Supply a positive allocation in minutes')
    require(all(int(v['revision'],16) and int(v['model_id'],16)
                for v in config.get('models',{}).values()), 'Replace example snapshot identities')
    require(sorted(needed) == sorted(args.approve) and args.gpu is not None and args.gpu >= 0
            and args.export_python and Path(args.export_python).is_absolute() and sys.stdin.isatty(),
            'An interactive terminal, exact approvals, assigned GPU and export Python are required')
    require(ROOT == Path.cwd(), 'Run from LightCompress root')
    os.umask(0o077)
    interpreters = dict(vllm085=sys.executable, export=args.export_python)
    packages = preflight(interpreters,modes)
    group = make_group(phase,config,base,packages)
    print(json.dumps(group,indent=2))
    print('Check the config, inputs, worker ceilings and approvals. Phase digest',digest(group))
    if args.resume:
        folder = args.resume.absolute()
        require(folder.parent == PRIVATE and not folder.is_symlink()
                and read(folder/'group.json') == group, 'Resume requires identical group and inputs')
        require(not (folder/'complete.json').exists(), 'Already complete. Use inspect or publish.')
    else:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        folder = PRIVATE/f'group_{phase}_{stamp}'
    confirm('resume-'+phase if args.resume else phase)
    if not args.resume:
        folder.mkdir(parents=True)
        write(folder/'group.json',group)
    print('Group',folder,flush=True)
    scratch = folder/'work'
    scratch.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (scratch/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = monotonic()+60*args.budget if args.budget else None
        try:
            process(folder,group,(config,base,interpreters,args.gpu,scratch),deadline)
            folder = publish_group(folder)
        finally:
            print(f'Inspect from LLMC root with python -B -m experiments.exp025v.batch inspect '
                  f'{folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}',flush=True)


if __name__ == '__main__':
    main()
