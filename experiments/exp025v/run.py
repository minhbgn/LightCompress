"""Offline preview and verification, explicit local-machine execution only."""
import argparse
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import signal

from . import evidence
from .contracts import HERE, ROOT, MODELS, canonical, digest, matrix, read, require, write
from .environment import inventory, scorer_identity
from .quality import summarize
from .workflow import plan, worker


def smi(gpu, query):
    return subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-'+query, '--format=csv,noheader,nounits'],
        text=True, timeout=5).strip()


def device(gpu):
    uuid, name, driver, used, total = smi(gpu, 'gpu=uuid,name,driver_version,memory.used,memory.total').split(', ')
    return uuid, name, driver, int(used), int(total)


def available():
    import psutil
    size = psutil.virtual_memory().available
    root = Path('/sys/fs/cgroup')
    if (root/'memory.max').is_file():
        limit = (root/'memory.max').read_text().strip()
        if limit != 'max':
            size = min(size, int(limit)-int((root/'memory.current').read_text()))
    return size


def child(req, proposed, private, uuid):
    os.setsid()
    with (private/'private.log').open('xb') as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', TRITON_CACHE_DIR=str(private/'triton'),
                      TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_TELEMETRY='1')
    with (private/'progress.jsonl').open('xb') as progress:
        def emit(record):
            progress.write(canonical(record)+b'\n')
            progress.flush()
        result = worker(req, proposed, private, emit)
    require(plan(req)['source'] == proposed['source'], 'Source drift during attempt')
    write(private/'result.json', dict(plan=proposed, device=result))


def checkout(path):
    def git(*args):
        return subprocess.check_output(['git','--no-optional-locks','-C',str(path),*args],text=True).strip()
    return dict(head=git('rev-parse','HEAD'), dirty=bool(git('status','--porcelain')))


def run(args):
    import psutil
    req = read(args.request)
    proposed = plan(req)
    require(digest(proposed) == args.digest and sorted(proposed['required']) == sorted(args.approve),
            'Review the exact preview and provide the applicable approvals')
    env = inventory(proposed['role'])
    require(not env['errors'] and os.environ.get('TRITON_INTERPRET','0') == '0'
            and args.gpu >= 0, 'Environment mismatch or invalid GPU')
    if req['stage'] == 'quality':
        env['scorer'] = scorer_identity()
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    uuid, name, driver, used, total = device(args.gpu)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        require(uuid in visible.split(',') or str(args.gpu) in visible.split(','), 'GPU outside assignment')
    require(('4090' in name if req.get('q8') else 'A100' in name and 39000 <= total <= 42000)
            and not smi(uuid, 'compute-apps=pid') and used < .1*total
            and available() > 52*2**30, 'Device unavailable or insufficient host memory')
    os.umask(0o077)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+req['stage']
    private = HERE/'outputs'/name
    private.mkdir(parents=True)
    write(private/'request.json', req)
    if getattr(args, 'batch_record', None):
        write(args.batch_record, dict(attempt=name))
    print(f'Private attempt {private}', flush=True)
    state = dict(plan=proposed, reviewed_digest=args.digest, environment=env, driver=driver, gpu_id=digest(uuid),
                 checkout=checkout(ROOT), status='failed', sampled_device_mib=0, host_peak=0)
    if req['stage'] == 'compare':
        state.update(parent=checkout(ROOT.parents[1]), grace=checkout(ROOT.parent/'GRACE'))
    proc = multiprocessing.get_context('spawn').Process(target=child, args=(req,proposed,private,uuid))
    start = monotonic()
    proc.start()
    try:
        process = psutil.Process(proc.pid)
        while proc.is_alive():
            if monotonic()-start > 60*req['minutes']:
                state['status'] = 'timeout'
                break
            ids = {proc.pid}
            rss = 0
            try:
                for p in [process, *process.children(recursive=True)]:
                    ids.add(p.pid)
                    rss += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
            state['host_peak'] = max(state['host_peak'], rss)
            used = device(uuid)[3]
            state['sampled_device_mib'] = max(state['sampled_device_mib'], used)
            if (used > .9*total or rss > 48*2**30 or available() < 4*2**30
                    or set(map(int, smi(uuid,'compute-apps=pid').splitlines())) - ids):
                state['status'] = 'resource_stop'
                break
            proc.join(1)
        if monotonic()-start > 60*req['minutes'] and state['status'] == 'failed':
            state['status'] = 'timeout'
        if proc.exitcode == 0 and state['status'] == 'failed':
            state.update(read(private/'result.json'))
            state['status'] = 'completed'
    except KeyboardInterrupt:
        state['status'] = 'interrupted'
    finally:
        if proc.is_alive():
            try:
                if os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    if os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
            except ProcessLookupError:
                pass
        proc.join()
        state.update(seconds=monotonic()-start, exit_code=proc.exitcode)
        out = private/'receipt.json'
        write(out, state)
        print('Private receipt', out, flush=True)
        evidence.checkpoint(out)
    require(state['status'] == 'completed', 'Attempt stopped. Inspect preserved private logs.')


def load_attempt(path):
    return evidence.checkpoint(path) if path.is_file() else evidence.verify(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('inventory').add_argument('role', choices=['export','vllm085'])
    sub.add_parser('matrix').add_argument('model', choices=['v15-7','v15-13'])
    sub.add_parser('verify').add_argument('folder', type=Path)
    sub.add_parser('summarize').add_argument('folders', nargs=30, type=Path)
    assets = sub.add_parser('assets')
    assets.add_argument('model', choices=MODELS)
    assets.add_argument('root')
    assets.add_argument('revision')
    sub.add_parser('preview').add_argument('request', type=Path)
    job = sub.add_parser('execute')
    job.add_argument('request', type=Path)
    job.add_argument('--gpu', type=int, required=True)
    job.add_argument('--digest', required=True)
    job.add_argument('--approve', nargs='+', required=True)
    job.add_argument('--batch-record', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == 'execute':
        return run(args)
    if args.action == 'preview':
        proposed = plan(read(args.request))
        result = dict(plan=proposed, digest=digest(proposed), run_authorized=False)
    elif args.action == 'inventory':
        result = inventory(args.role)
    elif args.action == 'matrix':
        result = matrix(args.model)
    elif args.action == 'assets':
        from .assets import inspect
        result = inspect(args.model,args.root,args.revision)[1]
    elif args.action == 'verify':
        result = evidence.summary(load_attempt(args.folder))
    else:
        cells = []
        for path in args.folders:
            state = load_attempt(path)
            require(state['status'] == 'completed' and state['plan']['stage'] == 'quality',
                    'Expected complete quality cells')
            cells.append(dict(state['plan'], result=state['device']['result'],
                              packages=digest([state['environment'], state['driver'],
                                               state['plan'].get('binary')])))
        result = summarize(cells)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
