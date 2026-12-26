"""Inventory without importing Torch, LLMC, loading weights or probing the GPU."""
import importlib.metadata as md
import platform
import json
import sys
from .contracts import HERE, digest, require, sha


def constraints(role):
    require(role in ('export', 'vllm085'), 'Unknown environment')
    lines = (HERE/'environments'/f'{role}.constraints.txt').read_text().splitlines()
    return dict(line.split('==') for line in lines if line and not line.startswith('#'))


def assess(role, versions, python):
    needed = constraints(role)
    errors = [p for p, expected in needed.items() if versions.get(p) != expected]
    errors += [p for p in ('accelerate', 'safetensors', 'pillow', 'numpy', 'loguru', 'psutil') if not versions.get(p)]
    if role == 'export':
        errors += [p for p in ('easydict', 'datasets', 'lmms-eval') if not versions.get(p)]
    if not python.startswith('3.11.'):
        errors.append('python')
    return sorted(errors)


def scorer_identity():
    # Do not export a package's private origin URL or credentials.
    dist = md.distribution('lmms-eval')
    provenance = json.loads(dist.read_text('direct_url.json') or '{}')
    commit = provenance.get('vcs_info', {}).get('commit_id')
    require(commit == 'f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6',
            'Install the reviewed lmms-eval commit with VCS provenance for scoring')
    files = ('mme/utils.py', 'pope/utils.py', 'textvqa/utils.py', '_task_utils/vqa_eval_metric.py')
    return dict(commit=commit, files={n: sha(dist.locate_file('lmms_eval/tasks/'+n)) for n in files})


def inventory(role):
    packages = {d.name.lower().replace('_', '-'): d.version for d in md.distributions() if d.name}
    python = platform.python_version()
    errors = assess(role, packages, python)
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        errors.append('platform')
    return dict(role=role, python=python, platform=platform.platform(),
                versions={k: packages.get(k) for k in constraints(role)},
                package_digest=digest(packages), errors=errors, gpu_verified=False)
