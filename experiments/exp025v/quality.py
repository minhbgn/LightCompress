"""V2-A/B/C. One private, offline, batch-one suite per attempt."""
from collections import defaultdict
import hashlib
import string
from statistics import mean
from .contracts import ARMS, SUITES, canonical, digest, identity, require

METRICS = dict(zip(SUITES, ('normalized_exact_pct', 'strict_circular_pct', 'mme_points',
                            'pope_f1_pct', 'textvqa_consensus_pct')))
CATEGORIES = ('existence', 'count', 'position', 'color', 'posters', 'celebrity', 'scene',
              'landmark', 'artwork', 'OCR', 'commonsense_reasoning', 'numerical_calculation',
              'text_translation', 'code_reasoning')


def validate(data, suite):
    rows = data['rows']
    require(data['suite'] == suite and suite in SUITES and rows
            and identity(data['source']) and identity(data['template'])
            and 1 <= data['limit'] <= 256 and data['scope'] in ('pilot', 'full')
            and len(rows) == data['count'] == len(set(r['id'] for r in rows)), 'Invalid suite')
    groups = defaultdict(list)
    for row in rows:
        require(identity(row['media']) and row['prompt'].count('<image>') == 1, 'Bad case')
        if suite in ('mme', 'mmbench_en_dev'):
            groups[row['group']].append(row)
        if suite in ('mme', 'pope'):
            require(row['answer'] in ('yes', 'no'), 'Expected binary answer')
        if suite == 'textvqa_val':
            require(len(row['answers']) == 10 and all(isinstance(x, str) for x in row['answers']),
                    'Expected ten VQA references')
        if suite == 'gqa':
            require(isinstance(row['answer'], str), 'Missing target')
    for group in groups.values():
        require(len({r['media'] for r in group}) == 1, 'Mixed media in group')
        if suite == 'mme':
            require(len(group) == 2 and group[0]['category'] == group[1]['category']
                    and group[0]['category'] in CATEGORIES, 'Incomplete MME pair')
        else:
            n = group[0]['options']
            require(2 <= n <= 5 and sorted(r['rotation'] for r in group) == list(range(n))
                    and all(r['options'] == n for r in group)
                    and sorted(r['answer'] for r in group) == list('ABCDE'[:n]),
                    'Incomplete MMBench rotations')
    if suite == 'mme' and data['scope'] == 'full':
        require(set(r['category'] for r in rows) == set(CATEGORIES), 'Missing MME category')


def metric(suite, rows, answers):
    pairs = list(zip(rows, answers, strict=True))
    if suite == 'gqa':
        normalize = lambda x: x.strip().lower().translate(str.maketrans('', '', string.punctuation))
        return 100*mean(normalize(r['answer']) == normalize(a) for r, a in pairs)
    if suite == 'mmbench_en_dev':
        groups = defaultdict(list)
        for row, answer in pairs:
            groups[row['group']].append(answer.strip().upper() == row['answer'])
        return 100*mean(all(values) for values in groups.values())
    if suite == 'mme':
        from lmms_eval.tasks.mme.utils import mme_process_results, mme_aggregate_results
        records = [next(iter(mme_process_results(dict(r, question_id=r['group']), [a]).values()))
                   for r, a in pairs]
        return mme_aggregate_results(records)
    if suite == 'pope':
        from lmms_eval.tasks.pope.utils import pope_process_results, pope_aggregate_f1_score
        return 100*pope_aggregate_f1_score([
            pope_process_results(dict(r, question_id=r['id']), [a])['pope_f1_score'] for r, a in pairs])
    require(suite == 'textvqa_val', 'Unsupported suite')
    from lmms_eval.tasks.textvqa.utils import textvqa_process_results
    return 100*mean(textvqa_process_results(dict(r, question_id=r['id'], answers=r['answers'][:]),
                                           [a])['exact_match'] for r, a in pairs)


def evaluate(hf, processor, model, arm, modules, data, suite, private, emit):
    from .llava_adapter import fastv, gate, greedy, prepare
    validate(data, suite)
    prune = arm.endswith('fastv')
    answers, records = [], []
    inputs = hashlib.sha256()
    with (private/'predictions.jsonl').open('xb') as output:
        for i, row in enumerate(data['rows']):
            batch, g = prepare(hf, processor, model, row, prune)
            inputs.update(g['input'].encode())
            if i == 0:
                gate(hf, batch, g, prune, modules)
            with fastv(hf, g, prune):
                ids, cutoff = greedy(hf, batch, g, data['limit'])
            answer = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            output.write(canonical(dict(id=row['id'], ids=ids, prediction=answer)) + b'\n')
            output.flush()
            answers.append(answer)
            records.append([len(ids), int(cutoff)])
            if (i+1) % 100 == 0:
                emit(dict(completed=i+1))
    return dict(suite=suite, arm=arm, scope=data['scope'], count=len(answers),
                inputs=inputs.hexdigest(), manifest=digest(data), keep=g['keep'],
                metric=METRICS[suite], value=metric(suite, data['rows'], answers),
                lengths=records, cutoffs=sum(x[1] for x in records),
                predictions=digest(answers), limit=data['limit'])


def summarize(cells):
    require(len(cells) == len(SUITES)*len(ARMS), 'Need exactly 30 cells per model and mode')
    values, identities, exports = {}, {}, {}
    for cell in cells:
        r = cell['result']
        arm, suite = r['arm'], r['suite']
        require(r['scope'] == 'full' and arm in ARMS and suite in SUITES
                and r['metric'] == METRICS[suite] and (arm, suite) not in values, 'Bad matrix cell')
        for key, value in [('model', cell['model_id']), ('mode', cell['mode']),
                           ('source', cell['source']), ('environment', cell['packages']),
                           (suite, (r['manifest'], r['inputs'], r['count']))]:
            require(identities.setdefault(key, value) == value, 'Unmatched controls')
        if arm.startswith(('sq', 'gptq')):
            method = arm.split('_')[0]
            require(exports.setdefault(method, cell['export']) == cell['export'], 'Different exports')
        values[arm, suite] = r['value']
    require(all(values['base', s] > 0 for s in SUITES), 'Zero baseline')
    return {arm: dict(scores={s: values[arm, s] for s in SUITES},
                      relative=100*mean(values[arm, s]/values['base', s] for s in SUITES),
                      delta={s: values[arm, s]-values['fastv' if arm.endswith('_fastv')
                                                        else 'base', s] for s in SUITES})
            for arm in ARMS}
