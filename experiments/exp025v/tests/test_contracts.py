from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from .. import assets, contracts as c, environment, evidence, quality, workflow
from ..summary import ratios

H = 'f'*64


def state(stage):
    plan = dict(contract='exp025v_adapted_v1', stage=stage, request=H, source=H,
                model='next7', required=['gpu'], role='vllm085')
    return dict(plan=dict(plan, binary=H), reviewed_digest=c.digest(plan), exit_code=0,
                status='completed', environment=dict(package_digest=H, errors=[]), seconds=1,
                device=dict(total=1000, peak=500, reserved=600, limit=900, capability=[8,0]))


class Contracts(TestCase):
    def test_matrix(self):
        for m in ('v15-7','v15-13'):
            cells = c.matrix(m)
            self.assertEqual(len(cells), 30)
            self.assertEqual(sum(x['keep'] == 192 for x in cells), 15)
        with self.assertRaises(ValueError):
            c.matrix('next7')

    def test_versions(self):
        d = dict(environment.constraints('vllm085'), accelerate='1', safetensors='1', pillow='1', numpy='1', loguru='1', psutil='1')
        self.assertFalse(environment.assess('vllm085',d,'3.11.1'))
        d['torch'] = '2.5.1+cu121'
        self.assertIn('torch', environment.assess('vllm085',d,'3.11.1'))

    def test_approvals(self):
        with mock.patch.object(workflow, 'sources', return_value={}):
            req = dict(stage='quality', minutes=1, root='x', model='v15-13', revision='a'*40,
                       model_id=H, input='absent', input_sha=H, arm='sq_fastv', mode='packed',
                       folder='absent', export=H, suite='mme')
            self.assertEqual(workflow.plan(req)['required'], ['gpu','13b','scoring'])
            for bad in [dict(req, method='gptq'), dict(req, mode='auto'), dict(req, model='next7'),
                        dict(stage='probe', minutes=16), dict(req, export='')]:
                with self.assertRaises(ValueError):
                    workflow.plan(bad)

    def test_geometry(self):
        g = c.geometry(list(range(35, 35+2487)), 2600, 'next7', True)
        self.assertEqual(g['keep'], 1243)
        self.assertEqual(c.cache_lengths(g, 6, 2), [2602]*4+[1358]*2)
        self.assertEqual(c.geometry(list(range(4,580)),590,'v15-7',True)['keep'], 192)

    def test_bad_span(self):
        for idx in ([], [1,2,4], [7,8,9], [1,2,3]):
            with self.assertRaises(ValueError):
                c.geometry(idx,10,'v15-7',True)

    def test_mme(self):
        row = dict(image='file', media=H, prompt='<image>', category='OCR', answer='yes', group=1)
        data = dict(scope='pilot', suite='mme', source=H, template=H, limit=12, count=2,
                    rows=[dict(row,id=1),dict(row,id=2)])
        quality.validate(data,'mme')
        with self.assertRaises(ValueError):
            quality.validate(dict(data, scope='full'),'mme')
        with self.assertRaises(ValueError):
            quality.validate(dict(data, rows=data['rows'][:1],count=1),'mme')

    def test_rotations(self):
        rows = [dict(id=i, rotation=i, options=4, media=H, group='a', prompt='<image>', answer=a)
                for i,a in enumerate('BCDA')]
        data = dict(scope='pilot', suite='mmbench_en_dev', source=H, template=H, limit=12,
                    count=4, rows=rows)
        quality.validate(data,data['suite'])
        rows[1]['rotation'] = 0
        with self.assertRaises(ValueError):
            quality.validate(data,data['suite'])

    def test_aggregation(self):
        cells = []
        for row in c.matrix('v15-13'):
            suite = row['suite']
            r = dict(row, scope='full', manifest=H, inputs=H, count=8, metric=quality.METRICS[suite],
                     value=(1800 if suite == 'mme' else 50)*(1 if row['arm']=='base' else .95))
            cells.append(dict(model_id=H, mode='packed', source=H, packages=H, export=H, result=r))
        self.assertEqual(quality.summarize(cells)['sq']['relative'],95)
        for key in ['inputs','metric','scope']:
            bad = deepcopy(cells)
            bad[-1]['result'][key] = 'different'
            with self.assertRaises(ValueError):
                quality.summarize(bad)
        with self.assertRaises(ValueError):
            quality.summarize(cells[:-1])

    def test_snapshot(self):
        with TemporaryDirectory() as d:
            root = Path(d)/'llava-v1.6-vicuna-7b-hf'/('a'*40)
            root.mkdir(parents=True)
            c.write(root/'config.json',dict(model_type='llava_next',text_config={'model_type':'llama'},
                    vision_config=dict(image_size=336,patch_size=14),vision_feature_select_strategy='default'))
            for name in ['processor_config','preprocessor_config','tokenizer_config','tokenizer']:
                c.write(root/(name+'.json'),{})
            with self.assertRaises(ValueError):
                assets.inspect('next7',d,'a'*40)
            (root/'model.safetensors').write_bytes(b'fixture')
            self.assertTrue(c.identity(assets.inspect('next7',d,'a'*40)[1]['identity']))

    def test_probe_coverage(self):
        s = state('probe')
        s['device']['result'] = dict(binary=H, disassembly=H, rows=[
            dict(shape=list(x), dtype=t, exact=True, kernel=H, trace=H, gemm=[1]*7, conversion=[2]*7,
                 complete=[3]*7) for t in ('torch.float16','torch.bfloat16') for x in c.probe_shapes()])
        evidence.validate(s)
        s['plan']['request'] = 'a'*64
        with self.assertRaises(ValueError):
            evidence.validate(s)
        s['plan']['request'] = H
        s['device']['result']['rows'].pop()
        with self.assertRaises(ValueError):
            evidence.validate(s)

    def test_ladder(self):
        s = state('ladder')
        rows = []
        for arm in c.stages():
            g = dict(input=H, visual=2448, start=2, text=15, keep=1224 if 'fastv' in arm else 2448)
            sample = dict(vision=5, llm=10, total=17, remaining=2, wall=18,
                          peak=500, reserved=600, kv=50, resident=400, parameters=300, buffers=100, other=50)
            rows.append(dict(arm=arm, setup=1, geometry=g, vision_int8=0, samples=[sample]*7,
                             projections=224 if arm.startswith('sq') else 0))
        s['device']['result'] = dict(rows=rows, ratios=ratios(rows), q8=False)
        evidence.validate(s)
        rows[1]['samples'][0]['kv'] = 49
        with self.assertRaises(ValueError):
            evidence.validate(s)

    def test_failed_and_tamper(self):
        with TemporaryDirectory() as d:
            s = state('probe')
            s.pop('device')
            s['status'] = 'timeout'
            path = Path(d)/'bundle'
            c.write(Path(d)/'receipt.json',s)
            self.assertEqual(evidence.checkpoint(Path(d)/'receipt.json'),s)
            with self.assertRaisesRegex(ValueError, 'stays private'):
                evidence.publish(path,s)
            self.assertFalse(path.exists())
            # Old partial bundles remain verifiable.
            path.mkdir()
            c.write(path/'receipt.json',s)
            (path/'summary.md').write_text(evidence.summary(s))
            c.write(path/'manifest.json',{n:c.sha(path/n) for n in ('receipt.json','summary.md')})
            self.assertEqual(evidence.verify(path),s)
            (path/'summary.md').write_text('tamper')
            with self.assertRaises(ValueError):
                evidence.verify(path)

    def test_prepare_rotations(self):
        from ..prepare import build
        with TemporaryDirectory() as d:
            img = Path(d)/'fixture'
            img.write_bytes(b'fixture')
            source = dict(suite='mmbench_en_dev', scope='pilot', limit=8, rows=[
                dict(id='1', image=str(img), question='Q', choices=['x','y','z'], answer='B')])
            data = build(source, '<image>{question}', [c.sha(img)])
            self.assertEqual([r['answer'] for r in data['rows']], ['B','A','C'])
            with self.assertRaises(ValueError):
                build(source, '<image>{question}', [H])

    def test_all_stages_preview(self):
        common = dict(model='v15-7', revision='b'*40, root='absent', model_id=H,
                      input='absent', input_sha=H, minutes=1)
        with mock.patch.object(workflow, 'sources', return_value={}):
            for req in [dict(common, stage='export', method='gptq'),
                        dict(common, stage='geometry'),
                        dict(common, stage='parity', method='sq', folder='absent', export=H),
                        dict(common, stage='ladder', model='next7', folder='absent', export=H, q8=False),
                        dict(stage='probe', minutes=1)]:
                self.assertEqual(workflow.plan(req)['stage'], req['stage'])
            for model in ('v15-7','v15-13'):
                for cell in c.matrix(model):
                    cell.pop('keep')
                    for mode in ('packed','simulated'):
                        req = dict(common, **cell, mode=mode, stage='quality')
                        if workflow.method_for(req):
                            req.update(export=H,folder='absent')
                        self.assertIn('scoring',workflow.plan(req)['required'])

    def test_declared_partial_evidence(self):
        s = state('geometry')
        s['status'] = 'interrupted'
        with self.assertRaises(ValueError):
            evidence.validate(s)

    def test_duplicates_rejected(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'example.json'
            path.write_text('{"minutes":1,"minutes":100}')
            with self.assertRaises(ValueError):
                c.read(path)
