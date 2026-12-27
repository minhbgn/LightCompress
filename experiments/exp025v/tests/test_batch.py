"""Run the foreground protocol on synthetic receipts. Never import a GPU backend."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from .. import batch as b, contracts as c, evidence, workflow
from ..quality import METRICS
from ..summary import ratios

H = 'f'*64


def result(p):
    stage = p['stage']
    rows = []
    if stage == 'probe':
        for dtype in ('torch.float16','torch.bfloat16'):
            for shape in c.probe_shapes():
                rows.append(dict(shape=list(shape), dtype=dtype, exact=True, kernel=H, trace=H,
                                 gemm=[1]*7, conversion=[2]*7, complete=[3]*7))
        return dict(rows=rows, disassembly=H, binary=H)
    if stage == 'compare':
        trials = {f'{k}x{n}':[dict(ms=[1]*7)] for k,n in c.SHAPES}
        arms = [(b,m,False) for m in ('gemm','independent','shared') for b in ('triton','cutlass')]
        arms.extend([('cutlass','independent',True), ('cutlass','shared',True)])
        for m in (512,*c.TAILS,1):
            for order in (0,1):
                for backend,mode,native in (arms[::-1] if order else arms):
                    rows.append(dict(m=m,order=order,backend=backend,mode=mode,native=native,ms=[1]*7))
        return dict(rows=rows,trials=trials,kernels=H)
    layers = c.MODELS[p['model']][1]
    if stage == 'export':
        folds = [dict(block=i,consumers=n) for i in range(layers) for n in (3,2)]
        return dict(samples=1,tokens=2,excluded=H,calibration=H,layers=layers,
                    export=c.digest([p['model'],p['method']]),folds=folds if p['method']=='sq' else [])
    if stage == 'quality':
        pilot = p['minutes'] == 15
        return dict(suite=p['suite'], arm=p['arm'], metric=METRICS[p['suite']], value=42,
                    scope='pilot' if pilot else 'full', inputs=H,manifest=H,predictions=H,
                    lengths=[[1,0]],limit=10,count=1,cutoffs=0,
                    keep=192 if p['arm'].endswith('fastv') else 576)
    modes = c.stages() if stage == 'ladder' else (
        ['original']*2 if stage == 'geometry' else ['simulated']*2+['packed']*2)
    for i,mode in enumerate(modes):
        prune = 'fastv' in mode if stage == 'ladder' else i%2
        g = c.geometry(list(range(1,577)),580,p['model'],prune)
        g['input'] = H
        n = 7*layers if stage == 'parity' or mode.startswith('sq') else 0
        sample = dict(vision=1,llm=2,total=4,remaining=1,wall=5,resident=30,kv=10,
                      peak=50,reserved=60,parameters=20,buffers=10,other=10)
        rows.append(dict(mode=mode,arm=mode,geometry=g,projections=n,setup=1,vision_int8=0,
                         max_abs=0,mean_abs=0,same_top1=True,samples=[sample]*7))
    return dict(rows=rows,ratios=ratios(rows) if stage=='ladder' else [],q8=False)


class Batch(TestCase):
    real_launch = staticmethod(b.launch)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.count = 0
        self.enterContext(mock.patch.object(b,'PRIVATE',self.root))
        self.enterContext(mock.patch.object(b,'REPORTS',self.root/'reports'))
        for item in (mock.patch.object(b,'sources',side_effect=dict),
                     mock.patch.object(workflow,'sources',side_effect=dict),
                     mock.patch.object(b,'confirm'), mock.patch.object(b,'launch',side_effect=self.fake),
                     redirect_stdout(StringIO())):
            self.enterContext(item)

    def setup_phase(self,phase):
        config = {} if phase=='v0' else c.read(c.HERE/'examples'/f'{phase}.json')
        self.packages = dict(export=H,vllm085=H)
        with mock.patch.object(b,'bind_inputs',side_effect=lambda _,jobs:
                {b.input_name(j):H for j in jobs if b.input_name(j)}):
            self.group = b.make_group(phase,config,self.root,self.packages)
        self.folder = self.root/f'group_{phase}_20261226T000000_000000Z'
        self.folder.mkdir()
        c.write(self.folder/'group.json',self.group)
        self.execute = config,self.root,self.packages,0,self.root

    def fake(self,req,p,interpreter,gpu,work,hardware):
        self.count += 1
        attempt = f'20261226T000000_{self.count:06}Z_'+p['stage']
        plan = dict(p,binary=H) if p['role']=='vllm085' else p
        state = dict(plan=plan,reviewed_digest=c.digest(p),driver='fixture',gpu_id=c.digest('device'),
                     environment=dict(errors=[],package_digest=H),seconds=1,sampled_device_mib=1,
                     exit_code=0,status='completed',device=dict(total=1000,limit=900,peak=50,
                     reserved=60,capability=[8,0],result=result(p)))
        (self.root/attempt).mkdir()
        c.write(self.root/attempt/'receipt.json',state)
        (self.root/attempt/'private.log').write_text('private fixture')
        return attempt

    def test_all_groups_and_replay(self):
        for phase,n in [('v0',2),('v1',4),('v2',134)]:
            self.setup_phase(phase)
            start = self.count
            self.assertTrue(b.process(self.folder,self.group,self.execute))
            self.assertTrue(b.process(self.folder,c.read(self.folder/'group.json')))
            self.assertEqual(self.count-start,n)
            report = b.publish_group(self.folder)
            self.assertTrue(b.process(report,c.read(report/'group.json')))
            self.assertEqual(len(list((report/'workers').iterdir())), n)
            self.assertFalse(list(report.rglob('private.log')))
            (report/'extra.log').write_text('unexpected')
            with self.assertRaisesRegex(ValueError,'report contents'):
                b.process(report,self.group)
            with self.assertRaisesRegex(ValueError,'already exists'):
                b.publish_group(self.folder)
        self.assertEqual(len(c.read(self.folder/'complete.json')['matrices']),4)
        prompts = [v.args[0] for v in b.confirm.call_args_list]
        self.assertEqual(prompts.count('13b'),1)
        self.assertEqual(prompts.count('full-packed'),2)
        self.assertEqual(prompts.count('full-simulated'),2)

    def test_stop_then_resume(self):
        self.setup_phase('v1')
        b.confirm.side_effect = ValueError('stop')
        with self.assertRaisesRegex(ValueError,'stop'):
            b.process(self.folder,self.group,self.execute)
        self.assertEqual(self.count,3)
        self.assertFalse(b.process(self.folder,self.group))
        b.confirm.side_effect = None
        b.process(self.folder,self.group,self.execute)
        self.assertEqual(self.count,4)
        self.assertEqual(b.launch.call_args.args[0]['export'],c.digest(['next7','sq']))
        self.assertIn('000002Z_export',b.launch.call_args.args[0]['folder'])

    def test_cli_round_trip(self):
        # Parse both CLIs. Replace every process launch, device query and worker with a fixture.
        from .. import run
        config = c.read(c.HERE/'examples/v1.json')
        config['models']['next7'] = dict(model_id=H,revision='a'*40)
        c.write(self.root/'v1.json',config)
        (self.root/'next7').mkdir()
        for stem in ['image','sq']:
            c.write(self.root/'next7'/(stem+'.json'),dict(fixture=stem))
        interpreters = []
        def run_worker(args):
            req = c.read(args.request)
            p = workflow.plan(req)
            self.assertEqual(c.digest(p),args.digest)
            self.assertEqual(args.approve,p['required'])
            self.assertEqual(args.gpu,2)
            attempt = self.fake(req,p,None,None,None,None)
            c.write(args.batch_record,dict(attempt=attempt))
        def subprocess_stub(cmd,check):
            self.assertTrue(check)
            self.assertEqual(cmd[1:4],['-B','-m',b.RUNNER])
            interpreters.append(cmd[0])
            with mock.patch.object(b.sys,'argv',cmd[3:]):
                run.main()
        for item in (mock.patch.object(b,'ROOT',Path.cwd()),
                     mock.patch.object(b.os,'umask'),
                     mock.patch.object(b.sys.stdin,'isatty',return_value=True),
                     mock.patch.object(b,'preflight',return_value=dict(vllm085=H,export=H)),
                     mock.patch.object(run,'device',return_value=('device','test','fixture',0,1)),
                     mock.patch.object(run,'run',side_effect=run_worker),
                     mock.patch.object(b.subprocess,'run',side_effect=subprocess_stub)):
            self.enterContext(item)
        b.launch.side_effect = self.real_launch
        b.confirm.side_effect = [None,ValueError('pause'),None,None]
        args = ['batch','v1',str(self.root/'v1.json'),'--gpu','2','--export-python','/fake/export',
                '--budget','150','--approve','gpu','calibration']
        with mock.patch.object(b.sys,'argv',args), self.assertRaisesRegex(ValueError,'pause'):
            b.main()
        folder, = self.root.glob('group_*')
        self.assertFalse(b.REPORTS.exists())
        with self.assertRaisesRegex(ValueError,'completed private group'):
            b.publish_group(folder)
        with mock.patch.object(b.sys,'argv',['batch','inspect',str(folder)]), self.assertRaises(SystemExit) as stop:
            b.main()
        self.assertEqual(stop.exception.code,2)
        with mock.patch.object(b.sys,'argv',args+['--resume',str(folder)]):
            b.main()
        with mock.patch.object(b.sys,'argv',['batch','inspect',str(folder)]):
            b.main()
        self.assertTrue((b.REPORTS/folder.name/'complete.json').is_file())
        self.assertFalse((b.REPORTS/folder.name/'work').exists())
        self.assertEqual(interpreters,[b.sys.executable,'/fake/export',b.sys.executable,b.sys.executable])

    def test_tamper_prevents_continuation(self):
        self.setup_phase('v0')
        b.launch.side_effect = [RuntimeError('failed')]
        with self.assertRaises(RuntimeError):
            b.process(self.folder,self.group,self.execute)
        self.assertEqual(b.launch.call_count,1)
        self.assertFalse(b.process(self.folder,self.group))
        b.launch.side_effect = self.fake
        b.process(self.folder,self.group,self.execute)
        with mock.patch.object(evidence, 'publish', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                b.publish_group(self.folder)
        self.assertFalse(b.REPORTS.exists())
        (self.root/'20261226T000000_000001Z_probe'/'receipt.json').write_text('tamper')
        with self.assertRaises(ValueError):
            b.process(self.folder,self.group)

        with self.assertRaises(ValueError):
            b.publish_group(self.folder)
        self.assertFalse(b.REPORTS.exists())

    def test_legacy_group_still_readable(self):
        self.setup_phase('v0')
        self.assertFalse(b.process(self.folder,dict(self.group,format='exp025v_group_v1')))

    def test_budget_and_scope(self):
        self.setup_phase('v1')
        with self.assertRaisesRegex(ValueError,'allocation'):
            b.process(self.folder,self.group,self.execute,deadline=0)
        b.launch.assert_not_called()
        with self.assertRaises(ValueError):
            b.schedule('v2',['v15-13'],['packed'])
        self.assertEqual(len(b.schedule('v2',['v15-7'],['packed'])),36)
        self.assertEqual(b.permissions('v2',['v15-7']),['gpu','calibration','scoring'])

    def test_wrong_pilot(self):
        (self.root/'pilot').mkdir()
        c.write(self.root/'pilot/gqa.json',dict(scope='full'))
        with self.assertRaisesRegex(ValueError,'pilot/full'):
            b.bind_inputs(self.root,[dict(stage='quality',scope='pilot',suite='gqa')])


class OperatorInterface(TestCase):
    def test_hardware_change_stops_before_launch(self):
        from .. import run
        with mock.patch.object(run,'device',return_value=('new','test','driver',0,1)), \
                mock.patch.object(b.subprocess,'run') as invoke, self.assertRaisesRegex(ValueError,'GPU'):
            b.launch({}, {}, '/fake', 0, None, (H,'driver'))
        invoke.assert_not_called()

    def test_interpreter_and_exact_approval_forwarding(self):
        with TemporaryDirectory() as tmp, mock.patch.object(b.subprocess,'run') as invoke:
            work = Path(tmp)
            def reply(cmd, check):
                self.assertTrue(check)
                self.assertEqual(cmd[0],'/private/export/bin/python')
                self.assertEqual(cmd[cmd.index('--approve')+1:],['gpu','13b','calibration'])
                self.assertEqual(cmd[cmd.index('--digest')+1],c.digest(proposed))
                c.write(Path(cmd[cmd.index('--batch-record')+1]),dict(attempt='fixture'))
            invoke.side_effect = reply
            proposed = dict(required=['gpu','13b','calibration'])
            self.assertEqual(b.launch(dict(stage='export'),proposed,'/private/export/bin/python',
                                      1,work),'fixture')
            self.assertEqual(c.read(work/'request.json'),{'stage':'export'})

    def test_missing_approvals_do_not_open_inputs(self):
        argv = ['batch','v2',str(c.HERE/'examples/v2.json'),'--gpu','0','--budget','100',
                '--export-python','/private/python','--approve','gpu','calibration','scoring']
        with mock.patch.object(b.sys,'argv',argv), mock.patch.object(b,'preflight') as env, \
                mock.patch.object(b,'bind_inputs') as inputs, redirect_stdout(StringIO()), \
                self.assertRaises(ValueError):
            b.main()
        env.assert_not_called()
        inputs.assert_not_called()
