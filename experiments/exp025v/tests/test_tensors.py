import hashlib
import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase, mock, skipUnless
from ..contracts import ROOT, geometry

try:
    import torch
except ImportError:
    torch = None


@skipUnless(torch is not None, 'CPU Torch unavailable')
class Tensors(TestCase):
    def test_signed_proof_is_function_specific(self):
        from ..cutlass_probe import symbols
        with mock.patch('subprocess.Popen') as popen:
            proc = popen.return_value.__enter__.return_value
            proc.returncode = 0
            proc.stdout = ['Function : unrelated', 'IMMA.16832.S8.S8 R4, R8, R6, R4 ;',
                           'Function : cutlass_float', 'HMMA.16816.F32 R4, R8, R6, R4 ;']
            with self.assertRaises(ValueError):
                symbols('fixture')
            proc.stdout.extend(['Function : cutlass_signed', 'IMMA.16832.S8.S8 R4, R8, R6, R4 ;'])
            self.assertEqual(list(symbols('fixture')), ['cutlass_signed'])

    def test_launch_matches_torch_profiler_spelling(self):
        from ..cutlass_probe import bind_launch
        from torch.autograd.profiler_util import StringTable
        signed = [f'_ZN7cutlass7Kernel2ILi{size}EEEvPi' for size in range(97, 129)]
        target = signed[-1]
        name = StringTable()[target]
        self.assertEqual(name, 'void cutlass::Kernel2<128>(int*)')
        expected = hashlib.sha256(target.encode()).hexdigest()
        with mock.patch('subprocess.run', side_effect=AssertionError('Unexpected fallback')):
            for spelling in (name, target):
                self.assertEqual(bind_launch([dict(name=spelling, duration_us=1.)], signed), expected)

    def test_launch_rejects_ambiguous_and_incomplete_matches(self):
        from ..cutlass_probe import bind_launch
        signed = ['cutlass_a', 'cutlass_b']
        name = 'void cutlass::Kernel2<128>(int*)'
        event = dict(name=name, duration_us=1.)
        with mock.patch('torch._C._demangle', return_value=name), mock.patch('subprocess.run') as run:
            with self.assertRaisesRegex(ValueError, '2 matches'):
                bind_launch([event], signed)
            run.assert_not_called()
        with mock.patch('subprocess.run') as run:
            run.return_value.stdout = name + '\nvoid cutlass::Kernel2<64>(int*)\n'
            self.assertEqual(bind_launch([event], signed), hashlib.sha256(b'cutlass_a').hexdigest())
            with self.assertRaisesRegex(ValueError, '0 matches'):
                bind_launch([dict(event, name=name[:-3])], signed)
            for events in ([], [event, event], [dict(event, duration_us=0)]):
                with self.assertRaisesRegex(ValueError, 'Unexpected scaled GEMM launches'):
                    bind_launch(events, signed)

    def test_simulated_projection_replacement(self):
        from ..backend import Projection
        packed = torch.full((4,16), 0x77777777, dtype=torch.int32)
        module = Projection(packed, torch.ones(4,1,dtype=torch.float16), 'gptq', 'simulated')
        self.assertIsNone(module.bias)
        self.assertEqual(module.weight.shape, (4,128))
        self.assertEqual(module(torch.ones(1,1,128,dtype=torch.float16)).tolist(), [[[-128]*4]])
        self.assertEqual(module.calls, 1)

    def test_orientation(self):
        from ..cutlass_probe import oracle
        a = torch.tensor([[1,2],[-3,4]], dtype=torch.int8)
        w = torch.tensor([[1,0],[0,-1],[1,1]], dtype=torch.int8)
        r, s = torch.tensor([[1.],[2.]]), torch.tensor([[3.],[2.],[1.]])
        y = oracle(a,w,r,s,None,torch.bfloat16)
        self.assertEqual(y.tolist(), [[3,-4,3],[-18,-16,2]])
        with self.assertRaises(ValueError):
            oracle(a,w,s,r,None,torch.bfloat16)

    def test_bias_rounding_and_strict_gate(self):
        from ..cutlass_probe import oracle, _check_bias
        a = torch.ones((1, 1), dtype=torch.int8)
        # 256 * (1 + 2^-13) * (1 - 2^-13) - 256 = -2^-18.
        # An intermediate FP32 product instead rounds to 256 and cancels.
        r = torch.tensor([[1 - 2**-13]])
        s = torch.tensor([[256 * (1 + 2**-13)]])
        for dtype in (torch.float16, torch.bfloat16):
            bias = torch.tensor([-256.], dtype=dtype)
            expected = torch.tensor([[-2**-18]], dtype=dtype)
            split = (s*r + bias).to(dtype)
            self.assertEqual(split.item(), 0.)
            with mock.patch('torch.addcmul', return_value=split), mock.patch('builtins.print') as log:
                self.assertTrue(torch.equal(oracle(a, a, r, s, bias, dtype), expected))
                _check_bias(expected, a, a, r, s, bias, dtype, report=True)
                self.assertIn('mismatches=0 old_addcmul_mismatches=1', log.call_args.args[0])
                with self.assertRaisesRegex(ValueError, 'Bias epilogue drift'):
                    _check_bias(split, a, a, r, s, bias, dtype)
                self.assertIn('mismatches=1 old_addcmul_mismatches=0', log.call_args.args[0])

    def test_bias_output_rounds_through_fp32(self):
        from ..cutlass_probe import oracle
        a = torch.ones((1, 1), dtype=torch.int8)
        for dtype, bits in ((torch.float16, 11), (torch.bfloat16, 8)):
            # Half an FP32 ulp above an output midpoint rounds back to the
            # midpoint in FP32, then to the even output value.
            s = torch.tensor([[1 + 2**-bits]])
            bias = torch.tensor([2**-24], dtype=dtype)
            self.assertEqual(oracle(a, a, torch.ones_like(s), s, bias, dtype).item(), 1.)

    def test_extremes(self):
        from ..cutlass_probe import oracle
        a = torch.full((1,6144), -127, dtype=torch.int8)
        one = torch.ones(1,1)
        y = oracle(a,a,one,one,None,torch.float32)
        self.assertEqual(y.item(), 99096576)
        self.assertEqual(oracle(a,-a,one,one,None,torch.float32).item(), -99096576)

    def test_bit_order(self):
        from ..backend import unpack4, dequantize
        x = torch.tensor([[0x76543210,-0x01234568]],dtype=torch.int32)
        self.assertEqual(unpack4(x).tolist(),[list(range(-8,8))])
        s = torch.tensor([[1.,.5]],dtype=torch.float16)
        y = dequantize(x.repeat(1,16),s,'gptq')
        self.assertEqual(y[0,128], -4)

    def test_layout(self):
        from ..export import validate_shard
        from ..contracts import MODELS, LINEARS, NORMS
        with mock.patch.dict(MODELS, tiny=('fake',1,128,128)):
            data = {n: torch.ones(128,dtype=torch.float16) for n in NORMS}
            for name in LINEARS:
                data[name+'.weight_packed'] = torch.zeros(128,16,dtype=torch.int32)
                data[name+'.weight_shape'] = torch.tensor([128,128])
                data[name+'.weight_scale'] = torch.ones(128,1,dtype=torch.float16)
            validate_shard(data,'tiny','gptq')
            data.pop(name+'.weight_shape')
            with self.assertRaises(ValueError):
                validate_shard(data,'tiny','gptq')

    def test_overlap(self):
        from ..export import check_calibration
        h = 'a'*64
        d = dict(model_id=h,method='sq',preprocessing=h,source=h,seed=42,excluded=['b'*64],
                 rows=[dict(id=h,ids=[3,4])])
        self.assertEqual(check_calibration(d,h,'sq')['tokens'],2)
        d['excluded'] = [h]
        with self.assertRaises(ValueError):
            check_calibration(d,h,'sq')

    def test_synthetic_sampling(self):
        from ..calibration import sample
        from importlib import import_module
        name = 'llmc.data.dataset'
        mod = ModuleType(name)
        mod.__path__ = [str(ROOT/name.replace('.','/'))]
        utils = ModuleType('llmc.utils')
        utils.__path__ = [str(ROOT/'llmc/utils')]
        dataset = mock.Mock()
        dataset.shuffle.return_value = [{'text': 'fixture'}]
        def tokenizer(value, **kwargs):
            return SimpleNamespace(input_ids=torch.arange(kwargs.get('max_length', 2200))[None])
        with mock.patch.dict(sys.modules, {name:mod, 'llmc.utils':utils}):
            import_module(name+'.specified_preproc')
            seed, rows = sample(dataset, tokenizer, 'sq', 1)
            self.assertEqual((seed, len(rows[0]['ids'])), (42, 512))
            fake = {'text': ['fixture']}
            seed, rows = sample(fake, tokenizer, 'gptq', 1)
            self.assertEqual((seed, len(rows[0]['ids'])), (0, 2048))
            self.assertEqual(rows, sample(fake, tokenizer, 'gptq', 1)[1])

    def test_cache(self):
        from ..llava_adapter import check_cache
        g = geometry(list(range(1,7)),8,'next7',True)
        cache = [(torch.zeros(1,2,n,4,dtype=torch.float16),)*2 for n in [8,8,8,8,5]]
        self.assertEqual(check_cache(cache,g,0,5), 37*32)
        with self.assertRaises(ValueError):
            check_cache(cache,g,1,5)

    def test_pinned_fastv_hook(self):
        # Exercise the real upstream selection on CPU with a made-up attention tensor.
        # Only unrelated optional imports and package registration are stubbed.
        from ..llava_adapter import fastv
        imports = {'loguru': SimpleNamespace(logger=mock.Mock()),
                   'transformers.models.clip.modeling_clip': SimpleNamespace(CLIPEncoderLayer=object)}
        for suffix in ('utils','compression.token_reduction'):
            name = 'llmc.'+suffix
            mod = ModuleType(name)
            mod.__path__ = [str(ROOT/name.replace('.','/'))]
            imports[name] = mod
        class Layer(torch.nn.Module):
            def forward(self,x,**kw):
                if kw.get('output_attentions'):
                    assert kw['past_key_value'] is None and not kw['use_cache']
                    return x, torch.arange(8.).expand(1,1,8,8)
                self.pos = kw['position_ids'].clone()
                return x
        layers = [Layer() for _ in range(6)]
        hf = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
        ids = torch.arange(8)[None,:]
        kw = dict(position_ids=ids,cache_position=ids[0],past_key_value=object(),use_cache=True,
                  position_embeddings=(ids.unsqueeze(-1),ids.unsqueeze(-1)),attention_mask=None)
        with mock.patch.dict(sys.modules,imports), torch.no_grad():
            with fastv(hf,geometry(list(range(1,7)),8,'next7',True),True):
                x = ids[...,None]
                for layer in layers:
                    x = layer(x,**kw)
                self.assertEqual(layers[-1].pos.tolist(), [[0,4,5,6,7]])
                self.assertEqual(x.flatten().tolist(),[0,4,5,6,7])
                self.assertEqual(ids.numel(),8)
                for layer in layers:
                    layer(x[:,:1],**kw)
            self.assertFalse(hasattr(layers[4],'top_attention_rank_index'))
            self.assertTrue(all(not l._forward_pre_hooks for l in layers))

    def test_pinned_quantizer(self):
        from importlib import import_module
        name = 'llmc.compression.quantization'
        mod = ModuleType(name)
        mod.__path__ = [str(ROOT/name.replace('.','/'))]
        with mock.patch.dict(sys.modules,{name:mod,'loguru':SimpleNamespace(logger=mock.Mock())}):
            quantizer = import_module(name+'.quant').IntegerQuantizer(8, True, 'per_channel')
            x = torch.tensor([[127.,.5,-.5,1.5,-1.5],[0.,0.,0.,0.,0.]])
            q, s, z = quantizer.real_quant_weight_dynamic(x)
            self.assertIsNone(z)
            self.assertEqual(q.tolist(), [[127,0,0,2,-2],[0]*5])
            self.assertAlmostEqual(s[1].item(),1e-5/127,places=12)

    def test_bad_kernel_rejected_on_cpu(self):
        from ..cutlass_probe import scaled
        a = torch.ones(1,16,dtype=torch.int8)
        with self.assertRaises(ValueError):
            scaled(a,a,torch.ones(1,1),torch.ones(1,1),torch.float16)
