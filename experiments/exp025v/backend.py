"""Decoder-only deployment of checked LLMC weights in the HF graph."""
import torch
from torch import nn
from .contracts import LINEARS, NORMS, require
from .cutlass_probe import encode, scaled
from .export import validate_shard


def unpack4(packed):
    shifts = torch.arange(0, 32, 4, device=packed.device)
    return (((packed.unsqueeze(-1) >> shifts) & 15) - 8).flatten(1).to(torch.int8)


def dequantize(w, s, method):
    if method == 'sq':
        return (w.float()*s).half()
    return (unpack4(w).view(*s.shape, 128)*s.unsqueeze(-1)).flatten(1)


class Projection(nn.Module):
    def __init__(self, w, s, method, mode):
        super().__init__()
        self.calls = 0
        self.bias = None  # Preserve the decoder interface across both parity passes.
        self.method, self.mode = method, mode
        self.out_features = w.size(0)
        self.in_features = w.size(1) * (8 if method == 'gptq' else 1)
        if mode == 'simulated':
            self.register_buffer('weight', dequantize(w, s, method))
            if method == 'sq':
                from llmc.compression.quantization import IntegerQuantizer
                self.converter = IntegerQuantizer(bit=8, symmetric=True, granularity='per_token')
        elif method == 'sq':
            self.register_buffer('weight', w)
            self.register_buffer('scales', s)
        else:
            from vllm import _custom_ops as ops
            from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
            k, n = self.in_features, self.out_features
            self.register_buffer('empty', marlin.marlin_make_empty_g_idx(w.device))
            self.register_buffer('workspace', marlin.marlin_make_workspace(n, w.device))
            self.register_buffer('weight', ops.gptq_marlin_repack(
                w.T.contiguous(), perm=self.empty, size_k=k, size_n=n, num_bits=4))
            self.register_buffer('scales', marlin.marlin_permute_scales(
                s.T.contiguous(), size_k=k, size_n=n, group_size=128))

    def forward(self, x):
        self.calls += 1
        if self.mode == 'simulated':
            if self.method == 'sq':
                x = self.converter.fake_quant_act_dynamic(x)
            return nn.functional.linear(x, self.weight)
        require(x.is_cuda and x.dtype == torch.float16 and x.shape[-1] == self.in_features,
                'Expected FP16 LLaVA projection')
        if self.method == 'sq':
            a, r = encode(x.reshape(-1, self.in_features))
            return scaled(a, self.weight, r, self.scales, x.dtype).reshape(*x.shape[:-1], -1)
        from vllm.scalar_type import scalar_types
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        return apply_gptq_marlin_linear(
            input=x, weight=self.weight, weight_scale=self.scales, weight_zp=self.empty,
            g_idx=self.empty, g_idx_sort_indices=self.empty, workspace=self.workspace,
            wtype=scalar_types.uint4b8, input_size_per_partition=self.in_features,
            output_size_per_partition=self.out_features, has_zp=False, is_k_full=True, bias=None)


def install(hf, model, folder, method, mode):
    from safetensors.torch import load_file
    modules = []
    for i, layer in enumerate(hf.language_model.model.layers):
        shard = load_file(str(folder/f'layer-{i:02}.safetensors'))
        validate_shard(shard, model, method)
        for name in NORMS:
            getattr(layer, name).weight.copy_(shard[name])
        for name in LINEARS:
            branch, attr = name.split('.')
            old = layer.get_submodule(name)
            w = shard[name+('.weight' if method == 'sq' else '.weight_packed')].cuda()
            s = shard[name+'.weight_scale'].cuda()
            new = Projection(w, s, method, mode)
            require(old.bias is None and old.weight.shape == (new.out_features, new.in_features),
                    'Incompatible decoder')
            if mode == 'packed':
                # Exercise both axes of every installed projection before any evaluation.
                x = torch.randn(2, new.in_features, device=w.device, dtype=torch.float16)
                actual = new(x)
                if method == 'gptq':
                    expected = nn.functional.linear(x, dequantize(w, s, method))
                    torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)
                else:
                    from .cutlass_probe import oracle
                    a, r = encode(x)
                    require(torch.equal(actual, oracle(a, w, r, s, None, x.dtype)), 'SQ dispatch drift')
                new.calls = 0
            setattr(getattr(layer, branch), attr, new)
            modules.append(new)
    return modules
