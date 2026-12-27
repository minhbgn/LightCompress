"""V0-B. Native CUDA only, no model, server, calibration or fallback."""
import hashlib
import re
import subprocess
import torch
from .contracts import probe_shapes, require, sha, write


def _channel_scaled(a, w, r, s, bias, dtype):
    m, k = a.shape
    n = len(w)
    require(w.shape == (n, k) and w.dtype == a.dtype == torch.int8
            and r.shape == (m, 1) and s.shape == (n, 1)
            and r.dtype == s.dtype == torch.float32 and k*128*128 < 2**31
            and (bias is None or (bias.shape == (n,) and bias.dtype == dtype)),
            'Bad orientation, dtype, bias or accumulation width')
    acc = torch.float64 if a.is_cuda else torch.int64
    return (a.to(acc) @ w.T.to(acc)).float() * s.T


def _epilogue(y, r, bias, dtype):
    if bias is None:
        return (y*r).to(dtype)
    # vLLM 0.8.5 SM80 ScaledEpilogueBias uses FP32 multiply_add after the
    # FP32 channel scale. Torch 2.6 CUDA addcmul can round y*r before bias.
    # Keep the FP32 operands' product in FP64, then round the sum to FP32
    # before converting to the output type. This is outside timed regions.
    return (y.double()*r + bias).float().to(dtype)


def oracle(a, w, r, s, bias, dtype):
    return _epilogue(_channel_scaled(a, w, r, s, bias, dtype), r, bias, dtype)


def _check_bias(actual, a, w, r, s, bias, dtype, report=False):
    y = _channel_scaled(a, w, r, s, bias, dtype)
    expected = _epilogue(y, r, bias, dtype)
    exact = torch.equal(actual, expected) and torch.isfinite(expected).all().item()
    if report or not exact:
        # Compare the previous oracle on the same inputs for diagnosis only.
        old = torch.addcmul(bias.float(), y, r).to(dtype)
        print(f'Bias check {dtype} MKN={len(a), a.shape[1], len(w)} '
              f'mismatches={torch.count_nonzero(actual != expected).item()} '
              f'old_addcmul_mismatches={torch.count_nonzero(actual != old).item()} '
              f'max_abs={(actual.float()-expected.float()).abs().max().item()}', flush=True)
    require(exact, 'Bias epilogue drift')


def scaled(a, w, r, s, dtype, bias=None):
    require(a.is_cuda and a.dtype == w.dtype == torch.int8
            and a.shape[1] == w.shape[1] and a.shape[1] % 16 == len(w) % 16 == 0
            and r.shape == (len(a), 1) and s.shape == (len(w), 1)
            and r.dtype == s.dtype == torch.float32
            and dtype in (torch.float16, torch.bfloat16)
            and all(t.device == a.device and t.is_contiguous() for t in (a, w, r, s))
            and (bias is None or (bias.device == a.device and bias.is_contiguous()
                                  and bias.dtype == dtype and bias.shape == (len(w),))),
            'Invalid CUTLASS operands')
    out = torch.empty((len(a), len(w)), dtype=dtype, device=a.device)
    torch.ops._C.cutlass_scaled_mm(out, a, w.T, r, s, bias)
    return out


def encode(x):
    from vllm import _custom_ops as ops
    a, r, zp = ops.scaled_int8_quant(x.contiguous(), scale=None, azp=None, symmetric=True)
    require(zp is None and a.dtype == torch.int8 and r.dtype == torch.float32,
            'Expected symmetric W8A8')
    return a, r


def sample(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)/20)
    return times


def symbols(binary):
    # Stream the large disassembly. Associate IMMA with its function, not the whole .so.
    current, signed = '', {}
    with subprocess.Popen(['cuobjdump', '--gpu-architecture', 'sm_80', '--dump-sass', binary],
                          stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if 'Function :' in line:
                current = line.split('Function :', 1)[1].strip()
            if re.search(r'\bIMMA[^;]*\.S8\.S8', line) and 'cutlass' in current.lower():
                signed.setdefault(current, line.strip())
    require(proc.returncode == 0 and signed, 'No signed SM80 CUTLASS functions')
    return signed


def trace(fn, signed, private):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = [dict(name=e.name, duration_us=e.device_time_total) for e in prof.events()
              if e.device_type == torch.autograd.DeviceType.CUDA]
    write(private, events)
    return bind_launch(events, signed)


def bind_launch(events, signed):
    """Bind a live or saved launch to one original signed SM80 symbol."""
    require(len(events) == 1 and events[0]['duration_us'] > 0, 'Unexpected scaled GEMM launches')
    name = events[0]['name']
    require('cutlass' in name.lower(), 'No CUTLASS launch')
    # Match the full spelling produced by torch.autograd.profiler_util.StringTable.
    # cu++filt can render the same nested CUTLASS templates differently.
    matches = [s for s in signed if s == name or torch._C._demangle(s) == name]
    if not matches:
        names = subprocess.run(['cu++filt'], input='\n'.join(signed)+'\n',
                               text=True, capture_output=True, check=True).stdout.splitlines()
        compact = lambda s: ''.join(s.split()).removeprefix('void')
        matches = [s for s, demangled in zip(signed, names, strict=True)
                   if compact(name) == compact(demangled)]
    require(len(matches) == 1, f'Cannot bind launched kernel to signed IMMA '
            f'({len(matches)} matches among {len(signed)} symbols)')
    return hashlib.sha256(matches[0].encode()).hexdigest()


def probe(private, emit):
    import vllm._C as ext
    binary = ext.__file__
    signed = symbols(binary)
    write(private/'signed.json', signed)
    rows = []
    for dtype in (torch.float16, torch.bfloat16):
        edge = torch.zeros((3, 2048), dtype=dtype, device='cuda')
        edge[1, :5] = edge.new_tensor([127, .5, -.5, 1.5, -1.5])
        edge[2, 0] = torch.finfo(dtype).tiny
        a, r = encode(edge)
        require(a[1, :5].tolist() == [127, 0, 0, 2, -2] and r[1].item() == 1
                and torch.isfinite(r).all() and (r >= 0).all(), 'Converter arithmetic drift')
        # Preserve zero-row behavior separately. A zero scale must reconstruct zero.
        require((a[0].float()*r[0] == 0).all() and a[2, 0].item() == 127, 'Edge drift')
        edge_result = dict(zero_scale=r[0].item(), zero_code=a[0, 0].item(), tiny_scale=r[2].item())
        for m, k, n in probe_shapes():
            x = torch.randn(m, k, device='cuda', dtype=dtype)
            a, r = encode(x)
            peak = x.float().abs().amax(1, keepdim=True)
            ref = (x.float() * torch.div(torch.full_like(peak, 127), peak)).round().clamp(
                -128, 127).to(torch.int8)
            require(torch.equal(a, ref) and torch.equal(r, torch.div(peak, torch.full_like(peak, 127))),
                    'Native conversion drift')
            w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device='cuda')
            s = torch.rand(n, 1, device='cuda')*.01 + .001
            fn = lambda: scaled(a, w, r, s, dtype)
            expected = oracle(a, w, r, s, None, dtype)
            require(torch.equal(fn(), expected) and torch.isfinite(expected).all(), 'GEMM mismatch')
            bias = torch.randn(n, dtype=dtype, device='cuda')
            actual = scaled(a, w, r, s, dtype, bias)
            _check_bias(actual, a, w, r, s, bias, dtype, report=not rows)
            trace_file = private/f'launch-{len(rows):03}.json'
            rows.append(dict(shape=[m, k, n], dtype=str(dtype), edge=edge_result,
                             kernel=trace(fn, list(signed), trace_file), trace=sha(trace_file), exact=True,
                             conversion=sample(lambda: encode(x)), gemm=sample(fn),
                             complete=sample(lambda: scaled(*_args(x, w, s), dtype))))
            emit(rows[-1])
    return dict(binary=sha(binary), disassembly=sha(private/'signed.json'), rows=rows)


def _args(x, w, s):
    a, r = encode(x)
    return a, w, r, s
