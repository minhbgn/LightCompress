"""Figure 3 adapted ladder. Separate cold setup, synchronized prefill and memory."""
from contextlib import ExitStack
import gc
from .summary import ratios
from time import perf_counter
import torch
from .backend import install
from .contracts import LOC, require, stages
from .llava_adapter import check_cache, fastv, forward, gate, load, prepare


def quantize_vision(hf):
    # Candidate only. The published q8 reference does not specify a repository.
    require(torch.cuda.get_device_capability() == (8, 9), 'q8 candidate requires SM89')
    from q8_kernels.modules.linear import Q8Linear
    class VisionLinear(Q8Linear):
        def forward(self, x):
            return super().forward(x, out_dtype=x.dtype)

    count = 0
    for block in hf.vision_tower.vision_model.encoder.layers:
        for branch, names in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'out_proj')),
                              ('mlp', ('fc1', 'fc2'))]:
            parent = getattr(block, branch)
            for name in names:
                original = getattr(parent, name)
                q = VisionLinear.from_linear(original)
                require(q.weight.dtype == torch.int8, 'Wrong q8 dtype')
                setattr(parent, name, q)
                count += 1
    require(count == 6*hf.config.vision_config.num_hidden_layers, 'Vision coverage drift')
    return count


def measure(hf, batch, g, prune, modules):
    def size(tensors):
        return sum(t.numel()*t.element_size() for t in tensors)
    parameter_bytes = size(hf.parameters())
    buffer_bytes = size(hf.buffers())
    resident = parameter_bytes + buffer_bytes
    samples = []
    with fastv(hf, g, prune), ExitStack() as hooks:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        def mark(index):
            def record(*args):
                events[index].record()
            return record
        for module, i in [(hf.vision_tower, 1), (hf.language_model, 3)]:
            hooks.enter_context(module.register_forward_pre_hook(mark(i)))
            hooks.enter_context(module.register_forward_hook(mark(i+1)))
        for i in range(12):
            before = [p.calls for p in modules]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            events[0].record()
            result = forward(hf, batch)
            events[5].record()
            events[5].synchronize()
            wall = (perf_counter()-start)*1000
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            free, total = torch.cuda.mem_get_info()
            kv = check_cache(result.past_key_values, g, 0, len(hf.language_model.model.layers))
            require(torch.isfinite(result.logits).all(), 'Nonfinite prefill')
            for j, (p, previous) in enumerate(zip(modules, before, strict=True)):
                require(p.calls-previous == 1+int(prune and j//7 == LOC-1), 'Missing native calls')
            if i >= 5:
                vision = events[1].elapsed_time(events[2])
                llm = events[3].elapsed_time(events[4])
                duration = events[0].elapsed_time(events[5])
                samples.append(dict(vision=vision, llm=llm, total=duration, wall=wall,
                                    merge=events[2].elapsed_time(events[3]),
                                    remaining=duration-vision-llm, peak=peak, reserved=reserved,
                                    resident=resident, parameters=parameter_bytes, buffers=buffer_bytes,
                                    kv=kv, other=peak-resident-kv,
                                    device_used_at_end=total-free))
            del result
    return samples


def ladder(path, row, folder, q8, emit):
    results = []
    for arm in stages(q8):
        gc.collect()
        torch.cuda.empty_cache()
        start = perf_counter()
        hf, processor = load(path, 'next7')
        modules = install(hf, 'next7', folder, 'sq', 'packed') if arm.startswith('sq') else []
        hf.cuda()
        count = quantize_vision(hf) if arm.endswith('_q8') else 0
        prune = 'fastv' in arm
        batch, info = prepare(hf, processor, 'next7', row, prune)
        gate(hf, batch, info, prune, modules)
        setup = perf_counter()-start
        samples = measure(hf, batch, info, prune, modules)
        record = dict(arm=arm, setup=setup, geometry=info, samples=samples, vision_int8=count,
                      projections=len(modules))
        emit(record)
        results.append(record)
        del hf, processor, batch, modules
    return dict(rows=results, q8=q8, ratios=ratios(results))
