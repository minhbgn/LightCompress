"""Print the paper targets and local source identities. Does not import LLMC or vLLM."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    'llmc/compression/quantization/gptq.py', 'llmc/compression/quantization/module_utils.py',
    'llmc/compression/token_reduction/token_reduction_module.py', 'llmc/models/llama.py',
    'llmc/models/llava.py', 'llmc/models/llava_hf.py',
    'llmc/compression/quantization/smoothquant.py', 'llmc/compression/quantization/quant.py',
    'llmc/compression/quantization/base_blockwise_quantization.py',
    'llmc/compression/token_reduction/fastv.py', 'llmc/utils/export_vllm.py',
    'configs/quantization/backend/vllm/smoothquant_w8a8.yml',
    'configs/quantization/backend/vllm/gptq_w4a16.yml',
    'configs/sparsification/methods/FastV/fastv.yml',
    'experiments/exp025v/README.md', 'experiments/exp025v/plan.py',
)


def plan():
    # Values below are reference data from arXiv:2508.09981v2 p. 7, never observations.
    rows = [
        ('baseline', 2487, 21, 2881),
        ('reduce', 1243, 21, 1834),
        ('reduce_sq_llm', 1243, 21, 1124),
        ('reduce_sq_llm_q8_vit', 1243, 17, 1124),
    ]
    stages = [dict(arm=arm, visual_tokens=n, paper_vision_ms=v, paper_llm_ms=l,
                   paper_prefill_ms=v+l) for arm,n,v,l in rows]
    totals = [r['paper_prefill_ms'] for r in stages]
    return dict(contract='exp025v_reference_v2', status='paper_targets_only', run_authorized=False,
                paper='arXiv:2508.09981v2 section 5',
                figure3=dict(memory_gb_weight_other_kv=[[14,.6,1.2],[14,1.1,.6],[7.2,1.9,.6],[7.1,1.9,.6]],
                             model='LLaVA-NeXT-7B', gpu='RTX 4090', stages=stages,
                             incremental_w8_llm=rows[1][3]/rows[2][3],
                             incremental_w8_prefill=totals[1]/totals[2], combined=totals[0]/totals[-1],
                             naive_half_keep=round(2487*.5)),
                table10=dict(models=['LLaVA-1.5-7B','LLaVA-1.5-13B'],
                             arms=['baseline','FastV','GPTQ','GPTQ+FastV','SQ','SQ+FastV'],
                             suites=['GQA','MMBench-EN','MME','POPE','TextVQA'], fastv_keep=192,
                             formats={'SQ':'W8A8','GPTQ':'W4A16'}),
                required_followup='vLLM CUTLASS signed INT8 dispatch and matched Qwen control',
                unresolved=['paper checkpoint revisions','exact media and prompt','preprocessing',
                            'figure selector and layer','calibration split and recipe','vLLM build',
                            'q8 source and build','timing and memory boundaries','scorer versions'],
                local_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in FILES})


if __name__ == '__main__':
    print(json.dumps(plan(), indent=2, sort_keys=True))
