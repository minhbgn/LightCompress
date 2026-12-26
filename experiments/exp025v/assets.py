"""Read-only check of an externally acquired, revision-addressed HF snapshot."""
import re
from pathlib import Path
from .contracts import MODELS, digest, read, sha, require


def inspect(model, root, revision):
    require(re.fullmatch('[a-f0-9]{40}', revision), 'Need immutable model revision')
    repo, layers, hidden, intermediate = MODELS[model]
    path = Path(root)/repo.split('/')[-1]/revision
    cfg = read(path/'config.json')
    text = cfg['text_config']
    vision = cfg['vision_config']
    # Some HF configs omit fields matching the LlamaConfig defaults.
    require(cfg['model_type'] == ('llava_next' if model == 'next7' else 'llava')
            and text['model_type'] == 'llama'
            and (text.get('num_hidden_layers', 32), text.get('hidden_size', 4096),
                 text.get('intermediate_size', 11008)) == (layers, hidden, intermediate)
            and (vision['image_size'], vision['patch_size']) == (336, 14)
            and cfg['vision_feature_select_strategy'] == 'default', 'Model geometry drift')
    files = {p.name: sha(p) for p in path.iterdir() if p.is_file() and
             p.suffix in {'.json', '.model', '.jinja', '.txt', '.safetensors'}}
    require({'processor_config.json', 'preprocessor_config.json', 'tokenizer_config.json'} <= files.keys()
            and ('tokenizer.model' in files or 'tokenizer.json' in files), 'Processor missing')
    weights = {k for k in files if k.endswith('.safetensors')}
    index = 'model.safetensors.index.json'
    expected = set(read(path/index)['weight_map'].values()) if index in files else {'model.safetensors'}
    require(weights and weights == expected, 'Incomplete or extra weight shards')
    return path, dict(repo=repo, revision=revision, files=files, identity=digest(files))
