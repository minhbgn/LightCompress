"""Prepare one approved, local text split using the pinned LLMC preprocessors."""
import argparse
import os
from pathlib import Path
import random
from .assets import inspect
from .contracts import MODELS, ROOT, digest, identity, read, require, sha, write


def sample(dataset, tokenizer, method, count):
    from llmc.data.dataset.specified_preproc import txt_general_preproc, wikitext2_gptq
    require(method in ('sq', 'gptq') and 1 <= count <= (512 if method == 'sq' else 128),
            'Invalid calibration method or sample count')
    seed = 42 if method == 'sq' else 0
    random.seed(seed)
    if method == 'sq':
        windows = txt_general_preproc(dataset, tokenizer, count, 512, 'text')
    else:
        windows = wikitext2_gptq(dataset, tokenizer, count, 2048)
    require(len(windows) == count, 'Incomplete sample')
    rows = []
    for w in windows:
        require(tuple(w.shape) == (1, 512 if method == 'sq' else 2048), 'Window length drift')
        ids = w[0].tolist()
        rows.append(dict(id=digest(ids), ids=ids))
    return seed, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('root')
    parser.add_argument('revision')
    parser.add_argument('method', choices=('sq', 'gptq'))
    parser.add_argument('source', type=Path)
    parser.add_argument('source_sha')
    parser.add_argument('excluded', type=Path)
    parser.add_argument('count', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--approved-calibration-preparation', action='store_true', required=True)
    args = parser.parse_args()
    require(args.model != 'next7' or args.method == 'sq', 'Invalid NeXT recipe')
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', CUDA_VISIBLE_DEVICES='',
                      HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1')
    from datasets import Dataset
    from transformers import AutoTokenizer
    from .export import check_calibration
    path, model = inspect(args.model, args.root, args.revision)
    excluded = read(args.excluded)
    require(excluded and all(map(identity, excluded)) and args.source_sha not in excluded
            and sha(args.source) == args.source_sha, 'Invalid or excluded source')
    texts = read(args.source)
    require(isinstance(texts, list) and texts and all(isinstance(x, str) for x in texts)
            and sha(args.source) == args.source_sha, 'Expected one ordered JSON array of text strings')
    banned = set(excluded)
    require(all(digest(x) not in banned for x in texts), 'Excluded source document')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    dataset = Dataset.from_dict({'text': texts})
    seed, rows = sample(dataset, tokenizer, args.method, args.count)
    data = dict(model_id=model['identity'], method=args.method, seed=seed, rows=rows,
                excluded=sorted(banned), source=args.source_sha,
                preprocessing=digest([sha(__file__), sha(ROOT/'llmc/data/dataset/specified_preproc.py'),
                                      model['identity'], args.method, seed, args.count]))
    check_calibration(data, model['identity'], args.method)
    write(args.output, data)
    print(args.count, sha(args.output))


if __name__ == '__main__':
    main()
