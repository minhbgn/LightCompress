"""Manual local asset-machine preparation. No network, inference or scoring."""
import argparse
import os
from pathlib import Path
from .contracts import SUITES, digest, identity, read, require, sha, write
from .quality import validate


def render(template, question):
    require(template.count('<image>') == 1 and template.count('{question}') == 1
            and '<image>' not in question and question.strip(), 'Invalid single-image template')
    return template.replace('{question}', question)


def cases(source, template):
    """Explicitly adapted choice rotations. Other questions include all task suffixes."""
    for r in source['rows']:
        image = Path(r['image']).resolve(strict=True)
        common = dict(image=str(image), media=sha(image))
        if source['suite'] == 'mmbench_en_dev':
            options = r['choices']
            n = len(options)
            letters = 'ABCDE'[:n]
            require(2 <= n <= 5 and r['answer'] in list(letters), 'Invalid choices')
            for j in range(n):
                rotated = options[j:]+options[:j]
                prompt = r['question']+'\n'+'\n'.join(
                    a+'. '+b for a,b in zip(letters, rotated, strict=True))
                prompt += '\nAnswer with the option letter only.'
                yield dict(common, id=digest([r['id'],j]), group=r['id'], rotation=j,
                           answer=letters[(letters.index(r['answer'])-j)%n], options=n,
                           prompt=render(template, prompt))
        else:
            keys = ['answers'] if source['suite'] == 'textvqa_val' else ['answer']
            if source['suite'] == 'mme':
                keys += ['group','category']
            yield dict(common, id=r['id'], prompt=render(template, r['question']),
                       **{k: r[k] for k in keys})


def build(source, template, excluded):
    require(source['suite'] in SUITES and excluded and all(map(identity, excluded)), 'Bad inventory')
    rows = list(cases(source, template))
    require(set(r['media'] for r in rows) <= set(excluded), 'Missing excluded image')
    data = dict(rows=rows, count=len(rows), scope=source['scope'], suite=source['suite'],
                limit=source['limit'], template=digest(template), source=digest(source),
                excluded=sorted(set(excluded)), excluded_digest=digest(sorted(set(excluded))))
    validate(data, source['suite'])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('template', type=Path)
    parser.add_argument('excluded', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--approved-benchmark-preparation', action='store_true', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    data = build(read(args.source), args.template.read_text(), read(args.excluded))
    write(args.output, data)
    print(data['count'], sha(args.output))


if __name__ == '__main__':
    main()
