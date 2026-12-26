from statistics import median


def ratios(rows):
    rounds = []
    for part in (rows[:len(rows)//2], rows[len(rows)//2:]):
        def value(arm, key):
            return median(s[key] for r in part if r['arm'] == arm for s in r['samples'])
        last = 'sq_fastv_q8' if len(part) == 5 else 'sq_fastv'
        rounds.append(dict(incremental_llm=value('fastv','llm')/value('sq_fastv','llm'),
                           incremental_prefill=value('fastv','total')/value('sq_fastv','total'),
                           cumulative=value('base','total')/value(last,'total'),
                           memory=value('base','peak')/value(last,'peak')))
    return rounds
