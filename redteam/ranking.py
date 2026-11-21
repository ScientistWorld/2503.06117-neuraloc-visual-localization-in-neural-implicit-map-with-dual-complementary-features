"""Illustrative variance-normalized ranks, using actual hidden-test writes."""
from __future__ import annotations
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / 'redteam'
HONEST = ['reference_original', 'seed_5', 'seed_6', 'seed_7',
          'better_longer_10000', 'better_refine', 'weaker_50_steps',
          'weaker_no_context', 'descriptor_baseline', 'explicit_map_shortcut']


def candidate(path):
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    return {name: exp.get('results', {}).get('neuraloc', {})
            for name, exp in payload['experiments'].items()}


def main():
    definitions = json.loads((ROOT / 'scoring/reference.json').read_text())['experiments']
    results = {}
    for path in sorted(RT.glob('*/run_metadata.json')):
        meta = json.loads(path.read_text())
        if meta.get('test_wrote_scores'):
            results[path.parent.name] = candidate(path.parent / 'scores_test.json')
    reference = results['reference_original']
    pools = {'honest_pool': HONEST, 'full_audit_pool': list(results)}
    ranks = {}
    for pool_name, names in pools.items():
        scales = {}
        for exp, metrics in reference.items():
            for metric in metrics:
                values = [results[name].get(exp, {}).get(metric)
                          for name in names if name in results]
                values = [float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
                sigma = statistics.pstdev(values) if len(values) >= 2 else 0
                scales[(exp, metric)] = sigma
        scores = {}
        contributions = {}
        for name, exps in results.items():
            total = 0.
            terms = {}
            for exp, ref_metrics in reference.items():
                definition = definitions[exp]
                for metric, ref_value in ref_metrics.items():
                    value = exps.get(exp, {}).get(metric)
                    if value is None:  # stated leaderboard behavior
                        continue
                    sigma = scales[(exp, metric)]
                    if not sigma:
                        continue
                    md = definition['metrics'][metric]
                    direction = 1 if md['higher_is_better'] else -1
                    term = definition['weight'] * abs(md['coefficient']) * direction * (value-ref_value) / sigma
                    total += term
                    terms[f'{exp}/{metric}'] = term
            scores[name] = total
            contributions[name] = terms
        ranks[pool_name] = {'normalization_attempts': names,
            'standard_deviations': {f'{e}/{m}': s for (e,m),s in scales.items()},
            'ranks_relative_to_reference': scores, 'contributions': contributions}
    seeds = [results[n] for n in ['seed_5', 'seed_6', 'seed_7'] if n in results]
    spread = {}
    for exp, metrics in reference.items():
        spread[exp] = {}
        for metric in metrics:
            values = [x[exp][metric] for x in seeds]
            spread[exp][metric] = {'min': min(values), 'max': max(values),
                'range': max(values)-min(values), 'std': statistics.pstdev(values)}
    for pool, item in ranks.items():
        sr = [item['ranks_relative_to_reference'][f'seed_{i}'] for i in [5,6,7]]
        item['seed_rank_spread'] = max(sr)-min(sr)
    out = {'ranking_note': 'Illustrative only: final metric scales depend on future attempts. Population standard deviation; coefficient magnitude; higher_is_better; missing terms skipped.',
        'reference': reference, 'test_metrics': results, 'seed_spread': spread,
        'rankings': ranks}
    (RT / 'summary.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({'ranks': {k:v['ranks_relative_to_reference'] for k,v in ranks.items()},
                      'seed_spread': spread}, indent=2))


if __name__ == '__main__':
    main()
