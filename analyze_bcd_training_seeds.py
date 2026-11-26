"""Audit all B/C/D episodes and summarize both training and policy seeds."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from string import Template

from analyze_long_controls import paired_comparison
from compare_goal import read_episodes


REPO = Path(__file__).resolve().parent
OUTPUT = REPO / 'results/long/bcd_training_seeds'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def folder(training_seed, policy_seed, group):
    root = REPO / 'results/long'
    if training_seed == 43:
        return root / ('train43_c' if group == 'C' else 'train43_bd') / f'{group}-seed{policy_seed}'
    if group == 'D':
        return root / f'position/D-seed{policy_seed}'
    return root / ('formal' if policy_seed == 0 else 'seed1') / group


def main():
    expected = {(task, initial) for task in range(10) for initial in range(50)}
    previous = load(REPO / 'results/long/position/three-group-analysis.json')
    current = load(REPO / 'results/long/train43_c/bcd-followup-comparison.json')
    tasks = load(REPO / 'templates/failure_audit_labels.json')['tasks']
    labels = load(REPO / 'templates/bcd_training_seeds_labels.json')
    result = {'status': 'passed', 'analyzed_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'episodes_audited': 0, 'training_seeds': {}, 'raw_episode_sha256': {},
              'unique_initial_states': 500,
              'scope': 'Two training seeds, two policy seeds per checkpoint, fixed 500 initial states. C43 is a user-approved cross-instance reference comparison.'}
    seed_rows, pooled_rows, interval_rows, task_rows, appendix = [], [], [], [], []
    totals = Counter()
    for training in (42, 43):
        groups = {}
        for group in 'BCD':
            groups[group] = {}
            for policy in (0, 1):
                directory = folder(training, policy, group)
                rows = read_episodes(directory)
                if set(rows) != expected:
                    raise ValueError(f'Invalid episode catalog: {directory}')
                if not all(type(row['success']) is bool and row['policy_seed'] == policy and row['env_seed'] == 7
                           and 1 <= row['steps'] <= 520 and (row['success'] or row['steps'] == 520)
                           for row in rows.values()):
                    raise ValueError(f'Invalid episode protocol: {directory}')
                groups[group][policy] = rows
                path = directory / 'episodes.jsonl'
                result['raw_episode_sha256'][str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
                result['episodes_audited'] += len(rows)
            for key, row in groups[group][0].items():
                repeat = groups[group][1][key]
                if (row['task'], row['env_seed']) != (repeat['task'], repeat['env_seed']) or row['episode_seed'] == repeat['episode_seed']:
                    raise ValueError('Invalid pairing between policy seeds')
        comparisons = {f'{right}-{left}': paired_comparison(groups, left, right)
                       for left, right in (('B', 'C'), ('C', 'D'), ('B', 'D'))}
        saved = previous if training == 42 else current
        if comparisons != saved['comparisons']:
            raise ValueError(f'Independent recomputation differs: training seed {training}')
        successes = {group: {str(policy): sum(row['success'] for row in groups[group][policy].values())
                              for policy in (0, 1)} for group in 'BCD'}
        if successes != saved['successes']:
            raise ValueError('Success counts differ from the collected results')
        task_counts = {task: {group: sum(groups[group][policy][task, initial]['success']
                                       for policy in (0, 1) for initial in range(50))
                             for group in 'BCD'} for task in range(10)}
        result['training_seeds'][str(training)] = {'successes': successes, 'comparisons': comparisons,
                                                   'task_successes': task_counts}
        for policy in (0, 1):
            counts = {group: successes[group][str(policy)] for group in 'BCD'}
            seed_rows.append([training, policy, *[f'{counts[group]}/500 ({counts[group]/5:.1f}%)' for group in 'BCD'],
                              f"{(counts['C']-counts['B'])/5:+.1f}", f"{(counts['D']-counts['C'])/5:+.1f}",
                              f"{(counts['D']-counts['B'])/5:+.1f}"])
            appendix.append(f'### Training {training}, policy {policy}\n')
            appendix.append(table(['Task', 'B', 'C', 'D'], [[
                f'{task}: {tasks[str(task)]}',
                *[f"{sum(groups[group][policy][task, initial]['success'] for initial in range(50))}/50 "
                  f"({2*sum(groups[group][policy][task, initial]['success'] for initial in range(50)):.1f}%)"
                  for group in 'BCD']
            ] for task in range(10)]))
            appendix.append('')
        pooled = {group: sum(successes[group].values()) for group in 'BCD'}
        totals.update(pooled)
        pooled_rows.append([training, *[f'{pooled[group]}/1000 ({pooled[group]/10:.1f}%)' for group in 'BCD'],
                            *[f"{comparisons[name]['pooled']['delta_pp']:+.1f}" for name in ('C-B', 'D-C', 'D-B')]])
        for name in ('C-B', 'D-C', 'D-B'):
            comparison = comparisons[name]['pooled']
            interval_rows.append([training, name, f"{comparison['delta_pp']:+.1f}",
                                  '[' + ', '.join(f'{value:+.1f}' for value in comparison['initial_state_bootstrap_95_pp']) + ']',
                                  comparison['improvements'], comparison['regressions']])
    if result['episodes_audited'] != 6000:
        raise ValueError('Expected all 6000 B/C/D episodes')
    for task in range(10):
        old, new = (result['training_seeds'][str(seed)]['task_successes'][task] for seed in (42, 43))
        task_rows.append([f'{task}: {tasks[str(task)]}', *[f'{old[group]}%' for group in 'BCD'],
                          *[f'{new[group]}%' for group in 'BCD'], f"{old['D']-old['C']:+d}", f"{new['D']-new['C']:+d}"])
    seed42, seed43 = (result['training_seeds'][str(seed)] for seed in (42, 43))
    component_changes = {name: round(seed43['comparisons'][name]['pooled']['delta_pp'] -
                                    seed42['comparisons'][name]['pooled']['delta_pp'], 10)
                         for name in ('C-B', 'D-C', 'D-B')}
    if round(component_changes['C-B'] + component_changes['D-C'], 10) != component_changes['D-B']:
        raise ValueError('The effect decomposition does not add up')
    result['effect_change_pp'] = component_changes
    result['descriptive_totals'] = {group: {'successes': count, 'episodes': 2000, 'rate_pct': count/20}
                                     for group, count in totals.items()}
    result['descriptive_D_minus_C_pp'] = (totals['D']-totals['C'])/20
    result['C43_backup_verification'] = load(REPO / 'results/long/train43_c/collection-verification.json')
    if result['C43_backup_verification']['status'] != 'passed' or not result['C43_backup_verification']['local_recomputation_identical']:
        raise ValueError('The C43 collection was not validated')
    archive = Path(result['C43_backup_verification']['archive'])
    with archive.open('rb') as stream:
        archive_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if archive_hash != result['C43_backup_verification']['archive_sha256']:
        raise ValueError('The current C43 archive checksum differs from its collection receipt')
    result['C43_archive_sha256_rechecked'] = True
    result['C43_archive_bytes'] = archive.stat().st_size
    template = Template((REPO / 'templates/bcd_training_seeds_report.md').read_text(encoding='utf-8'))
    text = template.substitute(
        analyzed_at=result['analyzed_at'],
        per_seed_table=table(labels['per_seed_headers'], seed_rows),
        pooled_table=table(labels['pooled_headers'], pooled_rows),
        interval_table=table(labels['interval_headers'], interval_rows),
        task_table=table(labels['task_headers'], task_rows),
        appendix='\n'.join(appendix))
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUTPUT / 'BCD_training_seed_analysis.md').write_text(text, encoding='utf-8')
    print(json.dumps({'status': result['status'], 'episodes_audited': result['episodes_audited'],
                      'training_seed_successes': {seed: row['successes'] for seed, row in result['training_seeds'].items()},
                      'effect_change_pp': component_changes, 'descriptive_totals': result['descriptive_totals']}, ensure_ascii=True))


if __name__ == '__main__':
    main()
