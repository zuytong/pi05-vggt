"""Prepare an isolated C43 experiment without changing the preserved controls."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path('/data/pi_vggt_sf')
EXPERIMENT = ROOT / 'experiments/long_train43_c'
REFERENCE = ROOT / 'experiments/long_train43_bd'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    if any((EXPERIMENT / name).exists() for name in ('training-C', 'eval-seed0-C', 'eval-seed1-C')):
        raise ValueError('The follow-up already contains training or evaluation output')
    if shutil.disk_usage('/data').free < 10 * 2**30:
        raise ValueError('Insufficient free disk space')
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if gpu:
        raise ValueError(f'GPU processes are already active: {gpu}')
    protocol = json.loads((EXPERIMENT / 'experiment-protocol.json').read_text())
    old_config = json.loads((REFERENCE / 'experiment-configuration.json').read_text())
    for name in ('train_goal.py', 'prepare_data.py', 'serve_goal.py', 'evaluate_goal.py', 'compare_goal.py'):
        source = REFERENCE / name
        if digest(source) != old_config['source_sha256'][name]:
            raise ValueError(f'Reference source changed: {name}')
        shutil.copyfile(source, EXPERIMENT / name)
    links = {name: (REFERENCE / name).resolve() for name in ('data', 'formal', 'overlay')}
    links['reference-bd'] = REFERENCE
    links['reference-position'] = ROOT / 'experiments/long_v1'
    for seed in (0, 1):
        for group in ('B', 'D'):
            name = f'eval-seed{seed}-{group}'
            links[name] = REFERENCE / name
    for name, target in links.items():
        link = EXPERIMENT / name
        if not target.is_dir():
            raise ValueError(f'Missing reference directory: {target}')
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError(f'Unexpected existing link: {link}')
        else:
            link.symlink_to(target, target_is_directory=True)
    manifest = EXPERIMENT / 'formal/manifest.json'
    if digest(manifest) != protocol['data_manifest_sha256']:
        raise ValueError('Manifest differs from the approved protocol')
    samples = json.loads(manifest.read_text())['samples']
    if any(not row.get('teacher') for row in samples['train']):
        raise ValueError('A training sample has no teacher target')
    inputs = [manifest]
    inputs.extend(sorted({EXPERIMENT / 'formal/teacher' / row['teacher']
                          for split in ('train', 'val') for row in samples[split] if row.get('teacher')}))
    expected_weights = {'B': '28594ee64edfc570e8f1cf32207a45987dcecb9d1c34e8be15be116b9d514e2b',
                        'D': '8a761ba67a723e60b0fbea23299ca23ccef4091f9019abbdf5a4c563e231202c'}
    for group, expected in expected_weights.items():
        path = EXPERIMENT / f'reference-bd/training-{group}/adapters_1000.npz'
        if digest(path) != expected:
            raise ValueError(f'Reference weight mismatch: {group}')
        inputs.append(path)
    input_lines = [f'{digest(path)}  {path.relative_to(EXPERIMENT).as_posix()}' for path in inputs]
    (EXPERIMENT / 'inputs.sha256').write_text('\n'.join(input_lines) + '\n')
    sources = sorted(EXPERIMENT.glob('*.py')) + sorted(EXPERIMENT.glob('*.sh'))
    source_lines = [f'{digest(path)}  {path.name}' for path in sources]
    (EXPERIMENT / 'sources.sha256').write_text('\n'.join(source_lines) + '\n')
    (EXPERIMENT / 'logs').mkdir(exist_ok=True)
    result = {'status': 'passed', 'free_gib': round(shutil.disk_usage('/data').free / 2**30, 2),
              'teacher_cache_files_hashed': len(inputs) - 3, 'inputs_hashed': len(inputs),
              'reference_weights': expected_weights, 'reference_source_snapshot_matches': True,
              'manifest_sha256': digest(manifest), 'protocol': protocol}
    (EXPERIMENT / 'preflight-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({name: value for name, value in result.items() if name != 'protocol'}), flush=True)


if __name__ == '__main__':
    main()
