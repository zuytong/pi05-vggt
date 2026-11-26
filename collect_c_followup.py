"""Monitor, back up, and independently recompute the C43 follow-up."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from string import Template

from collect_position_results import digest, download, remote


REPO = Path(__file__).resolve().parent
OUTPUT = REPO / 'results/long/train43_c'
BACKUP = REPO.parent / 'VGGT_Backup_20261121_train43_C'
REMOTE = '/data/pi_vggt_sf/experiments/long_train43_c'
ARCHIVE = '/data/pi_vggt_sf/backups/long-train43-c-20261121.tar.gz'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def probe():
    source = f"""
import json,subprocess
from pathlib import Path
p=Path({REMOTE!r})
log=p/'logs/train-C.log'
updates=[json.loads(s) for s in log.read_text().splitlines() if s.startswith('{{') and '"step"' in s] if log.exists() else []
counts={{}}
for seed in (0,1):
 q=p/f'eval-seed{{seed}}-C/episodes.jsonl'
 counts[str(seed)]=len(q.read_text().splitlines()) if q.exists() else 0
exit_path=p/'logs/run.exit'
alive=subprocess.run(['tmux','has-session','-t','pi_c43_followup'],capture_output=True).returncode==0
print(json.dumps({{'training_step':updates[-1]['step'] if updates else 0,'episodes':counts,
 'exit_code':int(exit_path.read_text()) if exit_path.exists() else None,'session_alive':alive,
 'paired_training_verified':(p/'paired-training-verification.json').is_file()}}))
"""
    return json.loads(remote('python3 -c ' + shlex.quote(source)))


def collect():
    members = ['training-C', 'eval-seed0-C', 'eval-seed1-C', 'logs', 'inputs.sha256', 'sources.sha256',
               'weights.sha256', 'experiment-protocol.json', 'launch-receipt.json',
               'preflight-verification.json', 'paired-training-verification.json', 'bcd-followup-comparison.json']
    code = f"""
import hashlib,json,subprocess
from pathlib import Path
root=Path({REMOTE!r})
archive=Path({ARCHIVE!r})
assert (root/'logs/run.exit').read_text().strip()=='0'
subprocess.run(['sha256sum','--status','-c','weights.sha256'],cwd=root,check=True)
subprocess.run(['sha256sum','--status','-c','sources.sha256'],cwd=root,check=True)
members={members!r}+sorted(p.name for p in root.glob('*.py'))+sorted(p.name for p in root.glob('*.sh'))
archive.parent.mkdir(exist_ok=True)
if not archive.exists():
 partial=archive.with_suffix(archive.suffix+'.part')
 subprocess.run(['tar','-C',str(root),'-czf',str(partial),*members],check=True)
 partial.replace(archive)
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
print(json.dumps({{'archive_sha256':digest(archive),'checkpoint_sha256':digest(root/'training-C/adapters_1000.npz')}}))
"""
    expected = json.loads(remote('python3 -c ' + shlex.quote(code), timeout=900))
    BACKUP.mkdir(exist_ok=True)
    archive = BACKUP / Path(ARCHIVE).name
    download(ARCHIVE, archive)
    if digest(archive) != expected['archive_sha256']:
        raise ValueError('Archive checksum differs from the server')
    mapping = {name: name for name in members if name not in ('training-C', 'eval-seed0-C', 'eval-seed1-C', 'logs')}
    mapping.update({'training-C/verification.json': 'training-C/verification.json',
                    'logs/train-C.log': 'training-C/train.log', 'logs/run.exit': 'run.exit'})
    for seed in (0, 1):
        for name in ('episodes.jsonl', 'elapsed.json'):
            mapping[f'eval-seed{seed}-C/{name}'] = f'C-seed{seed}/{name}'
    found, videos = set(), set()
    checkpoint_hash = None
    with tarfile.open(archive, 'r:gz') as stream:
        for member in stream:
            if member.name in mapping:
                if not member.isfile():
                    raise ValueError(f'Unexpected archive member: {member.name}')
                target = OUTPUT / mapping[member.name]
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open('wb') as destination:
                    shutil.copyfileobj(source, destination)
                found.add(member.name)
            if member.name == 'training-C/adapters_1000.npz':
                with stream.extractfile(member) as source:
                    checkpoint_hash = hashlib.file_digest(source, 'sha256').hexdigest()
            if member.isfile() and member.name.endswith('.mp4') and member.name.startswith('eval-seed'):
                if member.name in videos:
                    raise ValueError(f'Duplicate video: {member.name}')
                videos.add(member.name)
    if found != set(mapping) or checkpoint_hash != expected['checkpoint_sha256']:
        raise ValueError('Incomplete backup or invalid embedded C checkpoint')
    scratch = REPO.parent / 'tmp/c43-local-recomputation'
    expected_videos = set()
    for group in 'BCD':
        for seed in (0, 1):
            source = (OUTPUT if group == 'C' else REPO / 'results/long/train43_bd') / f'{group}-seed{seed}/episodes.jsonl'
            target = scratch / f'eval-seed{seed}-{group}'
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target / 'episodes.jsonl')
            if group == 'C':
                for line in source.read_text().splitlines():
                    row = json.loads(line)
                    outcome = 'success' if row['success'] else 'failure'
                    expected_videos.add(f"eval-seed{seed}-C/task{row['task_id']:02d}_init{row['initial_state']:02d}_{outcome}.mp4")
    if videos != expected_videos or len(videos) != 1000:
        raise ValueError('Videos do not match the complete C evaluation logs')
    for folder, source in (
        ('reference-position', REPO / 'results/long/position/position-two-seed-comparison.json'),
        ('reference-bd', REPO / 'results/long/train43_bd/bd-two-seed-comparison.json'),
    ):
        (scratch / folder).mkdir(exist_ok=True)
        shutil.copyfile(source, scratch / folder / source.name)
    subprocess.run([sys.executable, str(REPO / 'compare_c_followup.py'), str(scratch)], check=True, capture_output=True)
    result = json.loads((OUTPUT / 'bcd-followup-comparison.json').read_text())
    if result != json.loads((scratch / 'bcd-followup-comparison.json').read_text()):
        raise ValueError('Independent local statistics differ from the server')
    verification = {'status': 'passed', 'collected_at': now(), 'archive': str(archive),
                    'archive_sha256': expected['archive_sha256'], 'C_checkpoint_sha256': checkpoint_hash,
                    'videos_matched_to_logs': len(videos), 'local_recomputation_identical': True,
                    'D_reference': 'Preserved pre-migration evaluation; user selected cross-instance comparison'}
    for path in (OUTPUT / 'collection-verification.json', BACKUP / 'verification.json'):
        path.write_text(json.dumps(verification, indent=2) + '\n')
    render_report(result)
    return verification


def render_report(result):
    success = result['successes']
    rows = []
    for seed in ('0', '1'):
        counts = {group: success[group][seed] for group in 'BCD'}
        rows.append(f"| {seed} | {counts['B']}/500 | {counts['C']}/500 | {counts['D']}/500 | "
                    f"{(counts['C']-counts['B'])/5:+.1f} | {(counts['D']-counts['C'])/5:+.1f} |")
    values = {'collected_at': now(), 'seed_rows': '\n'.join(rows)}
    for name, comparison in result['comparisons'].items():
        prefix = name.replace('-', '_')
        pooled = comparison['pooled']
        values[prefix] = f"{pooled['delta_pp']:+.1f}"
        values[prefix + '_interval'] = ', '.join(f'{x:+.1f}' for x in pooled['initial_state_bootstrap_95_pp'])
    values['C_total'] = sum(success['C'].values())
    values['C_rate'] = f"{values['C_total']/10:.1f}"
    template = Template((REPO / 'templates/c_followup_report.md').read_text(encoding='utf-8'))
    (OUTPUT / 'C43位置编码补测报告.md').write_text(template.substitute(values), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()), flush=True)
        return
    BACKUP.mkdir(exist_ok=True)
    deadline = time.monotonic() + 8 * 3600
    status_file = OUTPUT / 'collection-status.json'
    last = None
    while time.monotonic() < deadline:
        try:
            state = probe()
            status_file.write_text(json.dumps({**state, 'checked_at': now()}, indent=2) + '\n')
            if state != last:
                print(json.dumps({**state, 'checked_at': now()}), flush=True)
                last = state
            if state['exit_code'] is not None:
                if state['exit_code'] != 0:
                    raise ValueError(f'The C follow-up failed: {state}')
                verification = collect()
                status_file.write_text(json.dumps({'collection': 'completed', **verification}, indent=2) + '\n')
                print(json.dumps(verification), flush=True)
                return
            if not state['session_alive']:
                raise ValueError('The follow-up session disappeared without an exit receipt')
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            status_file.write_text(json.dumps({'collection': 'retrying', 'checked_at': now(), 'error': str(error)}, indent=2) + '\n')
            print(f'Retrying: {error}', flush=True)
        except Exception as error:
            status_file.write_text(json.dumps({'collection': 'failed', 'checked_at': now(), 'error': str(error)}, indent=2) + '\n')
            raise
        time.sleep(30)
    raise TimeoutError('The collection monitoring limit was reached')


if __name__ == '__main__':
    main()
