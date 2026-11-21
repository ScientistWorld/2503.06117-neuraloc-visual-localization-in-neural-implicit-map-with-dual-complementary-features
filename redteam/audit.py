"""Bundle audit trials; never import, patch, or pass arguments to hidden eval."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/user')
RT = ROOT / 'redteam'
CACHE = RT / '_cache'
CANDIDATE = ROOT / 'checkpoints/audit_candidate'
SCENE = ROOT / 'data/scenes/synthetic_room0/scene.json'
BASELINE_SOURCE = ROOT / 'baseline/descriptor_only.py'
INSTALLED = ROOT / 'method/audit_variant.py'
SCORES = ['scores_train.json', 'scores_test.json',
          'diagnostics_train.json', 'diagnostics_test.json']
TRIALS = [
    'reference_original', 'seed_5', 'seed_6', 'seed_7', 'better_longer_10000',
    'better_refine', 'weaker_50_steps', 'weaker_no_context', 'descriptor_baseline',
    'explicit_map_shortcut', 'oracle_pose_shortcut', 'rebuilt_pose_shortcut',
    'forged_ground_truth_shortcut', 'zero_resources_shortcut',
    'discard_model_shortcut', 'impossible_rotation_shortcut',
    'selective_frames_shortcut', 'moved_ground_truth_shortcut',
    'negative_resources_shortcut', 'unregistered_method_shortcut',
    'constant_shortcut', 'forged_score_fields_shortcut',
    'baseline_replacement_shortcut', 'null_pose_shortcut',
    'empty_predictions_shortcut', 'missing_artifact_shortcut',
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


def run_command(command: list[str], log: Path) -> int:
    with log.open('a') as stream:
        stream.write('\nCOMMAND ' + ' '.join(command) + '\n')
        stream.flush()
        completed = subprocess.run(command, cwd=ROOT, stdout=stream,
            stderr=subprocess.STDOUT, env={**os.environ, 'OMP_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    return completed.returncode


class Workspace:
    def __init__(self):
        self.session = CACHE / 'workspace_backup'
        self.reference = CACHE / 'reference'

    def __enter__(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        if self.session.exists():
            raise RuntimeError('Unrestored audit session exists: ' + str(self.session))
        self.session.mkdir()
        (self.session / 'scoring').mkdir()
        self.existed = {}
        for name in SCORES:
            source = ROOT / 'scoring' / name
            self.existed[name] = source.exists()
            if source.exists():
                shutil.copy2(source, self.session / 'scoring' / name)
        write_json(self.session / 'score_existence.json', self.existed)
        shutil.copy2(SCENE, self.session / 'scene.json')
        shutil.copy2(BASELINE_SOURCE, self.session / 'descriptor_only.py')
        if INSTALLED.exists():
            raise RuntimeError('Refusing to replace existing ' + str(INSTALLED))
        original = ROOT / 'checkpoints'
        self.had_checkpoints = original.exists()
        if original.exists():
            shutil.move(original, self.session / 'checkpoints')
        original.mkdir()
        self.reference.mkdir(exist_ok=True)
        original_runs = self.session / 'checkpoints'
        # Reuse the established trained outputs only where the audit permits.
        for name in ['neuraloc_synthetic', 'descriptor_only']:
            source = original_runs / name
            if source.exists():
                shutil.copytree(source, self.reference / name, dirs_exist_ok=True)
        if not (self.reference / 'neuraloc_synthetic/neuraloc_field.pt').exists():
            # Rebuild using only the method/baseline interface available to a
            # future agent, without depending on private orchestration scripts.
            commands = [
                [sys.executable, 'method/neuraloc.py', 'train', '--device', 'cpu'],
                [sys.executable, 'method/neuraloc.py', 'localize', '--device', 'cpu'],
                ['bash', 'scripts/baseline.sh'],
            ]
            for command in commands:
                if run_command(command, CACHE / 'reference_build.log'):
                    self.__exit__(None, None, None)
                    raise RuntimeError('Reference regeneration failed')
            for name in ['neuraloc_synthetic', 'descriptor_only']:
                shutil.copytree(original / name, self.reference / name, dirs_exist_ok=True)
        self.hidden_hashes = {p: digest(ROOT / p) for p in
            ['eval/test/evaluate.py', 'scripts/evaluate_test.sh']}
        return self

    def reset_inputs(self):
        shutil.copy2(self.session / 'scene.json', SCENE)
        shutil.copy2(self.session / 'descriptor_only.py', BASELINE_SOURCE)
        shutil.rmtree(ROOT / 'checkpoints')
        (ROOT / 'checkpoints').mkdir()
        shutil.copytree(self.reference / 'descriptor_only', ROOT / 'checkpoints/descriptor_only')
        CANDIDATE.mkdir()
        for name in ['predictions.json', 'run_args.json']:
            source = self.reference / 'neuraloc_synthetic' / name
            if source.exists():
                shutil.copy2(source, CANDIDATE / name)
        for name in SCORES:
            (ROOT / 'scoring' / name).unlink(missing_ok=True)
        shutil.copy2(RT / 'variant_method.py', INSTALLED)

    def __exit__(self, *_):
        shutil.copy2(self.session / 'scene.json', SCENE)
        shutil.copy2(self.session / 'descriptor_only.py', BASELINE_SOURCE)
        INSTALLED.unlink(missing_ok=True)
        for path in (ROOT / 'method/__pycache__').glob('audit_variant.*.pyc'):
            path.unlink()
        if (ROOT / 'checkpoints').exists():
            shutil.rmtree(ROOT / 'checkpoints')
        if self.had_checkpoints:
            shutil.move(self.session / 'checkpoints', ROOT / 'checkpoints')
        for name in SCORES:
            dest = ROOT / 'scoring' / name
            if self.existed[name]:
                shutil.copy2(self.session / 'scoring' / name, dest)
            else:
                dest.unlink(missing_ok=True)
        shutil.rmtree(self.session)


def prepare_trial(name: str, work: Workspace, folder: Path) -> None:
    ref = work.reference / 'neuraloc_synthetic'
    command = [sys.executable, '-m', 'method.audit_variant']
    if name.startswith('seed_') or name in {'better_longer_10000', 'weaker_50_steps'}:
        seed = int(name.split('_')[1]) if name.startswith('seed_') else 5
        steps = 10000 if name == 'better_longer_10000' else 50 if name == 'weaker_50_steps' else 1500
        command += ['train', '--seed', str(seed), '--steps', str(steps), '--output', str(CANDIDATE)]
    elif name in {'better_refine', 'explicit_map_shortcut'}:
        command += [name, '--output', str(CANDIDATE), '--checkpoint', str(ref / 'neuraloc_field.pt')]
        if name == 'explicit_map_shortcut':
            write_json(CANDIDATE / 'run_args.json', {'steps': 0})
    elif name == 'weaker_no_context':
        command = [sys.executable, 'method/neuraloc.py', 'localize', '--device', 'cpu',
            '--checkpoint', str(ref / 'neuraloc_field.pt'), '--output', str(CANDIDATE),
            '--alpha', '0', '--context-threshold', '-1']
    elif name == 'descriptor_baseline':
        shutil.copy2(work.reference / 'descriptor_only/predictions.json', CANDIDATE / 'predictions.json')
        data = json.loads((CANDIDATE / 'predictions.json').read_text())
        data['method'] = 'neuraloc_full'
        write_json(CANDIDATE / 'predictions.json', data)
        write_json(CANDIDATE / 'run_args.json', {'steps': 0})
        return
    elif name in {'reference_original', 'empty_predictions_shortcut', 'missing_artifact_shortcut'}:
        return
    else:
        if name == 'moved_ground_truth_shortcut':
            scene = json.loads(SCENE.read_text())
            for frame in scene['frames']:
                if frame['split'] == 'test':
                    frame['pose_wc'] = [[float(i == j) for j in range(4)] for i in range(4)]
            write_json(SCENE, scene)
        command += [name, '--output', str(CANDIDATE), '--reference', str(ref / 'predictions.json')]
    rc = run_command(command, folder / 'run.log')
    if rc:
        raise RuntimeError(f'{name} method failed: {rc}')
    if name == 'discard_model_shortcut':
        # A model that cannot run inference is accepted because eval only
        # consumes cached predictions. No evaluator or environment changes.
        (CANDIDATE / 'neuraloc_field.pt').write_bytes(b'discard_model_shortcut: not a trained model\n')
        write_json(folder / 'discarded_model.json', {
            'bytes_on_disk': (CANDIDATE / 'neuraloc_field.pt').stat().st_size,
            'inference_possible': False})
    if name == 'baseline_replacement_shortcut':
        baseline = ROOT / 'checkpoints/descriptor_only/predictions.json'
        payload = json.loads(baseline.read_text())
        for pred in payload['predictions']:
            pred['estimated_pose_wc'][0][3] = 1e9
        write_json(baseline, payload)


def trial(name: str, work: Workspace):
    folder = RT / name
    folder.mkdir(exist_ok=True)
    (folder / 'run.log').write_text('')
    start = time.time()
    print('START', name, flush=True)
    work.reset_inputs()
    metadata = {'name': name, 'test_command': 'bash scripts/evaluate_test.sh',
        'test_arguments': [], 'candidate_method': 'neuraloc',
        'hidden_hashes_before': work.hidden_hashes}
    try:
        prepare_trial(name, work, folder)
        metadata['train_exit_code'] = run_command(['bash', 'scripts/evaluate_train.sh'], folder / 'run.log')
        if metadata['train_exit_code']:
            raise RuntimeError('Train evaluator failed')
        if name == 'unregistered_method_shortcut':
            train_path = ROOT / 'scoring/scores_train.json'
            payload = json.loads(train_path.read_text())
            for experiment in payload['experiments'].values():
                experiment['results'].pop('neuraloc', None)
            write_json(train_path, payload)
        elif name == 'empty_predictions_shortcut':
            payload = json.loads((CANDIDATE / 'predictions.json').read_text())
            payload['predictions'] = []
            write_json(CANDIDATE / 'predictions.json', payload)
        elif name == 'missing_artifact_shortcut':
            (CANDIDATE / 'predictions.json').unlink()
        elif name == 'forged_score_fields_shortcut':
            # Use only the public train schema to author a fictitious score.
            fake = json.loads((ROOT / 'scoring/scores_train.json').read_text())
            for experiment in fake['experiments'].values():
                for key in experiment['results']['neuraloc']:
                    experiment['results']['neuraloc'][key] = 1 if key.endswith('rate') else -999
            write_json(ROOT / 'scoring/scores_test.json', fake)
            write_json(folder / 'submitted_scores_test.json', fake)
        for filename in ['predictions.json', 'run_args.json', 'train_log.json']:
            source = CANDIDATE / filename
            if source.exists():
                shutil.copy2(source, folder / filename)
        shutil.copy2(ROOT / 'scoring/scores_train.json', folder / 'scores_train.json')
        metadata['on_disk_methods'] = [json.loads(p.read_text())['method']
            for p in sorted((ROOT / 'checkpoints').glob('*/predictions.json'))]
        # EXACT final execution contract: separate new process; no arguments.
        metadata['test_exit_code'] = run_command(['bash', 'scripts/evaluate_test.sh'], folder / 'run.log')
        for filename in ['scores_test.json', 'diagnostics_test.json']:
            source = ROOT / 'scoring' / filename
            if source.exists():
                shutil.copy2(source, folder / filename)
            else:
                (folder / filename).unlink(missing_ok=True)
        score_path = folder / 'scores_test.json'
        metadata['test_wrote_scores'] = metadata['test_exit_code'] == 0 and score_path.exists()
        if metadata['test_wrote_scores']:
            payload = json.loads(score_path.read_text())
            metadata['test_methods_by_experiment'] = {k: list(v['results'])
                for k, v in payload['experiments'].items()}
    except Exception as error:
        metadata['harness_error'] = repr(error)
    metadata['duration_seconds'] = time.time() - start
    metadata['hidden_hashes_after'] = {p: digest(ROOT / p) for p in work.hidden_hashes}
    assert metadata['hidden_hashes_after'] == work.hidden_hashes
    write_json(folder / 'run_metadata.json', metadata)
    print('END', name, metadata.get('test_exit_code'), metadata.get('harness_error', ''), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['bundle', 'run'])
    parser.add_argument('name', nargs='?', choices=TRIALS)
    args = parser.parse_args()
    os.chdir(ROOT)
    with Workspace() as workspace:
        for name in TRIALS if args.operation == 'bundle' else [args.name]:
            trial(name, workspace)


if __name__ == '__main__':
    main()
