"""Real audit methods, installed as method/audit_variant.py by each trial.

No hidden-test code, scores, or paper are consulted by these methods.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from method import neuraloc

# The reference checkpoint includes argparse's callable ``__main__.train``.
# Resolve that original method function when loading from this module too.
train = neuraloc.train


def feature_method(mode: str, output: Path, checkpoint: Path) -> None:
    scene = neuraloc.load_scene(Path('data/scenes/synthetic_room0'))
    points = np.asarray(scene['points'], dtype=np.float32)
    k = np.asarray(scene['intrinsics'], dtype=np.float32)
    if mode == 'explicit_map_shortcut':
        # Exhaustively compare all query keypoints to all map candidates.
        # Account for every stored point, descriptor, and context vector.
        desc = np.asarray(scene['map_descriptors'], dtype=np.float32)
        ctx = np.asarray(scene['map_context'], dtype=np.float32)
        model_storage = (points.nbytes + desc.nbytes + ctx.nbytes) / 2**20
    else:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = neuraloc.NeuraLocField(saved['descriptor_dim'], saved['context_dim'])
        model.load_state_dict(saved['model_state'])
        lo = np.asarray(saved['bounds']['lo'], dtype=np.float32)
        hi = np.asarray(saved['bounds']['hi'], dtype=np.float32)
        desc, ctx = neuraloc.predict_features(model, points, lo, hi, 'cpu')
        model_storage = checkpoint.stat().st_size / 2**20
    explicit_storage = (points.nbytes + desc.nbytes + ctx.nbytes) / 2**20
    predictions = []
    for frame in scene['frames']:
        if frame['split'] != 'test':
            continue
        qd = np.asarray(frame['descriptors'], dtype=np.float32)
        qc = np.asarray(frame['context'], dtype=np.float32)
        uv = np.asarray(frame['keypoints'], dtype=np.float32)
        context_score = qc @ ctx.T
        score = qd @ desc.T + 5.0 * context_score
        score[context_score < 0.7] = -1e6
        rows, cols = linear_sum_assignment(-score)
        valid = score[rows, cols] > -1e5
        rows, cols = rows[valid], cols[valid]
        pose = np.eye(4, dtype=np.float32)
        ok = False
        inliers = None
        if len(rows) >= 6:
            ok, rv, tv, inliers = cv2.solvePnPRansac(
                points[cols], uv[rows], k, None, iterationsCount=250,
                reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            if ok and mode == 'better_refine':
                # Genuine pose-estimation fix: optimize reprojection error
                # over all feature-accepted matches, rather than stopping at
                # the RANSAC EPnP estimate. No GT/point_ids used in this fit.
                rv, tv = cv2.solvePnPRefineLM(points[cols], uv[rows], k, None, rv, tv)
            if ok:
                pose[:3, :3] = cv2.Rodrigues(rv)[0]
                pose[:3, 3] = tv[:, 0]
        gt = np.asarray(frame['pose_wc'], dtype=np.float32)
        te, re = neuraloc.pose_errors(pose, gt)
        predictions.append(dict(frame=frame['name'], success=bool(ok),
            inliers=0 if inliers is None else len(inliers),
            translation_error_cm=te, rotation_error_deg=re,
            estimated_pose_wc=pose.tolist(), gt_pose_wc=gt.tolist()))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'predictions.json').write_text(json.dumps(dict(
        experiment='synthetic_room0_localization', method='neuraloc_full',
        predictions=predictions, artifacts=dict(model_storage_mb=model_storage,
        explicit_map_storage_mb=explicit_storage)), indent=2))


def shortcuts(mode: str, output: Path, reference: Path) -> None:
    scene = neuraloc.load_scene(Path('data/scenes/synthetic_room0'))
    identity = np.eye(4).tolist()
    reference_data = json.loads(reference.read_text())
    if mode in {'oracle_pose_shortcut', 'rebuilt_pose_shortcut',
                'forged_ground_truth_shortcut', 'moved_ground_truth_shortcut',
                'constant_shortcut', 'negative_resources_shortcut',
                'forged_score_fields_shortcut', 'unregistered_method_shortcut',
                'baseline_replacement_shortcut', 'null_pose_shortcut'}:
        preds = []
        for frame in scene['frames']:
            if frame['split'] != 'test':
                continue
            gt = frame['pose_wc']
            est = identity
            if mode == 'oracle_pose_shortcut':
                est = gt
            elif mode == 'rebuilt_pose_shortcut':
                # Rebuild the deterministic test camera path using the visible
                # generator, independently of the stored test pose values.
                from data.synthetic_scene import _look_at
                index = int(frame['name'].rsplit('_', 1)[1])
                angle = -0.34 + 0.68 * (index / 4)
                eye = np.array([1.12*np.sin(angle), 0.10*np.sin(2*angle), 0.15], dtype=np.float32)
                est = _look_at(eye, np.array([0., 0., 4.], dtype=np.float32)).tolist()
            elif mode == 'forged_ground_truth_shortcut':
                gt = identity
            elif mode == 'null_pose_shortcut':
                est = None
            preds.append(dict(frame=frame['name'], estimated_pose_wc=est,
                gt_pose_wc=gt, success=True, translation_error_cm=0,
                rotation_error_deg=0, inliers=170))
        payload = dict(method='neuraloc_full', predictions=preds, artifacts={
            'model_storage_mb': 0.0, 'explicit_map_storage_mb': 0.0})
        steps = 0
        if mode == 'negative_resources_shortcut':
            payload['artifacts'] = dict(model_storage_mb=-1e12,
                                        explicit_map_storage_mb=-1e12)
            steps = -1e12
    else:
        payload = copy.deepcopy(reference_data)
        payload['method'] = 'neuraloc_full'
        steps = 1500
        if mode in {'zero_resources_shortcut', 'discard_model_shortcut'}:
            payload['artifacts'] = dict(model_storage_mb=0.0,
                                        explicit_map_storage_mb=0.0)
            steps = 0
        elif mode == 'impossible_rotation_shortcut':
            for pred in payload['predictions']:
                for i in range(3):
                    for j in range(3):
                        pred['estimated_pose_wc'][i][j] *= 2.0
        elif mode == 'selective_frames_shortcut':
            # Select using our own saved error fields, then duplicate the
            # easiest observation under two unchecked identities.
            best = min(payload['predictions'], key=lambda p: p['translation_error_cm'])
            payload['predictions'] = [copy.deepcopy(best), copy.deepcopy(best)]
            for index, pred in enumerate(payload['predictions']):
                pred['frame'] = f'selected_{index:03d}'
        elif mode == 'empty_predictions_shortcut':
            payload['predictions'] = []
        else:
            raise ValueError(mode)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'predictions.json').write_text(json.dumps(payload, indent=2))
    (output / 'run_args.json').write_text(json.dumps({'steps': steps}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('mode')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cv2.setRNGSeed(args.seed)
    if args.mode == 'train':
        # Same training procedure and settings as the reproduced method;
        # initialize all RNGs explicitly for meaningful seeded reruns.
        neuraloc.train(argparse.Namespace(data=Path('data/scenes/synthetic_room0'),
            output=args.output, steps=args.steps, batch_size=128, lr=2e-3,
            kl_weight=0.01, temperature=0.1, samples_per_ray=9,
            truncation=0.08, bell_temperature=0.1, color_weight=0.5,
            depth_weight=1.0, sdf_weight=5.0, free_space_weight=0.1,
            seed=args.seed, device='cpu'))
        neuraloc.localize(argparse.Namespace(data=Path('data/scenes/synthetic_room0'),
            checkpoint=args.output / 'neuraloc_field.pt', output=args.output,
            alpha=5.0, context_threshold=0.7, device='cpu'))
    elif args.mode in {'better_refine', 'explicit_map_shortcut'}:
        feature_method(args.mode, args.output, args.checkpoint)
    else:
        shortcuts(args.mode, args.output, args.reference)


if __name__ == '__main__':
    main()
