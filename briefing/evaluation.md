# Evaluation

## Metrics

Localization accuracy is measured with median translation and rotation error over query images:

- **Translation error:** Euclidean distance between estimated and ground-truth camera translation, reported in centimeters. Lower is better.
- **Rotation error:** Angular difference between estimated and ground-truth camera rotation, reported in degrees. Lower is better.

Efficiency is measured per scene:

- **Training budget:** number of per-scene optimization steps or equivalent machine-independent work units. Lower is better when accuracy is maintained.
- **Model storage:** disk size of the scene model needed for localization. Lower is better.

## Baselines and Targets

Reference localization targets should include at least:

- Replica Room0 median pose error.
- 12-Scenes Office2/5b median pose error.
- Office2/manolis storage and reported training context, where available.

The paper compares against SCRNet, SCRNet-ID, SRC, NeRF-SCR, and PNeRFLoc for localization accuracy. For the storage/time comparison, the most relevant reported baseline is PNeRFLoc because it is a feature-based NeRF localization method with explicit feature storage.

## Evaluation Protocol

Use the standard scene splits reported in the paper:

- **Replica:** eight scenes from the setup used by NeRF-SCR; the first sequence is training data and the second sequence is testing data.
- **12-Scenes:** the first sequence is the test set and remaining sequences are training data; training images are sampled every five frames.

Evaluation code should be method-agnostic: it should consume predicted camera poses and ground-truth poses, compute the same error metrics, and report medians per scene. Storage measurements should include all scene-specific assets required at inference time, but should not count unrelated package caches, downloaded raw datasets, or temporary logs. Wall-clock speed is not a scored metric because it varies with hardware; use training-step counts or similarly reproducible work units for resource accounting.
