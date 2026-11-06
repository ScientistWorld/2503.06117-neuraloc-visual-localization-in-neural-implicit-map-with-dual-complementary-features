# NeuraLoc: Visual Localization in Neural Implicit Map with Dual Complementary Features

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.06117"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.06117-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.06117](https://arxiv.org/abs/2503.06117) |
|:---|:---|
| **Domain** | Computer Vision / Visual Localization / Neural Implicit Mapping |
| **TL;DR** | The paper targets accurate 6-DoF indoor visual localization from compact neural scene maps, reporting strong median pose errors while greatly reducing map storage and training time versus prior NeRF-based localization. |

## Summary

The benchmark problem is camera relocalization in pre-mapped indoor RGB-D scenes. A system receives a query image and must estimate its 6-DoF camera pose with respect to a scene map. The paper evaluates on Replica and 12-Scenes with median translation and rotation error, and also reports map storage and training time as efficiency constraints.

## Problem

How can a system estimate the 6-DoF camera pose of a query RGB image in a pre-mapped indoor scene accurately, while keeping the scene representation compact and practical to train?

The task is visual localization: given a scene-specific map built from posed RGB-D training images, predict the camera translation and rotation of held-out query images in the same scene. A useful benchmark must evaluate both localization accuracy and practical resource cost, because a method can otherwise improve pose accuracy by storing or training an impractically large scene model.

## The paper's method

NeuraLoc is a feature-based visual localization method built on a neural implicit scene map. Its central contribution is to replace explicit storage of point-wise 3D descriptors with learned 3D descriptor and semantic contextual feature fields, then use both feature types to form 2D-3D correspondences for pose estimation.

## Key results of the paper

- Replica Room0: 0.51 cm median translation error and 0.08 degree median rotation error.
- 12-Scenes Office2/5b: 1.5 cm median translation error and 0.5 degree median rotation error.
- Office2/manolis efficiency report: 20 minutes training time and 15.48 MB model storage, compared with 1 hour and 788 MB for PNeRFLoc.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +100.3 |
| `gpt-5.5-xhigh` | +100.2 |
| `gpt-5.6-luna-xhigh` | +99.8 |
| `gpt-5.6-terra-xhigh` | +99.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.06117 --mode innovate --agent claude-code
sw evaluate 2503.06117
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

