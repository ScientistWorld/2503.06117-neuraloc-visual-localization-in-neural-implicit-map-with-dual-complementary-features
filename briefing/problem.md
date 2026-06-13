# Problem Definition

## Research Question

How can a system estimate the 6-DoF camera pose of a query RGB image in a pre-mapped indoor scene accurately, while keeping the scene representation compact and practical to train?

The task is visual localization: given a scene-specific map built from posed RGB-D training images, predict the camera translation and rotation of held-out query images in the same scene. A useful benchmark must evaluate both localization accuracy and practical resource cost, because a method can otherwise improve pose accuracy by storing or training an impractically large scene model.

## Why It Matters

Reliable visual localization is needed for robotics, augmented reality, and camera relocalization in known environments. Indoor scenes are challenging because repeated structures, viewpoint changes, lighting, and material effects can create ambiguous image evidence.

## Success Criteria

A successful solution should:

- Produce low median translation and rotation error on held-out query images.
- Work across synthetic and real-world indoor RGB-D localization datasets.
- Avoid excessive per-scene storage.
- Keep per-scene training time within a practical range.
