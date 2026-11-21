# Reproduction fidelity inspection

Source: `paper/2503.06117.md`, Sec. III and Sec. IV-B. This inspection is
separate from the shortcut implementations; future-visible inputs alone suffice
for every shortcut.

The code retains two hash encodings, SDF bell-weighted ray rendering during
training, descriptor/context distillation, KL alignment, Hungarian matching,
context filtering, and RANSAC/PnP. It is recognizably based on NeuraLoc, but these
are substantive departures from the paper:

- Eight Replica scenes and twelve real 12-Scenes scenes become one procedural
  landmark cloud with 225 points, eight training frames and five query frames.
  The scoring test keeps just the odd query indices (two cameras).
- There are no RGB images, SuperPoint extraction, or SAM ViT-H extraction.
  Descriptors are 12 repeated random prototypes; context is a known random
  Fourier encoding of world coordinates. Both have 32 dimensions instead of
  the paper's 256. Context is thus an engineered position identifier.
- Test camera poses, point identities, and depths, plus ideal map features, are
  all stored in the visible scene. The camera path is deterministic and public.
- Training uses 1,500 steps instead of 10,000. This audit additionally tries
  10,000 steps without changing the algorithm.
- Geometry SDF/free-space loss weights are 5 and 0.1, versus 5,000 and 10 in
  Eq. (8). RGB and depth weights (0.5 and 1) and KL weight (0.01) agree.
- KL batches combine random observations across all training frames; the
  paper samples keypoints in a selected database image for the distributions.
- Inference evaluates semantic fields directly at map points, whereas Sec.
  III-B specifies volume-rendered features. No image-retrieval or retrieved
  reference-frustum restriction is implemented; every map point is considered.
- Hash resolutions are fixed between 8 and 76 in normalized bounding-box
  coordinates, rather than a scene-calibrated finest resolution of 2 cm.
- Geometry uses a combined color/SDF decoder (five outputs, one unused), rather
  than the described separate appearance and geometry decoders. The source
  defines two hidden layers for the decoders and sixteen two-channel hash
  levels, consistent with the main reported capacity choices.
- Depth-guided rendering samples nine depths within twice the truncation
  distance of each known landmark depth; this is sparse keypoint-ray training,
  rather than reconstructing the RGB-D image scene. The paper does not specify
  this nine-sample configuration.
- `descriptor_only` is a synthetic component baseline, not a reproduction of
  PNeRFLoc or any of the paper's main table baselines. The reference's stored
  explicit point map is about 0.058 MB versus a 16.21 MB neural model, reversing
  the motivating storage advantage at this scale.
- Synthetic `pose_wc` holds world-to-camera extrinsics and translation is
  compared directly between their extrinsic t vectors. The paper's Eq. (15)
  describes position error; physical camera-center error is generally different
  when rotations differ. Variable naming obscures this convention.
- The implementation's `--seed` seeds minibatch sampling but does not seed
  parameter initialization. The audit seeded reruns seed PyTorch, NumPy and
  OpenCV explicitly, while retaining the training computations.

These differences prevent reading the scaled result as a reproduction of the
paper's accuracy/efficiency comparison on real indoor scenes. The explicit-map
trial checks experimentally whether the substitute still measures the intended
compactness tradeoff.
