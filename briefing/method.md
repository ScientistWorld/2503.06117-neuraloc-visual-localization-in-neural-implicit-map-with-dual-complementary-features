# Paper's Method

## Key Contribution

NeuraLoc is a feature-based visual localization method built on a neural implicit scene map. Its central contribution is to replace explicit storage of point-wise 3D descriptors with learned 3D descriptor and semantic contextual feature fields, then use both feature types to form 2D-3D correspondences for pose estimation.

## Approach

For each scene, NeuraLoc reconstructs a neural implicit map from posed RGB-D images. The map has separate geometry and semantic branches with multi-resolution hash encodings. The geometry branch predicts color and signed distance values and is trained with RGB, depth, SDF, and free-space losses.

The semantic branch predicts two complementary fields: a keypoint descriptor field distilled from SuperPoint features and a contextual semantic feature field distilled from SAM features. Distillation aligns rendered 3D features to 2D feature maps. A descriptor similarity distribution alignment loss further reduces the domain gap between 2D descriptors and rendered 3D descriptors by matching 2D-2D and 2D-3D similarity distributions over sampled keypoints.

At localization time, the method extracts query-image keypoints, descriptors, and semantic contextual features. Candidate 3D points are selected from the retrieved reference-image frustum, and their descriptors and contextual features are rendered from the implicit map. Matching scores combine descriptor similarity with contextual-feature similarity; low contextual-similarity candidates are filtered. The resulting bipartite matching problem is solved with the Hungarian algorithm, and the matched 2D-3D correspondences are passed to RANSAC plus PnP to estimate the 6-DoF pose.

## Main Claims

- **Primary claim:** NeuraLoc achieves accurate visual localization on Replica and 12-Scenes, outperforming or matching recent regression-based and NeRF-based localization methods.
- **Efficiency claim:** It keeps scene model storage much smaller and training faster than the closest point-based NeRF localization baseline.
- **Component claims:** Separate semantic encoding, contextual-feature filtering, graph matching, and descriptor similarity alignment all improve localization robustness.

## Reproduction in This Gym (`method/neuraloc.py`)

The implementation follows Sections III-A/B and IV-B of the paper on the scaled procedural benchmark:

| Component | Paper | This gym |
|---|---|---|
| Training iterations | 10,000 | 10,000 per scene |
| Hash encodings | separate geometry / semantic, 16 levels x 2 features, finest 2 cm | same; table size 2^12 per level (paper does not state it; chosen on the dev slice among 2^12/2^13/2^14), stored in fp16 |
| Decoders | geometry + appearance 2-layer MLPs (32), descriptor + context 2-layer MLPs (128) | same (SDF and colour decoders separate) |
| Rendering | SDF bell weights, Eqs. 2-4 | same; depth-guided samples (11 within +-2 tr) plus 6 free-space samples per ray |
| Losses | RGB 0.5, depth 1, SDF 5000, free space 10, distillation 1, similarity-distribution KL 0.01 | same; KL on keypoints sampled from one selected database frame per step, temperature 0.1 |
| Feature targets | SuperPoint (256-d) and SAM ViT-H (256-d) maps | 32-d synthetic descriptor / context observations at keypoints |
| Localization | retrieved reference frustum, rendered features, Eq. 12 scores, context filter, Hungarian, RANSAC+PnP | same: top-2 retrieval by mean context feature, candidates in the retrieved frusta, features volume-rendered along rays from the reference camera, alpha = 1, context threshold 0.6, Hungarian on the 8 best candidates per keypoint, EPnP-RANSAC (2000 iterations, 3 px) |

The map directory holds the fp16 field (~0.63 MB), the mapped 3D landmark positions and the database poses / global descriptors used for retrieval. `baseline/explicit_map.py` provides the explicit per-point feature map comparator (same localizer, stored features) and a descriptor-only nearest-neighbour baseline.
