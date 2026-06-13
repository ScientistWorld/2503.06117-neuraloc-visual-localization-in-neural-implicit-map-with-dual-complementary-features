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
