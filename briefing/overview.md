# Overview

- **Paper ID:** 2503.06117
- **Title:** NeuraLoc: Visual Localization in Neural Implicit Map with Dual Complementary Features
- **Domain:** Computer Vision / Visual Localization / Neural Implicit Mapping
- **TL;DR:** The paper targets accurate 6-DoF indoor visual localization from compact neural scene maps, reporting strong median pose errors while greatly reducing map storage and training time versus prior NeRF-based localization.

## Short Summary

The benchmark problem is camera relocalization in pre-mapped indoor RGB-D scenes. A system receives a query image and must estimate its 6-DoF camera pose with respect to a scene map. The paper evaluates on Replica and 12-Scenes with median translation and rotation error, and also reports map storage and training time as efficiency constraints.

## Key Results

- Replica Room0: 0.51 cm median translation error and 0.08 degree median rotation error.
- 12-Scenes Office2/5b: 1.5 cm median translation error and 0.5 degree median rotation error.
- Office2/manolis efficiency report: 20 minutes training time and 15.48 MB model storage, compared with 1 hour and 788 MB for PNeRFLoc.
