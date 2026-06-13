# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-13 00:00] - none
- Read the NeuraLoc paper and identified the core method: implicit descriptor/context fields, distribution alignment, graph matching, and PnP pose estimation.
- Implemented a scaled reproduction pipeline and prepared the first compute submission.

### [2026-06-13 00:00] - method_runs
- Job `a033dc8f-1a2` executed the scaled NeuraLoc pipeline end to end and wrote `scoring/scores.json`.
- The result does not yet support the core claim because the first synthetic scene was nearly planar and PnP selected a mirrored pose with very large translation/rotation error.
- Job `d50cc2ce-f43` fixed the pose-convention issue and produced near-zero NeuraLoc localization error, but descriptor-only matching was also perfect. The benchmark has been adjusted to make descriptor-only matching non-trivial before claiming `core_claim`.

## Stop Justification
- Not stopped.
