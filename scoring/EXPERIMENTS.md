# Experiment Overview

Both experiments are scored on hidden query views generated at test time; the same measurements on the public validation queries are written to `scores_train.json`.

## room_localization (weight 0.6)
Establishes whether a system can recover held-out camera poses accurately in ordinary room-scale indoor scenes (three rooms), the regime of the paper's main benchmark. Local evidence repeats across surfaces with the same texture, so a useful method has to resolve which of several similar-looking places a keypoint belongs to. Accuracy is reported as median and 90th-percentile position error, median rotation error and the fraction of queries within 5 cm / 5 degrees. The size of the scene map the localizer actually runs from is measured alongside, because the claim under test is accurate localization *with a compact map*; a run that fails to localize is charged the maximum map size.

## large_scene_localization (weight 0.4)
Establishes how localization holds up in a larger, more repetitive office (identical cabinets, shared wall appearance, sparser mapping coverage, larger viewpoint changes, more spurious detections): the setting the paper itself names as its limitation. It reports median position / rotation error, success rate and map size as above. The reference leaves substantial room for improvement here.

## Paper Reference Entries
`reference.json` keeps the paper's Replica Room0, 12-Scenes Office2/5b and Office2/manolis numbers under `_paper_reported` for context. They are not on this benchmark's scale and are not scored.
