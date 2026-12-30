**English** · [繁體中文](zh-TW/POSE-SIMILARITY.md) · [Documentation Index](README.md)

# Pose Similarity: Body Arrangement and Joint Relationships

## User Intent and Current Baseline

For pose search over adult private media, the working product assumption is that users primarily want to find similar body arrangements rather than the same person, clothing, or background. The priority order below still requires manual "similar / not similar" human ratings to validate; geometric unit tests alone do not prove user preference.

1. Torso orientation in the image plane and the relative angle between torso and thighs.
2. Lower-body arrangement such as leg spread, a raised leg, and knee bend.
3. Fine details such as arm position relative to the torso and elbow bend.
4. Reliable front / side / back viewpoint cues. Left-right mirrors, translations, and scaling are treated as similar.
5. Multi-person scenes may also depend on the relative arrangement of the entire group; the current pose axis only answers whether one pair of people matches.

The existing scorer already had part-weighted RMS of bone directions, mirror comparison, query bone coverage, and low-confidence filtering. Both torso and thighs already carried a weight of 5 rather than equal weights across all body parts. However, per-bone direction error cannot directly distinguish same-direction offsets from opposite-direction offsets between adjacent bones. For example, if two adjacent bones each deviate by 30°, shifting them in the same direction preserves their included angle, while shifting them in opposite directions changes it by 60° — yet the old score could remain identical.

## Scoring Design

Reusing the existing 14 2D bone directions, query-time scoring computes 10 signed relational angle pairs: left and right torso/thigh, leg spread, both knees, left and right torso/upper-arm, both elbows, and relative shoulder-to-hip orientation. Each pair requires both bones to exceed the confidence threshold in both the query and candidate, and its weight is multiplied by the minimum of all four confidence values. Angle signs are preserved, and the ±180° wrap-around boundary is handled via the shortest circular difference.

The total distance is the bone direction error plus `joint_angle_weight × joint_angle_error`, the occlusion penalty, and the reliable viewpoint difference, clamped to 0–1. The joint error is the weighted RMS of the angular differences divided by 180°. Identical poses add zero distance; global rotation is still governed by the bone direction term so standing and lying poses are not conflated.

In `config/pose_config.yaml`, `joint_angle_weight` defaults to 0.25 as an initial uncalibrated value; setting it to 0 reverts to the previous scoring behavior. The four strictness tiers and the default "Loose" tier are kept, so candidates with larger joint-arrangement differences may rank lower or fall outside the original threshold. Existing descriptors and mirror handling are reused, so no index rebuild or model download is required. Photos, video frames, person instances, and combined search all share this distance core.

The pose inspector lists the angular difference, confidence, and weight for all 10 relational pairs. Missing data is displayed as "Not comparable" rather than zero degrees. Occlusion penalty, joint penalty, and viewpoint penalty are reported separately (an earlier version erroneously folded the viewpoint penalty into the occlusion penalty, which is now fixed).

## Known Limitations and Verification

- This is image-plane geometry: it cannot recover 3D depth, exact pelvic tilt, spinal curvature, or physical contact relationships.
- If the pose detector guesses an occluded joint incorrectly with high confidence, this scoring cannot fix the underlying keypoint.
- Multi-person photos and video frames still pick the best single-person pair, which does not represent whether all people share matching poses or interactions.
- DINO fusion is an optional appearance reranker; pure pose distance remains the candidate admission gate.
- Tests use synthetic skeletons covering leg spread and bending, mirroring, occlusion, angle wrap-around, unchanged index descriptors, photo/video-frame scoring parity, and API inspection payloads. Accuracy has not been measured against a private library.

Actual calibration should stratify samples by full-body / half-body, front / side / back view, and single-person / multi-person scenes, manually rate whether top results look similar while inspecting the closest candidates rejected by the threshold, and then tune `joint_angle_weight` and strictness accordingly.
