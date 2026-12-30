**English** · [繁體中文](zh-TW/SIMILARITY-AND-COMPOSITION.md) · [Documentation Index](README.md)

# Visual Similarity, Pose, Clothing & Multi-Slot Composition

Standard reverse-image search only finds pictures that look broadly alike. OwnLens lets you search by **specific visual aspects**—**Pose**, **Clothing**, **Scene**, **Person**, and **Overall**—either one at a time or combined across up to five different reference images and video frames.

---

## Single-Source Similarity Search

From any photo detail view, video player, or Saved Moment card, you can run instant similarity search:

- **Find similar (Overall):** Combines semantic (SigLIP2 / OpenCLIP) and visual (DINOv2) similarity for strong composition, subject, and lighting matches.
- **By individual axis:** Jump directly to **Pose**, **Clothing**, **Scene**, **Person** (when face recognition is enabled), or **Coverage**.
- **Search by external image:** Drag an image file straight onto the top search bar (or click the image button). The file is processed **strictly in memory** (up to **25 MB**)—it is never written to disk or added to your library index. You can even combine a dragged image with natural-language text or filter down to **Saved moments** only.
- **From any paused video timestamp:** Pause any indexed video and press **`Enter`** or **`S`** to analyze that exact frame on the spot and search immediately. See [Video & Saved Moments](VIDEO-AND-MOMENTS.md#instant-on-the-fly-video-frame-similarity).

---

## Understanding Each Visual Axis

| Axis | What it compares | Underlying models | Multi-person handling |
| --- | --- | --- | --- |
| **Overall** | Whole-frame look, composition, color, and subject | SigLIP2 / OpenCLIP + DINOv2 | Whole image / frame |
| **Pose** | Body posture, limb angles, and orientation | RTMPose + YOLOX (Halpe-26) | Pick a specific person |
| **Clothing** | Outfit style, pattern, and colors (excluding skin & background) | NudeNet covered-body boxes + skeleton + DINOv2/CLIP/color (or optional SAM 2.1 recipe) | Pick a specific person |
| **Scene** | Location and background **with people excluded** | Pose mask (or optional SAM 2.1 silhouette) + DINOv2 | Whole image / frame |
| **Person** | Facial identity | InsightFace `buffalo_l` (opt-in) | Pick a specific face |

### Pose Search
OwnLens extracts 2D Halpe-26 body skeletons using RTMPose and scores posture similarity using:
- **14 weighted bone directions** (torso and thighs carry the highest weight).
- **10 directed joint-angle relationships** (torso-to-thigh, leg spread, knees, torso-to-upper-arm, elbows, and shoulder-to-hip relative orientation).
- **Invariant matching:** Left/right **mirroring**, **scale**, and **position** in the frame are automatically treated as similar.
- **Four strictness levels** plus an optional facing-direction cue (front / side / back).

> Deep dive: See [Pose similarity scoring](POSE-SIMILARITY.md) for the exact math and tuning options in `config/pose_config.yaml`.

### Clothing Search
A common failure of pixel-based clothing segmentation is confusing bare skin (in swimwear or lingerie) with clothes. OwnLens takes a different approach:
- Uses NudeNet's **covered body part** detections (`FEMALE_BREAST_COVERED`, `BELLY_COVERED`, `FEMALE_GENITALIA_COVERED`, `BUTTOCKS_COVERED`, etc.) as direct evidence of where garments actually are.
- Expands covered-crotch boxes to full hip width using the detected **skeleton's torso geometry** (refusing expansion if the box belongs to someone else in a couple or collage).
- Falls back to skeleton crops only when no covered boxes are detected.
- Encodes the resulting garment regions with DINOv2, CLIP, and color features (shifting color sampling slightly toward the waistband for better lower-garment color matching).

> **About the optional SAM 2.1 recipe:** In **Settings**, you can upgrade **Scene**, **Clothing**, and **Exposure/Coverage** to their SAM 2.1 contour versions. Note that for **Scene**, SAM 2.1 cuts out person silhouettes cleanly to isolate the background. For the optional SAM 2.1 **Clothing** recipe, OwnLens currently extracts the whole cutout person (skin, hair, and clothing together—it is *not* pure cloth-only segmentation), so test both recipes on your library to see which matches your needs best.

### Scene Search
When you want *"the same rainy alley or studio backdrop, regardless of who is standing in it"*, the Scene axis masks out detected people (using bounding masks by default, or precise SAM 2.1 silhouettes when enabled) and compares only the surrounding background using DINOv2.

> Close-up portraits with almost no visible background are marked as *no evidence* rather than silently penalized as bad matches.

### Person Search
Requires enabling **Face recognition** (`InsightFace buffalo_l`) in Settings. When combined with body-level axes (**Pose**, **Clothing**) under **Same person** binding, OwnLens links a face to a body **only** when the face center falls inside that person's pose box and the pairing is one-to-one unique—avoiding accidental swaps in overlapping group photos.

---

## 5-Slot Composition Search

Open **More filters → Image similarity** in the Library (or drag any photo, video frame, or Saved Moment straight onto a slot) to mix up to **5 reference slots**:

`Overall` · `Person` · `Pose` · `Clothing` · `Scene`

*(Note: A 6th internal axis, **Coverage**, is available in the full composition API, while the Library UI keeps these five slots and handles nudity via the dedicated [Nudity filter](SEARCH-AND-FILTERS.md#nudity--exposure-search--filtering-optional).)*

### Example Workflows
- **Mix traits across three photos:** Pose from **Photo A** + background Scene from **Photo B** + outfit Clothing from **Photo C**.
- **Same pose, new background:** Put a reference in **Pose** (`Similar` or `Lock`) and set **Scene** to **`Differ`** so results keep the posture while moving to completely different settings.
- **Same person, different outfit:** Put a face in **Person** (`Lock`) and set **Clothing** to **`Differ`**.

### Slot Controls Explained

| Control | Options | What it does |
| --- | --- | --- |
| **Mode** | `Similar` | Rank candidates closest to this reference (default). |
| | `Lock` | Hard constraint: only keep candidates at or above the **80th percentile** on this axis. |
| | `Differ` | Invert similarity on this axis to prefer candidates that look *different* here. |
| **Priority** | `Primary` | Evaluated first using **weakest-link percentile ranking**—a photo strong on every primary slot beats one that aces two slots and fails the third. Ties break by equal-weight RRF. |
| | `Secondary` | Acts as a gentle preference / tie-breaker via RRF without dragging down the primary weakest-link score. |
| **Weight** | `> 0` to `5` | Adjusts how strongly this axis contributes within ranking. |
| **Person binding** | `Same person` | **Pose**, **Clothing**, and **Person** must belong to the *same* detected person (and for videos, the *same* sampled frame—never Pose from frame A mixed with Clothing from frame B). |
| | `Any person` | Each axis picks the best matching person in the image independently. |

### Transparent Score Breakdown & Relay Exploration
- **No black-box rankings:** Every result card shows how it scored on each slot and highlights its weakest axis. Items lacking data on a slot are explicitly labeled (*frames unindexed* or *no evidence*), never misreported as *0% match*.
- **Relay with `+`:** See a great result whose lighting or pose is even better than your original reference? Click **`+`** on the card to swap that single trait into your active slot and keep exploring.

### Search Recipes
When you build a multi-slot combination you want to revisit later, save it as a **Search Recipe**:
- Stores the slot references, modes, priorities, weights, person/face geometry, and optional library filter scope.
- When restored later, OwnLens checks original file signatures and index versions (so ID shifts after re-indexing never silently attach to the wrong person).
- If a saved video-frame reference is no longer in the frame cache, OwnLens rebuilds that exact timestamp automatically before restoring.

---

## Visual Axis Map & Explore

- **Visual Axis Map:** Explore your library spatially across two visual axes centered on any photo. Switch between three built-in maps:
  - **Light & Color:** Cold ↔ Warm (X) vs Dark ↔ Bright (Y), with scrollable **Coverage** depth layers (less covered ↔ more covered).
  - **Facing & Framing:** Back ↔ Front (X) vs Wide ↔ Close-up (Y).
  - **Framing & Coverage:** Wide ↔ Close-up (X) vs Less covered ↔ More covered (Y).
- **Explore → Feeling lucky:** Surfaces fresh discoveries from your library (filterable by media type) using your saved Moments and taste signals, with a one-click reroll.

---

## Related Guides
- [Video Playback, Saved Moments & Instant Frame Search](VIDEO-AND-MOMENTS.md) — pause any video frame to feed it into similarity or composition search.
- [Pose similarity scoring](POSE-SIMILARITY.md) — technical reference for RTMPose geometry scoring.
- [Search & Filters](SEARCH-AND-FILTERS.md) — narrow composition results with tags, people, folders, dates, and nudity filters.
