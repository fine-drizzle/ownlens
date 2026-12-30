**English** · [繁體中文](zh-TW/VIDEO-AND-MOMENTS.md) · [Documentation Index](README.md)

# Video Playback, Saved Moments & Instant Frame Search

OwnLens treats videos as first-class media rather than opaque files. You can search directly to the exact second something happens, bookmark favorite moments and loopable clips, search across large collections of saved moments by name *or* visual content, and pause at any timestamp to immediately search for similar shots.

![Paused video card saving a moment and finding similar media instantly](media/ui-moments-instant-search.webp)

---

## Video Indexing & Auto Chapters

When you enable video indexing, OwnLens probes each video at low resolution first and dynamically chooses representative frames—dense sampling for short clips, balanced spacing for long videos—without decoding the full file twice.

Three sampling density presets are available in **Settings → Advanced** (and in `config/video_config.yaml`):

| Preset | 1-hour video interval | Short-clip interval (≤12 s anchor) | Deduplication cosine |
| --- | --- | --- | --- |
| Low | ~90 s | 4 s (min 3 frames) | 0.96 |
| **Medium** (default) | ~60 s | 4 s (min 3 frames) | 0.97 |
| High | ~30 s | 2 s (min 3 frames) | 0.98 |

> **Tip:** Changing sampling density does not automatically re-index videos that are already finished. Clear a video's index first if you want to resample it at a higher density.

### Auto Chapters
OwnLens automatically groups consecutive sampled frames into browsable **Chapters** inside the video player (`C` to toggle the sidebar) using relative similarity drops. Because these chapters are derived from sampled frames without a full decode pass, boundaries show an approximate accuracy indicator (`≈`, e.g. *boundary approx. ±1 min*). Click any chapter thumbnail to jump straight to that segment.

---

## Saved Moments

Whenever you find a great shot or scene inside a video, save it as a **Moment** so you never have to scrub through a long timeline again.

- **Single-frame bookmark (Point):** Press **`B`** (or click the bookmark button in the player) at the current playback time. Use **`,`** / **`.`** to step backward or forward frame by frame for exact timing.
- **Loopable clip range (Clip):** Expand any saved moment in the player's **Saved frames** tab to set a start and end time. Opening that moment plays only the saved range, ready for repeat viewing.
- **Instant jump back:** Click any saved moment from the **Saved moments** sidebar page, the player's **Saved frames** list, or a search result to open the video right at that timestamp. Use **`[`** and **`]`** inside the player to hop between saved moments.
- **Automatic video cover:** A video's most recently saved live moment automatically becomes its cover thumbnail in the library.
- **Full-size local copy:** When you save a moment, a background sync pass stores a full-size copy under `data/` so you can preview or download it even if the original file is temporarily unavailable or updated.
- **Optional taste signal:** Each moment has a **Use for recommendation** toggle. When enabled, OwnLens extracts its frame vector so Explore (**Feeling lucky**) can factor it into recommendations.

### Replay Lists
Saved moments can be organized into named **Replay Lists**—ordered playlists referencing up to **1,000** unique bookmarks across multiple videos. Because Replay Lists reference your live bookmarks rather than duplicating video files, editing or repairing a bookmark updates every list that includes it.

### Exporting Saved Frames
Export is tucked away on the **Saved moments** page until you need it:
1. Click **Select & export**.
2. Click tiles to select them (hold **Shift** to select a range).
3. Click **Export**:
   - **1 moment** downloads directly as a JPEG image.
   - **Multiple moments** (up to **5,000**) download as a single `.zip` archive of full-size JPEGs.

You can also download any individual moment directly from its card hover action.

### Stale-File Protection & Rebind Repair
Every moment stores a fingerprint (`source_signature`: file size and modification time) of the original video. If an original file is moved, replaced, or re-encoded outside OwnLens, the moment is flagged as **Source updated** instead of silently jumping to the wrong scene. Click **Preview and rebind** to inspect the current file at that timestamp and explicitly rebind the moment (preserving its timestamp and label while clearing clip range and recommendation flags for safety).

---

## Searching Large Moment Collections

Once you accumulate hundreds or thousands of saved moments across many videos, OwnLens gives you **two** fast ways to find the exact one you remember:

### 1. Inside the Saved Moments Page (Name + Visual Content Search)
The search bar on the **Saved moments** page searches **both** metadata and picture content at the same time:
- Matches your **moment label** and the **video filename**.
- Runs **semantic visual search** against the actual bookmarked frame image (`content=1`), using the same multilingual embedding space (English, Chinese, Japanese) as the main library.
- Exact name/filename matches are placed first, followed by visual matches ranked by similarity score.

Combine the search bar with quick controls:
- **Filter chips:** **All**, **Single frame**, **Clip**, **Used for recommendation**, and **Needs repair** (only shown when relevant).
- **Sort toggle:** **Recent** or **By video**.
- **Card actions:** Click to play from that second, **Find similar to this frame**, inline rename, drag straight into an **Image similarity** composition slot, download full-size JPEG, or remove (with one-click **Undo**).

### 2. Inside the Main Library (Moments-Only Scope)
Open the **Library** filter panel and set **Media** to **Saved moments**. This restricts every Library search feature exclusively to your bookmarked video frames:
- Natural-language queries (e.g., *"rainy street neon reflection"*)
- Stacked filters (people, headcount, tags, nudity/exposure, dates, folders, albums)
- **Search by image** (drag or upload a reference image)
- **Similar-frame search**

---

## Instant On-the-Fly Video Frame Similarity

Normal video indexes sample frames every few seconds to a minute depending on length. In a long video, the exact pose, outfit, or composition you pause on often sits *between* two sampled frames.

OwnLens solves this without waiting for a full re-index:

1. Pause any **indexed** video at the exact moment you want.
2. Press **`Enter`** (when paused) or click **Find similar** (**`S`**).
3. What happens behind the scenes:
   - If your paused timestamp is within **±0.5 s** of an existing sampled frame (or **±0.1 s** for Composition slot capture), OwnLens reuses that frame instantaneously.
   - Otherwise, OwnLens extracts **that exact frame on the spot** and runs your active analysis models (CLIP/SigLIP2 semantic vector, RTMPose skeleton, DINOv2 Scene/Clothing/Overall axes, and InsightFace if enabled).
4. Use the frame for:
   - One-click **Find similar** results across your entire library (photos and videos).
   - Dropping straight into any of the 5 **Composition** slots (**Overall**, **Person**, **Pose**, **Clothing**, **Scene**).

> **Note:** On-the-fly frames are stored as temporary **reference frames** (`reference_frames`). They never pollute normal Library search results and are automatically cleaned up when removed from Composition slots (or after **7 days**). If you save that timestamp as a **Moment**, the frame is promoted and becomes searchable alongside your library.
>
> **Prerequisite:** The video must finish its initial indexing pass before arbitrary paused frames can be analyzed on the fly.

---

## Video Player Keyboard Shortcuts

Press **`?`** inside the video player to view this cheat sheet at any time.

| Shortcut | Action |
| --- | --- |
| `Space` / `K` | Play / pause |
| `←` / `→` | Seek backward / forward 5 seconds |
| `J` / `L` | Seek backward / forward 10 seconds |
| `,` / `.` | Step backward / forward one frame |
| `↑` / `↓` · `M` | Adjust volume / mute |
| `<` / `>` | Decrease / increase playback speed (0.5× – 2×) |
| `0` – `9` | Jump to 0% – 90% of video duration |
| `B` | Save current frame as a Moment |
| `[` / `]` | Jump to previous / next saved Moment |
| `C` | Toggle Chapters sidebar |
| `I` | Toggle File info panel |
| `S` | Open Find similar panel |
| `Enter` *(when paused)* | Find similar from the exact current frame |
| `F` / Double-click | Toggle fullscreen |
| `?` | Open shortcuts help |

---

## Related Guides
- [Similarity Search & 5-Slot Composition](SIMILARITY-AND-COMPOSITION.md) — combine a paused video frame's pose with another photo's scene and outfit.
- [Search & Filters](SEARCH-AND-FILTERS.md) — use the **Saved moments** media filter with stacked Library conditions.
- [Albums & Tags](ALBUMS-AND-TAGS.md) — organize videos into albums with automatic recommendations and smart rules.
