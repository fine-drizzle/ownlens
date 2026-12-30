**English** · [繁體中文](zh-TW/SEARCH-AND-FILTERS.md) · [Documentation Index](README.md)

# Search, Stacked Filters & Nudity/Exposure Filtering

OwnLens combines multilingual natural-language search, in-image text search (OCR), and a unified filter panel with live match counts so large libraries stay quick to navigate.

---

## Search Bar & Search Scopes

Type what you remember in plain **English**, **Chinese**, or **Japanese**—no prior tagging or renaming required. Examples:
- *"red coat looking back on stone stairs"*
- *"ginger cat sleeping on keyboard"*
- *"sunset over rocky coast"*

Click the **scope selector** inside the search bar to toggle which sources are matched (at least one stays active):

| Scope | What it searches | Model / Requirement |
| --- | --- | --- |
| **File name** | Original filename on disk | Always ready |
| **Semantic** | Visual meaning of photos and video frames (EN / ZH / JA) | SigLIP2 (default) or OpenCLIP |
| **Text in image** | Words printed inside screenshots, slides, chat logs, and receipts | Opt-in **PP-OCRv6** (enable in Settings) |

You can also **drag any image file** (up to 25 MB, processed in memory only) directly onto the search bar to run visual similarity search, optionally combined with a text query.

When you open an album, the search bar displays an album scope chip so you can search strictly inside that album; click **`×`** to switch back to the full library.

---

## Unified Filter Panel

Click the filter button on the right side of the search bar to open the unified filter panel. All filters can be stacked freely and update match counts live.

| Filter | Options | Notes |
| --- | --- | --- |
| **Media type** | `All` / `Photos` / `Videos` / **`Saved moments`** | Switching to **Saved moments** limits all searches and filters exclusively to bookmarked video moments. |
| **People** | Face avatar multi-select | Requires opt-in **Face recognition** (`InsightFace buffalo_l`). |
| **Headcount** | `1` (solo) / `2` (duo) / `3+` (group) | Powered by RTMPose person detection (`num_poses: 6` default in `config/pose_config.yaml`). |
| **Dates** | `Any`, `This year`, `Last 30 days`, `Last 365 days`, or custom date range | Uses EXIF capture date when available, falling back to file modification time. Pair with the right-edge **Date Scrubber** to jump across months and years instantly. |
| **Folders & Albums** | Disk folders, manual albums, and **Smart albums** | Scope results to specific folders or curated collections. |
| **Custom tags** | `Require` (AND), `Any of` (OR), `Exclude` (NOT) | Switch match mode between **Explore** (includes borderline recall-first matches) and **Strict** (hard threshold only). |
| **Nudity** | Quick presets & 3-state multi-select | Requires opt-in **NudeNet 640m** (see details below). |
| **Image similarity** | 5-slot Composition toggle & slots | See [Similarity & Composition](SIMILARITY-AND-COMPOSITION.md). |

### Timeline & Date Scrubber
When browsing chronologically, OwnLens groups results by day in justified rows with a sticky header (click the header circle to select an entire day). Drag the **Date Scrubber** along the right edge to jump straight to any month or year—even when browsing tens of thousands of paged items.

---

## Nudity / Exposure Search & Filtering (Optional)

**Off by default.** To use nudity search or work-safe filtering, enable **NudeNet 640m** in **Settings** (weights download only after you opt in; see [Model licenses](MODEL-LICENSES.md) for AGPL-3.0 notes).

### Quick Presets
Inside the **Nudity** filter section, three one-click presets cover everyday browsing:
- **All:** No filtering.
- **Safe only:** Selects only **Not explicit** items—handy when browsing around others or sharing your screen.
- **Sensitive only:** Selects **Explicit** and **Fully nude** items to search specifically within adult/nude subsets.

### Three-State Multi-Select Classes
You can also toggle any combination of the three mutually exclusive states directly:

| State | Label | Meaning |
| --- | --- | --- |
| `none` | Not explicit | No exposed breast, genitalia, buttocks, or anus detected above threshold. |
| `exposed` | Explicit | One or more key areas detected as exposed (without meeting both upper and lower criteria for full nudity). |
| `full` | Fully nude | Both upper (**chest/breast**) and lower (**genitalia, buttocks, or anus**) exposure detected. *(The belly is intentionally not counted toward full nudity.)* |

### How Photos and Videos Are Evaluated
- **Per-person crops + whole-picture sweep:** OwnLens runs NudeNet both on padded crops around each RTMPose person **and** once on the full uncropped image/frame (`nudenet_scenes`), so a person missed by the pose detector still gets caught.
- **Photos:** Judged by the most exposed person / sweep detection in the photo.
- **Videos:** Under the three-state filter, a video is evaluated across its whole set of sampled frames so you can reliably keep sensitive videos out of **Safe only** or find every matching video under **Sensitive only** / **Fully nude**.
- **Rule changes are instant:** Adjusting the class grade table, minimum confidence (`min_score`, default `0.25`), or `inside_bbox` setting in **Settings → Advanced** re-derives verdicts from stored boxes in milliseconds—**no need to re-run the model**.

> **Note:** NudeNet does not include a "male breast covered" class, so a clothed man's chest registers as `none` (not explicit). On-the-fly reference frames captured during playback remain unindexed for NudeNet until the next NudeNet pass.

---

## Saving Filter Presets

If you frequently repeat a filter combination (for example: *Videos + Safe only + Solo + Last 30 days*), open the **Presets** section inside the filter panel and save it as a **Filter Preset** for one-click recall.

- Want a preset that behaves like an auto-updating collection on the **Albums** page? Save it as a **Smart album** instead—see [Albums & Tags](ALBUMS-AND-TAGS.md#smart-albums-rule-based-dynamic-albums).

---

## Related Guides
- [Albums & Tags](ALBUMS-AND-TAGS.md) — Smart albums, AI album recommendations, and self-learning custom tags.
- [Video & Saved Moments](VIDEO-AND-MOMENTS.md) — combine filters with the **Saved moments** scope.
- [Similarity & Composition](SIMILARITY-AND-COMPOSITION.md) — stack filters alongside 5-slot pose, scene, and clothing composition.
