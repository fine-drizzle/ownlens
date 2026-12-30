**English** · [繁體中文](zh-TW/ALBUMS-AND-TAGS.md) · [Documentation Index](README.md)

# Smart Albums, Album Recommendations & Self-Learning Tags

Manual sorting breaks down once a library passes a few thousand files. OwnLens combines **rule-based Smart Albums**, **taste-based AI Album Recommendations** for manual albums, and **self-learning custom tags** so your collection organizes itself while you stay in control.

![Smart Album auto-collecting matching media alongside two suggested additions for a regular album](media/ui-smart-albums-suggest.webp)

---

## Smart Albums (Rule-Based Dynamic Albums)

A **Smart album** stores a set of Library filter rules instead of a static list of files. Membership is evaluated dynamically every time you open the album—meaning any newly imported photo or video that matches your rule appears inside automatically.

### How to Create a Smart Album
1. Apply the conditions you want in the Library filter panel (and optionally filename or image-text search).
2. Save the current filter setup as a **Smart album**.
3. Give it a name—the album card displays a human-readable summary of its rule (for example: `Tag = Nightscape AND This year`).

### Supported Rule Conditions
A Smart album must include at least one narrowing condition (media type alone is not enough):

| Field | Behavior |
| --- | --- |
| **Tags** | Must match **all** selected tags (AND), using each tag's **strict** hard threshold (never borderline soft matches). |
| **People** | Filter by selected face-clustered people. |
| **Headcount** | `1`, `2`, or `3+` people. |
| **Nudity** | Any combination of `Not explicit` (`none`), `Explicit` (`exposed`), or `Fully nude` (`full`). |
| **Media type** | `All`, `Photos`, or `Videos` (combined with at least one other condition). |
| **Date** | Relative rules (**`This year`**, **`Last N days`**—automatically rolls forward over time) or a fixed **`From` / `To` date range**. |
| **Folders** | Limit to specific watched folders. |
| **Filename** | Substring match against file names. |
| **Image text (OCR)** | Matches words recognized inside images/frames. |

> **Why semantic text queries, "similar to", and nested albums are excluded:** Those rank the whole library or create circular references rather than defining a clear, strict set.

---

## AI Album Suggestions (For Manual Albums)

For aesthetic or thematic manual albums that cannot be summed up in a simple filter rule (like *"moody rain reflections"* or *"favorite studio lighting"*), OwnLens can **automatically suggest uncollected photos and videos from your library** that fit the album's vibe.

### How It Works
- **Activation threshold:** Once a manual album reaches the minimum item count (default **20** items; customizable **globally** or **per album** anywhere from **2 to 1,000**), OwnLens automatically enables the local recommender for that album.
- **Fair weighting for videos:** Photos contribute **1** CLIP/SigLIP2 vector each. Videos are represented as a *positive bag* of up to **3 representative sampled frames** (within 30 s and ≥0.90 cosine similarity of the anchor frame), with weights summing to **1.0**—so a 40-minute video never dominates an album just because it has more frames.
- **Duplicate suppression:** Nearly identical copies (cosine ≥0.995) are deduplicated during training so repeated files do not skew suggestions.
- **Review-only by design:** OwnLens never silently adds items to your album behind your back. You always decide what goes in.

### Reviewing Suggestions in the Recommendation Drawer
Open a manual album and open its **Recommendations** drawer:

| Action | Effect on album | Effect on AI training |
| --- | --- | --- |
| **Accept** (single or batch) | Adds selected photos/videos directly to the album. | Becomes positive evidence on the next training pass. |
| **Reject / Not suitable** | Removes from suggestions. | Recorded as **explicit negative feedback**. Once negative examples exist, OwnLens trains a balanced local **Logistic Regression** classifier to sharpen future rankings. |
| **Skip** | Hides the item from suggestions. | **Does not train the model** (useful for "maybe later" items). Skipped items can be restored later. |

Additional drawer controls:
- **Media filter:** View all suggestions, photos only, or videos only.
- **Retrain:** Force a fresh recommendation run anytime.
- **Threshold override:** Switch between the global minimum item count and a custom per-album threshold.
- **Clear negative feedback:** Reset all "Not suitable" decisions so previously rejected media can be reconsidered.

---

## Self-Learning Custom Tags

No built-in search model knows every personal category you care about. In **Organize → Tags**, you can create hierarchical/grouped custom tags that **learn directly from a handful of examples**:

1. **Create a tag** and group it optionally (e.g., *Composition → Over-the-shoulder*, *Lighting → Backlit silhouette*).
2. **Label a few examples:** Mark at least **2 positive (`Yes`)** and **2 negative (`No`)** items (both **photos** and **video frames** count).
3. **Automatic local training & scoring:** OwnLens trains a lightweight per-tag **scikit-learn Logistic Regression** classifier on your embeddings and scores your whole library in the background.
4. **Fast batch review (`PickGrid`):** Review new suggestions and the most **uncertain borderline items** surfaced at the top—click a card to toggle `Yes`, click `No` or `Skip`, or zoom in to inspect full-size. A few minutes of feedback replaces hours of manual tagging.

> **Tip for English-only models:** If your active semantic model does not support Chinese queries, OwnLens shows a prompt warning on the tag detail page suggesting you add one or two short English phrases to improve candidate ranking before labeling.

---

## Other Organize Tools

### People (Face Clustering)
When **Face recognition** (`InsightFace buffalo_l`) is enabled in Settings, **Organize → People** clusters detected faces across photos and videos so you can name people, merge duplicate clusters, or split misgrouped faces. Named people appear directly inside the Library **People** filter and Composition **Person** slot.

### Duplicate Review
**Organize → Duplicates** groups redundant images conservatively into two tabs:
- **Exact copies:** Identical content hash—safe for one-click bulk cleanup (always keeps at least one copy per group).
- **Similar candidates:** Visually close images (e.g., burst shots or resized exports) where you choose individually which version(s) to keep.
- Includes **Auto-pick highest quality** (prefers highest resolution, then largest file size) and multi-keep support for groups of 3 or more.

### Restorable Trash
Deleting media inside OwnLens moves items to a **30-day restorable Trash** under `data/` rather than permanently destroying your files immediately. Search, filter by media type, sort, and batch-restore items anytime from **Organize → Trash**.

---

## Related Guides
- [Search & Filters](SEARCH-AND-FILTERS.md) — filter the Library by custom tags (`Explore` vs `Strict`), albums, and Smart albums.
- [Video & Saved Moments](VIDEO-AND-MOMENTS.md) — bookmark key frames and use them as taste signals.
- [Privacy & Advanced Setup](PRIVACY-AND-SETUP.md) — enable optional face recognition and manage backups.
