"""SQLite storage: metadata, embeddings, tags, labels, classifiers, scores,
jobs, settings, collections, feedback.

Everything lives in a single local database file under data/. Nothing is
ever sent anywhere; there is no network code in this module.

The schema evolves additively (CREATE TABLE IF NOT EXISTS / guarded ADD
COLUMN) so existing libraries are never destroyed — this app accumulates
real, hand-made labeling work that must survive every upgrade.
"""
import os
import shutil
import sqlite3
import struct
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LIS_DATA_DIR", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "library.sqlite3"
THUMB_DIR = DATA_DIR / "thumbs"
MODELS_DIR = DATA_DIR / "models"
BACKUP_DIR = DATA_DIR / "backups"
CURRENT_SCHEMA_VERSION = 38
VIDEO_THUMB_DIR = THUMB_DIR / "video"      # data/thumbs/video/{video_id}_{ts_ms}.jpg
TRANSCODE_DIR = DATA_DIR / "transcodes"    # data/transcodes/{video_id}.mp4 (remux/transcode outputs)
# App-managed trash (app/trash.py). User originals are moved here temporarily
# before expiring to the OS Recycle Bin — unlike regenerable caches in
# thumbs/transcodes, cleanup jobs must never touch this directory.
TRASH_DIR = DATA_DIR / "trash"             # data/trash/<uuid>__<original_name>
# Full-resolution copies for moment bookmarks (app/video_bookmarks.py). Not a cache:
# if the source video changes or disappears, this is the only copy of that moment.
MOMENT_DIR = DATA_DIR / "moments"          # data/moments/{video_id}_{ts_ms}_{fingerprint}.jpg
# Original media files uploaded via the web UI (app/uploads.py). Like TRASH_DIR
# and MOMENT_DIR, these are user originals and cleanup jobs must never touch them.
UPLOAD_DIR = DATA_DIR / "uploads"          # data/uploads/[YYYY/MM/]<filename>

_local = threading.local()

# The two pose tables are named here rather than inlined in SCHEMA because
# the v10 migration rebuilds them, and a second copy of the DDL would be free
# to drift away from the schema of record.
POSE_INSTANCES_DDL = """CREATE TABLE IF NOT EXISTS pose_instances (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    person_idx INTEGER NOT NULL,
    bbox TEXT,                      -- JSON [x0,y0,x1,y1], normalized 0..1
    kp2d BLOB NOT NULL,             -- (26,3) float32 Halpe-26: x, y, score
    desc2d BLOB NOT NULL,           -- (14,2) float32 bone unit directions
    desc2d_mirror BLOB NOT NULL,    -- mirrored counterpart of desc2d
    conf2d BLOB NOT NULL,           -- (14,) float32 per-bone confidence
    quality2d REAL NOT NULL,        -- core-joint confidence mean x degeneracy factor
    orientation TEXT NOT NULL DEFAULT 'unknown',
    orientation_confidence REAL NOT NULL DEFAULT 0.0,
    orientation_reason TEXT,
    -- The head girdle's facing is stored separately from `orientation`
    -- (which carries the hips') because a head turned back over the
    -- shoulder genuinely disagrees with the hips.
    head_facing TEXT NOT NULL DEFAULT 'unknown',
    head_facing_confidence REAL NOT NULL DEFAULT 0.0,
    UNIQUE(image_id, person_idx)
);"""

VIDEO_POSE_INSTANCES_DDL = """CREATE TABLE IF NOT EXISTS video_pose_instances (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    person_idx INTEGER NOT NULL,
    bbox TEXT,
    kp2d BLOB NOT NULL,
    desc2d BLOB NOT NULL,
    desc2d_mirror BLOB NOT NULL,
    conf2d BLOB NOT NULL,
    quality2d REAL NOT NULL,
    orientation TEXT NOT NULL DEFAULT 'unknown',
    orientation_confidence REAL NOT NULL DEFAULT 0.0,
    orientation_reason TEXT,
    head_facing TEXT NOT NULL DEFAULT 'unknown',
    head_facing_confidence REAL NOT NULL DEFAULT 0.0,
    UNIQUE(video_id, ts, person_idx)
);"""

POSE_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_pose_image ON pose_instances(image_id)",
    "CREATE INDEX IF NOT EXISTS idx_video_pose_frame "
    "ON video_pose_instances(video_id, ts)",
)

# NudeNet as the exposure verdict of record (app/nudenet_index.py): one row per
# pose instance, photos and sampled video frames alike.  Boxes are the facts;
# level / part columns are derived from the rule table and re-derived when it
# changes.  Search filters read this table; nothing else in search does.
NUDENET_PERSONS_DDL = """CREATE TABLE IF NOT EXISTS nudenet_persons (
    scope TEXT NOT NULL,
    ref_id INTEGER NOT NULL,
    media_id INTEGER NOT NULL,
    ts REAL,
    model TEXT NOT NULL,
    crop TEXT NOT NULL,
    boxes TEXT,
    error TEXT,
    indexed_at TEXT NOT NULL,
    level INTEGER,
    top_label TEXT,
    breast INTEGER,
    genitalia INTEGER,
    buttocks INTEGER,
    anus INTEGER,
    belly INTEGER,
    rules_key TEXT,
    PRIMARY KEY (scope, ref_id)
)"""

NUDENET_PERSONS_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_nudenet_persons_media "
    "ON nudenet_persons(scope, media_id)"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS directories (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    directory_id INTEGER REFERENCES directories(id) ON DELETE CASCADE,
    size INTEGER,
    mtime REAL,
    width INTEGER,
    height INTEGER,
    indexed_at TEXT,
    missing INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_images_dir ON images(directory_id);

CREATE TABLE IF NOT EXISTS embeddings (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (image_id, model)
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    parent_id INTEGER REFERENCES tags(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    UNIQUE(name, parent_id)
);

-- value: 1 = positive, -1 = negative, 0 = uncertain (current state, kept in
-- sync with label_events on every write; safe to rebuild from events)
CREATE TABLE IF NOT EXISTS labels (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    value INTEGER NOT NULL,
    labeled_at TEXT NOT NULL,
    PRIMARY KEY (image_id, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_labels_tag ON labels(tag_id);

-- append-only history of every labeling action; labels is a materialized
-- view of "latest event per (image_id, tag_id)" and can always be rebuilt
CREATE TABLE IF NOT EXISTS label_events (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL,
    tag_id INTEGER NOT NULL,
    value INTEGER NOT NULL,
    action TEXT NOT NULL DEFAULT 'set', -- set | clear
    source TEXT NOT NULL,          -- manual | batch | detail | migrated
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_label_events_pair ON label_events(image_id, tag_id);

CREATE TABLE IF NOT EXISTS classifiers (
    tag_id INTEGER PRIMARY KEY REFERENCES tags(id) ON DELETE CASCADE,
    coef BLOB NOT NULL,
    intercept REAL NOT NULL,
    intercept2 REAL,                -- ordinal tags: second head P(>=2)
    coef2 BLOB,                     -- ordinal tags: second head coefficients
    model TEXT NOT NULL,
    n_pos INTEGER NOT NULL,
    n_neg INTEGER NOT NULL,
    train_accuracy REAL,
    cv_score REAL,                  -- cross-validated PR-AUC when n>=30, else NULL
    trained_at TEXT NOT NULL,
    -- scalar precision-gate metadata.  The legacy coefficient columns above
    -- remain only as a storage-compatible shell; feature_schema decides
    -- whether a row is usable for inference.
    feature_schema TEXT NOT NULL DEFAULT '',
    metadata_json TEXT,
    feature_names TEXT,
    feature_mean BLOB,
    feature_std BLOB,
    dino_model_key TEXT,
    gate_threshold REAL,
    validation_precision REAL,
    validation_recall REAL,
    test_precision REAL,
    test_recall REAL,
    n_train INTEGER NOT NULL DEFAULT 0,
    n_calibration INTEGER NOT NULL DEFAULT 0,
    n_test INTEGER NOT NULL DEFAULT 0,
    split_assignment TEXT,
    gate_status TEXT NOT NULL DEFAULT 'stale',
    auto_label_allowed INTEGER NOT NULL DEFAULT 0
);

-- classifier confidence per image per tag (0..1 binary, 0..2 ordinal expectation)
CREATE TABLE IF NOT EXISTS scores (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    score REAL NOT NULL,
    PRIMARY KEY (image_id, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_scores_tag ON scores(tag_id);

-- legacy/docs/PLAN-AUTO-ORGANIZE.md §M2: mid-confidence (auto_lo <= score < auto_hi)
-- candidates awaiting a one-click human decision. High-confidence
-- (score >= auto_hi) images skip this and go straight to labels
-- (source='auto'); this table only holds what still needs a person.
CREATE TABLE IF NOT EXISTS review_queue (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    score REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (image_id, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_review_queue_tag ON review_queue(tag_id);

-- 新圖建議(auto_organize.suggest_new_images):標籤建立之後才進圖庫的圖,
-- 若校準過的閘門判定高信心,放進這裡等使用者確認 —— 從不自動寫入標記。
-- tag_suggestion_state.after_image_id 是水位線:id 大於它的圖才算「新」。
-- 兩張表都是純新增,由 SCHEMA 每次啟動建立,不需要編號遷移。
CREATE TABLE IF NOT EXISTS tag_suggestion_state (
    tag_id INTEGER PRIMARY KEY REFERENCES tags(id) ON DELETE CASCADE,
    after_image_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tag_suggestions (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    score REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (image_id, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_tag_suggestions_tag ON tag_suggestions(tag_id);

-- one row per detected human instance; a photo with three people has three.
-- descriptor / descriptor_mirror are the yaw-normalized bone-direction
-- vectors (float32); the mirrored copy is precomputed because mirrored
-- poses are permanently treated as identical (min of both distances).
{POSE_INSTANCES_DDL}
CREATE INDEX IF NOT EXISTS idx_pose_image ON pose_instances(image_id);

-- Experimental person-crop DINO CLS vectors. Model-versioned rows let the
-- user switch DINO checkpoints without destroying an earlier comparison.
CREATE TABLE IF NOT EXISTS pose_dino_embeddings (
    pose_instance_id INTEGER NOT NULL REFERENCES pose_instances(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (pose_instance_id, model)
);
CREATE INDEX IF NOT EXISTS idx_pose_dino_model
    ON pose_dino_embeddings(model, pose_instance_id);

-- The axes of the visual neighborhood (legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md §D3).
-- ONE table for every region-scoped vector rather than one table per axis:
--   scope  = what the vector describes (image | frame | pose_instance | pose_pair)
--   ref_id = that entity's id (images.id, pose_instances.id,
--            video_pose_instances.id …). NOT video_frames.id — see
--            video_frame_regions for why a frame cannot be addressed by an id.
--   space  = which axis (scene_dino_patch | cloth_upper | pair_union | …)
--   model  = the checkpoint that produced it; different dims never mix, and
--            switching DINO checkpoints keeps the old vectors for a free
--            switch back, exactly like the `embeddings` table.
-- Adding an axis is therefore a new `space` value, not a migration.
CREATE TABLE IF NOT EXISTS region_embeddings (
    scope TEXT NOT NULL,
    ref_id INTEGER NOT NULL,
    space TEXT NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (scope, ref_id, space, model)
);
CREATE INDEX IF NOT EXISTS idx_region_space ON region_embeddings(space, model);

-- Relevance judgements collected while the user browses a visual neighborhood
-- ("this result belongs / does not belong"). Without them, tuning the axis
-- weights is pure vibes: this is the gold set tools/research/eval_axes.py measures
-- Recall@k / nDCG@k against (legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md §9.6). The
-- weights in effect are stored with the judgement because a verdict only means
-- something together with the question that produced it.
CREATE TABLE IF NOT EXISTS neighborhood_judgements (
    id INTEGER PRIMARY KEY,
    query_image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    result_kind TEXT NOT NULL,       -- image | video
    result_id INTEGER NOT NULL,
    verdict INTEGER NOT NULL,        -- 1 = relevant, -1 = not relevant
    weights TEXT,                    -- JSON: the axis weights in effect
    rank INTEGER,                    -- where it sat in that result list
    created_at TEXT NOT NULL,
    UNIQUE(query_image_id, result_kind, result_id)
);
CREATE INDEX IF NOT EXISTS idx_judgements_query
    ON neighborhood_judgements(query_image_id);

-- 探索路徑:使用者在鄰域裡從哪一張走到哪一張,以及當時是沿著哪個方向走。
--
-- 這和 neighborhood_judgements 是兩種不同的訊號,所以是兩張表。判斷是對一份
-- 結果的評分(「這張算不算數」);路徑是**下一步想看什麼**,而 A→B→C→D 這條
-- 線比其中任何一顆星說得多 —— 它同時記下了出發點、方向(權重與模式)與被選中
-- 的那一張在當時排第幾。
--
-- 現在**只記錄,不消費**:沒有任何查詢會因為這張表而改變結果。刻意的 ——
-- 從路徑反推偏好向量是一件會悄悄改變所有排序的事,要先有真實資料才談得上
-- 驗證(legacy/docs/WORK-2026-09-NEIGHBORHOOD-EXPLORATION.md C)。建表本身原本不佔
-- MIGRATIONS 版本號;版本 31 為了讓出發點可以是影片幀而重建這張表,那一次才佔。
--
-- to_id 是多型的(image | video | frame),所以沒有 FK,和 region_embeddings 同樣
-- 的取捨;出發點有 FK,刪圖/刪影片時整段路徑跟著消失,與判斷表一致。
--
-- 出發點是照片(from_image_id)或影片的一幀(from_video_id + from_ts),恰好一個
-- (版本 31 起;之前只能從照片出發,地圖走進影片之後那幾步就記不下來)。
-- 抵達點是 frame 時 to_id 是 video_id、to_ts 是那一秒 —— 幀的身分是 (video_id, ts)。
CREATE TABLE IF NOT EXISTS neighborhood_steps (
    id INTEGER PRIMARY KEY,
    trail_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    from_image_id INTEGER REFERENCES images(id) ON DELETE CASCADE,
    from_video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
    from_ts REAL,
    to_kind TEXT NOT NULL,           -- image | video | frame
    to_id INTEGER NOT NULL,
    to_ts REAL,                      -- frame / video:那一秒
    weights TEXT,                    -- JSON: 當下的軸權重
    modes TEXT,                      -- JSON: 當下的軸模式(similar/lock/differ)
    rank INTEGER,                    -- 被點的那一張在當時排第幾
    created_at TEXT NOT NULL,
    CHECK ((from_image_id IS NULL) <> (from_video_id IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_steps_trail
    ON neighborhood_steps(trail_id, step_index);
CREATE INDEX IF NOT EXISTS idx_steps_from
    ON neighborhood_steps(from_image_id);

-- Optional local face recognition (SCRFD detection + ArcFace embeddings).
-- Embeddings are derived data; person names and manual merge/split decisions
-- are user data and are therefore kept in a separate table.
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY,
    name TEXT,
    cover_face_id INTEGER,
    created_at TEXT NOT NULL,
    user_named INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    face_idx INTEGER NOT NULL,
    bbox TEXT NOT NULL,                 -- JSON [x0,y0,x1,y1], normalized 0..1
    landmarks TEXT,                     -- JSON five-point landmarks, normalized
    embedding BLOB NOT NULL,            -- L2-normalized ArcFace float32
    det_score REAL NOT NULL,
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    UNIQUE(image_id, face_idx)
);
CREATE INDEX IF NOT EXISTS idx_faces_image ON faces(image_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);

-- Faces detected in sampled video frames share the same persons table and
-- ArcFace identity space as photo faces. A separate table keeps the existing
-- image_id NOT NULL contract intact for upgraded libraries.
CREATE TABLE IF NOT EXISTS video_faces (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    face_idx INTEGER NOT NULL,
    bbox TEXT NOT NULL,
    landmarks TEXT,
    embedding BLOB NOT NULL,
    det_score REAL NOT NULL,
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    UNIQUE(video_id, ts, face_idx)
);
CREATE INDEX IF NOT EXISTS idx_video_faces_frame ON video_faces(video_id, ts);
CREATE INDEX IF NOT EXISTS idx_video_faces_person ON video_faces(person_id);

-- 使用者對人物分群做的每一次判斷,append-only(對照 label_events)。
-- payload 存「事件當下的 face_key 成員快照」而不是 person_id:person 會被
-- merge/split 刪除或重建,快照不會。undone_at 非 NULL = 這個判斷已撤銷,
-- 展開約束時略過,但保留紀錄。
--
-- 刻意沒有 FK。face_key 指向的臉可能因為重新索引而暫時不存在(run_index_job
-- 會 DELETE 後重插),約束不該因此被 CASCADE 掉;展開時找不到的 key 跳過並
-- 計數,由 UI 顯示「N 個判斷暫時無效」。這與 label_events 無 FK 是同一個
-- 取捨,差別是這次寫在 schema 裡而不是留給讀者推測。
CREATE TABLE IF NOT EXISTS person_decisions (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,              -- merge | split | confirm
    payload TEXT NOT NULL,           -- JSON,face_key 成員快照
    created_at TEXT NOT NULL,
    undone_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_person_decisions_kind
    ON person_decisions(kind, undone_at);

-- 只當參考用的幀(app/frame_capture.py):使用者在影片任意一秒放進「圖片相似」的
-- 那一幀。它的向量照樣寫進 video_frames / video_pose_instances / … 讓組合搜尋
-- 當查詢讀,但**所有候選矩陣都排除它** —— 使用者 2026-09-28:只有當下使用,之後
-- 不要被搜尋到。槽不再用它、或放了 7 天,就連同衍生資料一起刪。
CREATE TABLE IF NOT EXISTS reference_frames (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(video_id, ts)
);

-- Records sampled frames that were checked and contained zero faces too.
CREATE TABLE IF NOT EXISTS video_face_scans (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    scanned_at TEXT NOT NULL,
    PRIMARY KEY(video_id, ts)
);

-- Poses detected in sampled video frames. The frame timestamp is the stable
-- identity because video_frames rows are rebuildable and model-specific.
{VIDEO_POSE_INSTANCES_DDL}
CREATE INDEX IF NOT EXISTS idx_video_pose_frame
    ON video_pose_instances(video_id, ts);

-- Records sampled frames that were checked and contained zero poses too.
CREATE TABLE IF NOT EXISTS video_pose_scans (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    scanned_at TEXT NOT NULL,
    PRIMARY KEY(video_id, ts)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    payload TEXT,                   -- JSON
    state TEXT NOT NULL DEFAULT 'queued',   -- queued|running|done|failed|cancelled
    progress TEXT,                  -- JSON, updated as the job runs
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);

CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    recommendations_enabled INTEGER NOT NULL DEFAULT 1,
    recommendation_min_items INTEGER,
    pinned INTEGER NOT NULL DEFAULT 0,      -- 釘在導覽側欄上(純介面偏好)
    rule TEXT                               -- 智慧相簿的條件(JSON);NULL = 手動相簿
);
CREATE TABLE IF NOT EXISTS collection_items (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    added_at TEXT NOT NULL,
    PRIMARY KEY (collection_id, image_id)
);

-- like | meh | super | less | view ; feeds the homepage "recently viewed"
-- rail and the lightweight preference model
CREATE TABLE IF NOT EXISTS feedback_events (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_image ON feedback_events(image_id);
CREATE INDEX IF NOT EXISTS idx_feedback_kind ON feedback_events(kind, created_at);

-- 觀看事件:使用者實際「點開」了哪些媒體,一次開啟一列(不合併)。
-- feedback_events 只認 image_id、只留一個時間點,推不出「看幾次/看多久」,
-- 也放不下影片;好手氣(lucky.py)要的是這種間接的興趣證據,所以另立一表。
-- media_id 跨 images/videos 兩張表,因此沒有外鍵;讀取端一律過濾 missing=0。
CREATE TABLE IF NOT EXISTS media_views (
    id INTEGER PRIMARY KEY,
    media TEXT NOT NULL,             -- image | video
    media_id INTEGER NOT NULL,
    ts REAL,                         -- 影片關閉時的播放位置(秒);圖片為 NULL
    dwell_ms INTEGER,                -- 這次開啟停留多久;NULL = 不明(遷移進來的舊資料)
    source TEXT,                     -- 從哪個畫面開的:search|lucky|album|videos
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_views_media ON media_views(media, media_id);
CREATE INDEX IF NOT EXISTS idx_media_views_created ON media_views(created_at);

-- Videos (M5, optional-enable). One row per video file; play_status/play_path
-- drive the browser playback strategy (direct/remux/transcode/ready/unsupported)
-- decided from the probed codec+container. Originals are never modified; any
-- remux/transcode output lives in data/transcodes/ and play_path points at it.
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    directory_id INTEGER REFERENCES directories(id) ON DELETE CASCADE,
    size INTEGER,
    mtime REAL,
    duration REAL,                  -- seconds; NULL if probe failed
    vcodec TEXT, acodec TEXT,       -- probed track codecs, e.g. h264 / hevc / aac
    width INTEGER, height INTEGER,
    preset TEXT,                    -- sampling density used at index time: 低|中|高
    indexed_at TEXT,                -- NULL = not indexed yet
    missing INTEGER NOT NULL DEFAULT 0,
    play_status TEXT,               -- direct|remux|transcode|ready|unsupported
    play_path TEXT                  -- data/transcodes/{id}.mp4 when play_status='ready'
);
CREATE INDEX IF NOT EXISTS idx_videos_dir ON videos(directory_id);

-- Video memberships are kept separate from the legacy image-only collection
-- table so existing databases can be upgraded additively and safely.
CREATE TABLE IF NOT EXISTS collection_video_items (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    added_at TEXT NOT NULL,
    evidence_ts REAL,
    evidence_source TEXT,
    PRIMARY KEY (collection_id, video_id)
);
CREATE INDEX IF NOT EXISTS idx_collection_video_items_video ON collection_video_items(video_id);

-- Per-collection recommendation models are derived from collection
-- membership plus explicit dismiss feedback. They intentionally live apart
-- from tag classifiers: a video membership is a positive bag, not a claim
-- that every sampled frame is positive.
CREATE TABLE IF NOT EXISTS collection_models (
    collection_id INTEGER PRIMARY KEY REFERENCES collections(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    coef BLOB NOT NULL,
    intercept REAL NOT NULL,
    n_positive_media INTEGER NOT NULL,
    n_positive_vectors INTEGER NOT NULL,
    n_explicit_negatives INTEGER NOT NULL,
    source_signature TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    detail_json TEXT
);

CREATE TABLE IF NOT EXISTS collection_recommendations (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    media_type TEXT NOT NULL,
    media_id INTEGER NOT NULL,
    score REAL NOT NULL,
    rep_ts REAL,
    segments_json TEXT,
    source_signature TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (collection_id, media_type, media_id)
);
CREATE INDEX IF NOT EXISTS idx_collection_recommendations_rank
    ON collection_recommendations(collection_id, score DESC);

CREATE TABLE IF NOT EXISTS collection_recommendation_feedback (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    media_type TEXT NOT NULL,
    media_id INTEGER NOT NULL,
    rep_ts REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (collection_id, media_type, media_id)
);
CREATE INDEX IF NOT EXISTS idx_collection_recommendation_feedback_collection
    ON collection_recommendation_feedback(collection_id);

-- Neutral skips are not training negatives and survive recommendation refreshes.
CREATE TABLE IF NOT EXISTS collection_recommendation_skips (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    media_type TEXT NOT NULL,
    media_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (collection_id, media_type, media_id)
);

-- Human moments belong to the original video, independently of sampled frames.
CREATE TABLE IF NOT EXISTS video_bookmarks (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts_ms INTEGER NOT NULL CHECK(ts_ms >= 0),
    label TEXT NOT NULL DEFAULT '',
    source_signature TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(video_id, ts_ms, source_signature)
);
CREATE INDEX IF NOT EXISTS idx_video_bookmarks_video ON video_bookmarks(video_id, ts_ms);

-- 為時刻收藏補建的正式幀(app/moment_sync.py)。和 reference_frames 相反:它**要**被搜到
-- (使用者 2026-10-05:收藏的那一刻等於比較好的抽幀)。記下來只是為了知道哪些幀是補的:
-- 收藏移走或刪掉時,這種幀降回參考幀(搜尋看不到、7 天後收掉),抽樣器自己的幀不動。
CREATE TABLE IF NOT EXISTS moment_frames (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(video_id, ts)
);

-- One sampled frame per row. Frames are the searchable unit; a video result is
-- assembled by merging a video's hit frames into segments at query time.
CREATE TABLE IF NOT EXISTS video_frames (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,               -- seconds (float)
    model TEXT NOT NULL,            -- primary model key (same format as embeddings.model)
    vector BLOB NOT NULL,           -- float32 L2-normalized
    thumb INTEGER NOT NULL DEFAULT 0,
    sharpness REAL,                 -- variance of Laplacian; comparable only within one video
    UNIQUE(video_id, ts, model)     -- idempotency key: re-runs INSERT OR REPLACE, never duplicate
);
CREATE INDEX IF NOT EXISTS idx_video_frames_video ON video_frames(video_id);

-- 幀層級的軸向量(場景 …)。刻意**不**放進 region_embeddings:那張表的 ref_id 是
-- 單一 INTEGER,裝不下一個幀的身分。而幀的身分只能是 (video_id, ts) ——
-- video_frames.id 不行,因為抽樣是 INSERT OR REPLACE,SQLite 的 REPLACE 是刪掉再插、
-- rowid 會換新,而且同一幀在 CLIP 與 DINO 之下本來就是兩列兩個 id。
-- (app/pose.py 早就為同一個理由拒絕用 id 當幀身分,見 video_pose_scans 的註解。)
CREATE TABLE IF NOT EXISTS video_frame_regions (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    space TEXT NOT NULL,            -- 與 region_embeddings.space 同一個命名空間
    model TEXT NOT NULL,
    vector BLOB NOT NULL,           -- float32
    PRIMARY KEY (video_id, ts, space, model)
);
CREATE INDEX IF NOT EXISTS idx_video_frame_regions_space
    ON video_frame_regions(space, model);

-- 「這一幀的這根軸掃過了沒」。與 video_face_scans / video_pose_scans 同型:
-- 沒有產生向量是**合法結果**(人物填滿畫面就沒有場景),用「有沒有向量」當進度
-- 會讓那些幀每次 backfill 都被重算一次,覆蓋率永遠停在 100% 以下。
CREATE TABLE IF NOT EXISTS video_axis_scans (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    axis TEXT NOT NULL,
    scanned_at TEXT NOT NULL,
    PRIMARY KEY (video_id, ts, axis)
);

-- 影片的「章節」/「精準場景」(legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md 階段 5)。
-- source 分兩層,刻意不混用:
--   'frames' = 章節。從既有抽樣幀的 embedding 序列推導,零額外解碼、零模型,
--              精度就是抽樣間隔(accuracy_sec),UI 不可以叫它「場景」。
--   'ffmpeg' = 精準場景。使用者對單支影片明確要求時才跑,要整支解碼。
-- 兩層可並存(同一支影片各一組),升級不需要刪掉另一層。
CREATE TABLE IF NOT EXISTS video_shots (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    source TEXT NOT NULL,           -- frames | ffmpeg
    idx INTEGER NOT NULL,           -- 0-based,同一 (video_id, source) 內依時間排序
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    keyframe_ts REAL NOT NULL,      -- 代表幀:該章節中最接近平均的一幀
    frame_count INTEGER NOT NULL,
    boundary_score REAL,            -- 切點強度 (1 - cosine);第一段為 NULL
    accuracy_sec REAL,              -- 邊界的誠實誤差 = 抽樣間隔
    model TEXT,                     -- 推導所用的幀向量模型('ffmpeg' 層為 NULL)
    created_at TEXT NOT NULL,
    UNIQUE(video_id, source, idx)
);
CREATE INDEX IF NOT EXISTS idx_video_shots_video
    ON video_shots(video_id, source, start_ts);

-- 幀標記現值(與 frame_label_events 同步維護,可從 events 重建)。
-- 鍵用 (video_id, ts) 不用 video_frames.id:幀列是衍生資料會被重索引清掉,
-- 手工標記必須存活(見 legacy/docs/PLAN-FRAME-LABELS.md §2.1)。
CREATE TABLE IF NOT EXISTS frame_labels (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    value INTEGER NOT NULL,            -- 1 | -1 | 0,同 labels
    source TEXT NOT NULL,              -- player|detail|batch|group|video_all
    labeled_at TEXT NOT NULL,
    PRIMARY KEY (video_id, ts, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_frame_labels_tag ON frame_labels(tag_id);

CREATE TABLE IF NOT EXISTS frame_label_events (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL,
    ts REAL NOT NULL,
    tag_id INTEGER NOT NULL,
    value INTEGER NOT NULL,
    action TEXT NOT NULL DEFAULT 'set', -- set | clear
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_frame_label_events_tag ON frame_label_events(tag_id, created_at);

-- Per-artifact lifecycle. `indexed_at` remains a compatibility summary,
-- while this table explains partial and failed multi-step work.
CREATE TABLE IF NOT EXISTS artifact_status (
    entity_type TEXT NOT NULL,       -- image | video
    entity_id INTEGER NOT NULL,
    artifact TEXT NOT NULL,          -- metadata | thumbnail | hash | clip | visual | frames
    model TEXT NOT NULL DEFAULT '',
    source_fingerprint TEXT,
    state TEXT NOT NULL,             -- pending | running | ready | failed | stale
    progress REAL,
    error TEXT,
    detail TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (entity_type, entity_id, artifact, model)
);
CREATE INDEX IF NOT EXISTS idx_artifact_status_state
    ON artifact_status(entity_type, artifact, model, state);

-- app 自己管的回收桶(app/trash.py)。刪除是「move 到 data/trash/ + 記一列」,
-- 不是立刻交給系統資源回收筒 —— 這樣才有得列、有得還原,也才有保留天數。
-- 這裡刻意 *不* 對 images(id) 下外鍵:回收桶的價值就在於「即使圖片那一列被
-- 別的維護動作清掉了,檔案本身還在,而且 original_path 還讀得出來」。
CREATE TABLE IF NOT EXISTS trash_items (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,              -- image | video
    ref_id INTEGER NOT NULL,         -- images.id
    original_path TEXT NOT NULL,     -- 還原要用的絕對路徑
    stored_name TEXT NOT NULL,       -- 檔案現在在 data/trash/<stored_name>
    size INTEGER,
    deleted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trash_ref ON trash_items(kind, ref_id);

-- 圖中文字(OCR,app/ocr_index.py)。一張照片一列:lines 是 JSON
-- [{text, score, box: [[x,y]×4]}](座標正規化到原圖);search_text 是
-- NFKC+casefold、行內去空白、行間以換行分隔的比對用文字。source_sig 是
-- "size:mtime",檔案換了或 model 換了就重跑。純新增的表,每次啟動由
-- SCHEMA 建立,不佔 MIGRATIONS 版本號。
CREATE TABLE IF NOT EXISTS ocr_texts (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    source_sig TEXT,
    lines TEXT NOT NULL DEFAULT '[]',
    search_text TEXT NOT NULL DEFAULT '',
    error TEXT,
    indexed_at TEXT NOT NULL
);
-- trigram:中文不用斷詞,LIKE '%詞%' 三字以上走索引,更短的整表掃描(仍正確)。
-- external content 表只能靠 trigger 同步,所以寫入 ocr_texts 一律用 UPSERT
-- 或 DELETE —— INSERT OR REPLACE 的隱含刪除不觸發 delete trigger。
CREATE VIRTUAL TABLE IF NOT EXISTS ocr_fts USING fts5(
    search_text, content='ocr_texts', content_rowid='image_id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS ocr_texts_ai AFTER INSERT ON ocr_texts BEGIN
    INSERT INTO ocr_fts(rowid, search_text) VALUES (new.image_id, new.search_text);
END;
CREATE TRIGGER IF NOT EXISTS ocr_texts_ad AFTER DELETE ON ocr_texts BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, search_text) VALUES ('delete', old.image_id, old.search_text);
END;
CREATE TRIGGER IF NOT EXISTS ocr_texts_au AFTER UPDATE ON ocr_texts BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, search_text) VALUES ('delete', old.image_id, old.search_text);
    INSERT INTO ocr_fts(rowid, search_text) VALUES (new.image_id, new.search_text);
END;

-- 影片取樣幀的圖中文字:同 ocr_texts,鍵是 (video_id, ts)。FTS 要整數 rowid,
-- 所以多一個 id。幀被重新取樣拿掉後這裡可能留孤兒列,查詢一律 JOIN video_frames。
CREATE TABLE IF NOT EXISTS ocr_frame_texts (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    model TEXT NOT NULL,
    lines TEXT NOT NULL DEFAULT '[]',
    search_text TEXT NOT NULL DEFAULT '',
    error TEXT,
    indexed_at TEXT NOT NULL,
    UNIQUE(video_id, ts)
);
CREATE VIRTUAL TABLE IF NOT EXISTS ocr_frame_fts USING fts5(
    search_text, content='ocr_frame_texts', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS ocr_frame_texts_ai AFTER INSERT ON ocr_frame_texts BEGIN
    INSERT INTO ocr_frame_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;
CREATE TRIGGER IF NOT EXISTS ocr_frame_texts_ad AFTER DELETE ON ocr_frame_texts BEGIN
    INSERT INTO ocr_frame_fts(ocr_frame_fts, rowid, search_text) VALUES ('delete', old.id, old.search_text);
END;
CREATE TRIGGER IF NOT EXISTS ocr_frame_texts_au AFTER UPDATE ON ocr_frame_texts BEGIN
    INSERT INTO ocr_frame_fts(ocr_frame_fts, rowid, search_text) VALUES ('delete', old.id, old.search_text);
    INSERT INTO ocr_frame_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;

-- 裸露判定的「整張」掃描(app/nudenet_index.py):nudenet_persons 只看姿態偵測
-- 到的人的裁切,姿態漏掉的人(插畫、局部、被擋住)與裁切裡不屬於任何人的框
-- 都看不到。這裡把整張照片/整個取樣幀餵給 NudeNet 一次,boxes 是事實、level
-- 與部位欄位由規則表衍生(同 nudenet_persons)。scope = 'image' | 'frame';
-- 照片的 ts 固定 0。純衍生資料,每次啟動由 SCHEMA 建立,不佔 MIGRATIONS 版本號。
CREATE TABLE IF NOT EXISTS nudenet_scenes (
    scope TEXT NOT NULL,
    media_id INTEGER NOT NULL,
    ts REAL NOT NULL DEFAULT 0,
    boxes TEXT,
    error TEXT,
    indexed_at TEXT NOT NULL,
    level INTEGER,
    top_label TEXT,
    breast INTEGER,
    genitalia INTEGER,
    buttocks INTEGER,
    anus INTEGER,
    belly INTEGER,
    rules_key TEXT,
    PRIMARY KEY (scope, media_id, ts)
);

CREATE TABLE IF NOT EXISTS pending_upload_collections (
    path TEXT NOT NULL,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (path, collection_id)
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);
"""
# .replace rather than .format: the schema text contains other braces
# (JSON shape hints in comments) that str.format would try to interpret.
SCHEMA = (SCHEMA
          .replace("{POSE_INSTANCES_DDL}", POSE_INSTANCES_DDL)
          .replace("{VIDEO_POSE_INSTANCES_DDL}", VIDEO_POSE_INSTANCES_DDL))

# (table, column, ddl-fragment) additive migrations for tables that predate
# this column; safe to re-run, guarded by pragma table_info.
COLUMN_MIGRATIONS = [
    # Pinned albums. Pure UI preference, intentionally without a MIGRATIONS version:
    # downgrading merely loses sidebar shortcuts without corrupting data.
    ("collections", "pinned", "INTEGER NOT NULL DEFAULT 0"),
    # Smart albums (app/smart_albums.py): rule evaluated at read time; NULL = manual album.
    # Uses migration 29 so newer code can rely on the column existing (rules are user data).
    ("collections", "rule", "TEXT"),
    ("images", "content_hash", "TEXT"),
    ("images", "phash", "BLOB"),
    ("images", "taken_at", "TEXT"),
    ("images", "rating", "INTEGER NOT NULL DEFAULT 0"),
    ("images", "last_viewed_at", "TEXT"),
    ("images", "pose_indexed_at", "TEXT"),
    # Per-axis "we have looked at this image" marks for the visual neighborhood.
    # A vector's absence cannot stand in for them: a close-up legitimately has
    # no scene vector and a faceless back shot may have no usable clothing
    # crop, so without a mark every backfill would reprocess them forever and
    # the coverage bar would never reach 100%. Compared against
    # pose_indexed_at, they also make a re-pose invalidate the derived axes.
    ("images", "scene_indexed_at", "TEXT"),
    ("images", "cloth_indexed_at", "TEXT"),
    ("images", "pair_indexed_at", "TEXT"),
    # Same "already scanned" marker for the exposure axis. Derived progress metadata,
    # intentionally without its own MIGRATIONS version number (added by guarded ALTER).
    ("images", "cover_indexed_at", "TEXT"),
    # SAM2 silhouette variant of the scene axis. Separate column rather than reusing
    # scene_indexed_at so the old bbox-mask and new SAM2 variants can coexist during transition.
    # Added via migration 26 because COLUMN_MIGRATIONS is only replayed by numbered
    # migrations (1/8/12/21), not on every startup.
    ("images", "scene_sam2_indexed_at", "TEXT"),
    # SAM2 silhouette variant of the clothing axis (NudeNet box intersect person mask); migration 27.
    ("images", "cloth_sam2_indexed_at", "TEXT"),
    # Progress marker for the SAM2 silhouette variant of exposure (regions.AXIS_EXPOSURE_SAM2).
    ("images", "cover_sam2_indexed_at", "TEXT"),
    # Build record for sampled video frames. Images use artifact_status (keyed by integer id),
    # whereas frames are keyed by (video_id, ts), so outcome state (ready / no_evidence /
    # ambiguous) and detail live directly on video_axis_scans. NULL means legacy scan. Migration 27.
    ("video_axis_scans", "state", "TEXT"),
    ("video_axis_scans", "detail", "TEXT"),
    ("tags", "feature_space", "TEXT NOT NULL DEFAULT 'semantic'"),
    ("tags", "kind", "TEXT NOT NULL DEFAULT 'binary'"),
    ("tags", "prompt", "TEXT"),
    # Person-centric taxonomy: tags are flat and parallel; group_name is just a
    # display heading (e.g. "Clothing" over sub-tags) and is NOT itself a tag.
    ("tags", "group_name", "TEXT"),
    # JSON list of zero-shot description sentences (any language), scored
    # independently and combined by max — a single averaged prompt dilutes
    # multi-form tags (e.g. garment subtypes). NULL
    # falls back to the legacy single `prompt` field, which falls back to
    # `name`; existing tags are untouched (opt-in).
    ("tags", "prompts", "TEXT"),
    # legacy/docs/PLAN-POSE-V2.md §2.1 plus the RTMPose swap (schema v10): raw
    # Halpe-26 keypoints and the image-plane bone descriptor are now the only
    # pose representation. These entries exist so a library created before
    # v10 gains the columns before _migration_10 rewrites the tables.
    ("pose_instances", "kp2d", "BLOB"),             # (26,3) float32 Halpe-26: x, y, score
    ("pose_instances", "desc2d", "BLOB"),            # (14,2) float32 bone unit-direction descriptor
    ("pose_instances", "desc2d_mirror", "BLOB"),     # mirrored counterpart of desc2d
    ("pose_instances", "conf2d", "BLOB"),            # (14,) float32 per-bone confidence for desc2d
    ("pose_instances", "quality2d", "REAL"),         # core-joint confidence mean x degeneracy factor
    # Pose facing direction derived from the pose landmarks.
    ("pose_instances", "orientation", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("pose_instances", "orientation_confidence", "REAL NOT NULL DEFAULT 0.0"),
    ("pose_instances", "orientation_reason", "TEXT"),
    ("pose_instances", "head_facing", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("pose_instances", "head_facing_confidence", "REAL NOT NULL DEFAULT 0.0"),
    # legacy/docs/PLAN-AUTO-ORGANIZE.md §M2: per-tag auto-labeling thresholds.
    # Both NULL (default) = this tag is never touched by auto_organize —
    # opt-in only, so adding the feature never silently relabels anything.
    ("tags", "auto_hi", "REAL"),   # score >= auto_hi -> auto-labeled positive (source='auto')
    ("tags", "auto_lo", "REAL"),   # auto_lo <= score < auto_hi -> review_queue
    # scalar precision-gate metadata (schema version 3)
    ("classifiers", "feature_schema", "TEXT NOT NULL DEFAULT ''"),
    ("classifiers", "metadata_json", "TEXT"),
    ("classifiers", "feature_names", "TEXT"),
    ("classifiers", "feature_mean", "BLOB"),
    ("classifiers", "feature_std", "BLOB"),
    ("classifiers", "dino_model_key", "TEXT"),
    ("classifiers", "gate_threshold", "REAL"),
    ("classifiers", "validation_precision", "REAL"),
    ("classifiers", "validation_recall", "REAL"),
    ("classifiers", "test_precision", "REAL"),
    ("classifiers", "test_recall", "REAL"),
    ("classifiers", "n_train", "INTEGER NOT NULL DEFAULT 0"),
    ("classifiers", "n_calibration", "INTEGER NOT NULL DEFAULT 0"),
    ("classifiers", "n_test", "INTEGER NOT NULL DEFAULT 0"),
    ("classifiers", "split_assignment", "TEXT"),
    ("classifiers", "gate_status", "TEXT NOT NULL DEFAULT 'stale'"),
    ("classifiers", "auto_label_allowed", "INTEGER NOT NULL DEFAULT 0"),
    # Per-album recommendation controls and scene evidence (schema v8).
    ("collections", "recommendations_enabled", "INTEGER NOT NULL DEFAULT 1"),
    ("collections", "recommendation_min_items", "INTEGER"),
    ("collection_video_items", "evidence_ts", "REAL"),
    ("collection_video_items", "evidence_source", "TEXT"),
]


_now_lock = threading.Lock()
_last_now: datetime | None = None


def now() -> str:
    """The current UTC time as ISO text, always later than the previous call's.

    "Did the upstream index run again after this mark?" is a strict ``<`` on
    two of these strings (an axis mark older than ``nudenet_indexed_at`` or
    ``pose_indexed_at`` is redone; see ``regions._stale_sql``). On Windows,
    Python 3.12 — what the installer ships — reads a clock that moves every
    15.6 ms, and NudeNet runs in its own lane beside the axis jobs, so a
    re-run in the same tick as the axis mark got an equal stamp and the axis
    stayed done on the old boxes. A repeat is nudged one microsecond past the
    last stamp, so within one process a later write always sorts later.
    """
    global _last_now
    with _now_lock:
        stamp = datetime.now(timezone.utc)
        if _last_now is not None and stamp <= _last_now:
            stamp = _last_now + timedelta(microseconds=1)
        _last_now = stamp
    return stamp.isoformat()


def get_conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
        TRANSCODE_DIR.mkdir(parents=True, exist_ok=True)
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        TRASH_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
    return conn


def close_current_thread() -> None:
    """Close only the SQLite connection owned by the calling thread.

    Background workers and progress watcher threads must release the
    connection they created themselves before their thread exits.  Keeping
    this operation thread-local avoids the unsafe pattern of a lifecycle
    owner closing another thread's connection underneath an active query.
    The request/main thread may keep using its connection until process
    shutdown, as it did before the JobRunner refactor.
    """
    conn = getattr(_local, "conn", None)
    if conn is not None:
        try:
            conn.close()
        finally:
            _local.conn = None
            _local.transaction_depth = 0


def _existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_thumb_layout() -> None:
    """Older builds nested thumbnails under a directory-name subfolder
    (data/thumbs/<name>/*.jpg). Flatten that back into data/thumbs/*.jpg so
    the code never has to know about a particular library's folder names."""
    if not THUMB_DIR.is_dir():
        return
    for sub in list(THUMB_DIR.iterdir()):
        if not sub.is_dir():
            continue
        if sub.resolve() == VIDEO_THUMB_DIR.resolve():
            continue  # not a legacy per-directory subfolder; it's the video-frame cache
        for f in sub.iterdir():
            dest = THUMB_DIR / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
        try:
            sub.rmdir()
        except OSError:
            pass  # not empty (name collision) - leave it, harmless


def _migrate_embedding_model_tags(conn: sqlite3.Connection) -> None:
    """Older builds stored embeddings.model as "open_clip_name/pretrained".
    v2 uses a short registry key instead so multi-model management doesn't
    need to parse pretrained-tag strings. Renaming is a cheap UPDATE — it
    never touches the actual vectors, so no re-embedding is needed."""
    from .models import MODEL_REGISTRY  # local import: avoid circular import

    legacy_to_key = {
        f"{spec['open_clip_name']}/{spec['pretrained']}": key
        for key, spec in MODEL_REGISTRY.items()
    }
    rows = conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()
    for r in rows:
        new_key = legacy_to_key.get(r["model"])
        if new_key and new_key != r["model"]:
            conn.execute("UPDATE embeddings SET model=? WHERE model=?",
                         (new_key, r["model"]))


def _noop_migration(conn: sqlite3.Connection) -> None:
    """Historical no-op placeholder so the migration version log stays contiguous."""
    pass


def _replay_column_migrations(conn: sqlite3.Connection) -> None:
    """Apply ``COLUMN_MIGRATIONS`` idempotently for libraries predating new columns."""
    for table, col, ddl in COLUMN_MIGRATIONS:
        if col not in _existing_columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def _backfill_label_events(conn: sqlite3.Connection) -> None:
    """First run after upgrading to the event-log design: seed history from
    whatever is currently in `labels` so nothing looks unlabeled."""
    has_events = conn.execute("SELECT 1 FROM label_events LIMIT 1").fetchone()
    if has_events:
        return
    rows = conn.execute("SELECT image_id, tag_id, value, labeled_at FROM labels").fetchall()
    if not rows:
        return
    values = [(r["image_id"], r["tag_id"], r["value"], r["labeled_at"])
              for r in rows]
    # A pre-versioned database reaches migration 1 before migration 2 adds
    # the replayable action column.  Keep that genuine legacy path working;
    # migration 2 will add action='set' through the column default.
    if "action" in _existing_columns(conn, "label_events"):
        conn.executemany(
            "INSERT INTO label_events(image_id, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,'set','migrated',?)", values)
    else:
        conn.executemany(
            "INSERT INTO label_events(image_id, tag_id, value, source, created_at) "
            "VALUES (?,?,?,'migrated',?)", values)


def _migration_1_legacy_additive(conn: sqlite3.Connection) -> None:
    """Capture the old guarded ADD COLUMN behavior as schema version 1."""
    _replay_column_migrations(conn)
    _migrate_embedding_model_tags(conn)
    _backfill_label_events(conn)


def _migration_2_artifact_and_event_actions(conn: sqlite3.Connection) -> None:
    """Make label clears replayable; artifact tables are created by SCHEMA."""
    if "action" not in _existing_columns(conn, "label_events"):
        conn.execute("ALTER TABLE label_events ADD COLUMN action TEXT NOT NULL DEFAULT 'set'")
    if "action" not in _existing_columns(conn, "frame_label_events"):
        conn.execute(
            "ALTER TABLE frame_label_events ADD COLUMN action TEXT NOT NULL DEFAULT 'set'")


def _migration_3_precision_gate(conn: sqlite3.Connection) -> None:
    """Drop rebuildable raw-CLIP classifier data and derived scores.

    Labels and both event logs are deliberately untouched: they are the
    source of truth used to build the first scalar gate after upgrading.
    """
    for table, col, ddl in COLUMN_MIGRATIONS:
        if table == "classifiers" and col not in _existing_columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
    conn.execute("DELETE FROM classifiers")
    conn.execute("DELETE FROM scores")


def _migration_8_collection_recommendations(conn: sqlite3.Connection) -> None:
    """Add album recommendation controls and video scene evidence.

    The model/candidate/feedback tables are created by ``SCHEMA`` before this
    hook. Existing membership rows remain untouched and simply start without
    a representative timestamp.
    """
    for table, col, ddl in COLUMN_MIGRATIONS:
        if (table in ("collections", "collection_video_items")
                and col not in _existing_columns(conn, table)):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def _migration_10_rtmpose_halpe26(conn: sqlite3.Connection) -> None:
    """Swap the pose index from MediaPipe BlazePose-33 to RTMPose Halpe-26.

    Every pose row is dropped rather than converted. The keypoint topology
    changed (33 points to 26), the descriptor anchors changed with it, and
    the confidence scores mean a different thing (SimCC peak height, not
    BlazePose visibility) -- so no stored row is convertible, and keeping any
    would silently mix two incompatible metric spaces in one search index.

    All of it is derived data, rebuildable from the originals by re-running
    the pose index job, and ``init_db`` has already backed the library up
    before calling this. What is NOT touched: labels, collections, tags, and
    every other piece of user data.

    Clearing ``pose_indexed_at`` and ``video_pose_scans`` is what makes the
    job pick the whole library up again -- its staleness check looks at
    exactly those two.
    """
    # pose_dino_embeddings rows disappear with their parents via ON DELETE
    # CASCADE; the index job recomputes them from the person crops.
    conn.execute("PRAGMA foreign_keys=ON")
    for table in ("pose_instances", "video_pose_instances", "video_pose_scans"):
        conn.execute(f"DELETE FROM {table}")
    conn.execute("UPDATE images SET pose_indexed_at=NULL")

    # The 3D descriptor columns are NOT NULL, so they cannot simply be left
    # unwritten -- and ALTER TABLE cannot relax the nullability of the 2D
    # columns that an upgraded library added as nullable. Rebuild both tables
    # from the schema of record instead; they are empty by this point, so
    # there is nothing to copy across.
    #
    # Deliberately NOT executescript: it issues an implicit COMMIT, which
    # would end the BEGIN IMMEDIATE the migration runner opened and give up
    # the rollback-on-failure guarantee.
    for table in ("pose_instances", "video_pose_instances"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(POSE_INSTANCES_DDL)
    conn.execute(VIDEO_POSE_INSTANCES_DDL)
    for statement in POSE_INDEX_DDL:
        conn.execute(statement)


def _migration_11_media_views(conn: sqlite3.Connection) -> None:
    """Backfill existing view timestamps into the media_views table created by SCHEMA.

    Pre-upgrade databases only kept ``images.last_viewed_at`` without counts or
    dwell times. Migrating preserves history for lucky picks; NULL ``dwell_ms``
    signals unknown duration (treated as the weakest view signal).
    """
    rows = conn.execute(
        "SELECT id, last_viewed_at FROM images WHERE last_viewed_at IS NOT NULL").fetchall()
    if not rows:
        return
    conn.executemany(
        "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
        "VALUES ('image', ?, NULL, NULL, 'migrated', ?)",
        [(r["id"], r["last_viewed_at"]) for r in rows])


def _migration_13_app_trash(conn: sqlite3.Connection) -> None:
    """App trash table.

    ``init_db`` executes SCHEMA before running migrations, so existing databases
    already get this table via CREATE TABLE IF NOT EXISTS. Re-running the same
    idempotent DDL records a version marker: because trash moves user originals,
    downgrade protection must explicitly know the DB understands `trash_items`.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trash_items (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL,
            ref_id INTEGER NOT NULL,
            original_path TEXT NOT NULL,
            stored_name TEXT NOT NULL,
            size INTEGER,
            deleted_at TEXT NOT NULL
        )""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trash_ref ON trash_items(kind, ref_id)")


def _migration_14_person_decisions(conn: sqlite3.Connection) -> None:
    """Person clustering decisions event table.

    Same idempotent DDL marker pattern as _migration_13: future constrained
    re-clustering depends on this table, so downgrade protection must explicitly
    detect that the DB accumulates clustering decisions.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS person_decisions (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL,
            undone_at TEXT
        )""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_person_decisions_kind "
        "ON person_decisions(kind, undone_at)")


def _migration_15_clothing_fallback_crops(conn: sqlite3.Connection) -> None:
    """Drop clothing vectors produced by the old full-person-bbox fallback crop.

    Person detection boxes include outstretched limbs, so the old fallback crop
    (18%-58% of full box width) captured mostly background while still marking
    `cloth_indexed_at`. This clears only affected parts so the next axis-index
    pass recomputes them with `regions.body_boxes` without touching pose-guided crops.
    """
    # This is deliberately frozen here instead of calling the current
    # regions/pose feature code. A historical migration must keep its old
    # visibility threshold and keypoint layout even if those modules evolve.
    kp_count = 26
    # Freeze both the old runtime value and NumPy's float32 comparison
    # semantics. ``np.float32(0.45) >= 0.45`` is true because NumPy promotes
    # the Python threshold to float32; unpacking the rounded value preserves
    # that boundary without importing NumPy or pose.config().
    visibility_threshold = struct.unpack("<f", struct.pack("<f", 0.45))[0]
    shoulder_indices = (5, 6)
    hip_indices = (11, 12)
    lower_indices = (13, 14, 15, 16)
    scope = "pose_instance"
    families = ("dino", "clip", "color")

    rows = conn.execute(
        "SELECT pi.id, pi.image_id, pi.kp2d FROM pose_instances pi "
        "WHERE pi.bbox IS NOT NULL"
    ).fetchall()
    victims: list[tuple[int, str]] = []
    images: set[int] = set()

    def visible(blob: bytes | memoryview, index: int) -> bool:
        # Halpe-26 rows are float32 x/y/visibility triples. Reading only the
        # visibility lane avoids importing NumPy or the current pose module.
        return struct.unpack_from("<f", blob, index * 3 * 4 + 2 * 4)[0] >= visibility_threshold

    for row in rows:
        blob = row["kp2d"]
        if blob is None or len(blob) < kp_count * 3 * 4:
            continue
        shoulders = any(visible(blob, index) for index in shoulder_indices)
        hips = any(visible(blob, index) for index in hip_indices)
        lower = any(visible(blob, index) for index in lower_indices)
        parts: list[str] = []
        if not (shoulders and hips):
            parts.append("upper")
        if not (hips and lower):
            parts.append("lower")
        for part in parts:
            victims.append((int(row["id"]), part))
        if parts:
            images.add(int(row["image_id"]))

    if not victims:
        return
    conn.executemany(
        "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
        [
            (scope, instance_id, f"cloth_{part}_{family}")
            for instance_id, part in victims
            for family in families
        ],
    )
    conn.executemany(
        "UPDATE images SET cloth_indexed_at=NULL WHERE id=?",
        [(image_id,) for image_id in sorted(images)],
    )


def _migration_16_video_frame_axes(conn: sqlite3.Connection) -> None:
    """Frame-level axis vectors and per-frame scan markers.

    Same idempotent DDL marker pattern as _migration_13/14: `video_frame_regions`
    keys frames by `(video_id, ts, space, model)` rather than `video_frames.id`
    (which INSERT OR REPLACE rotates), so downgrade guards and tools must detect this.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS video_frame_regions (
            video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
            ts REAL NOT NULL,
            space TEXT NOT NULL,
            model TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (video_id, ts, space, model)
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_video_frame_regions_space "
                 "ON video_frame_regions(space, model)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS video_axis_scans (
            video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
            ts REAL NOT NULL,
            axis TEXT NOT NULL,
            scanned_at TEXT NOT NULL,
            PRIMARY KEY (video_id, ts, axis)
        )""")


def _migration_17_masked_clothing_vectors(conn: sqlite3.Connection) -> None:
    """Discard rectangular clothing embeddings before switching distributions.

    Mask-pooled DINO vectors and mask-only colour histograms must never share a
    search matrix with the old whole-rectangle vectors. Clothing is derived
    data, so clearing it is safe; the normal photo/video backfills rebuild it.
    """
    spaces = tuple(f"cloth_{part}_{family}" for part in ("upper", "lower")
                   for family in ("dino", "clip", "color"))
    placeholders = ",".join("?" for _ in spaces)
    conn.execute(f"DELETE FROM region_embeddings WHERE space IN ({placeholders})", spaces)
    conn.execute("UPDATE images SET cloth_indexed_at=NULL WHERE pose_indexed_at IS NOT NULL")
    conn.execute("DELETE FROM video_axis_scans WHERE axis='clothing'")


def _migration_18_segformer_b2_clothing_vectors(conn: sqlite3.Connection) -> None:
    """Rebuild clothing features after upgrading the human parser to B2.

    The vector dimensions did not change, but the pixels admitted by the mask
    did.  Keeping B0-derived and B2-derived garments in one search matrix
    would make ranking depend on backfill order, so all derived photo and
    video clothing vectors are deliberately rebuilt together.
    """
    spaces = tuple(f"cloth_{part}_{family}" for part in ("upper", "lower")
                   for family in ("dino", "clip", "color"))
    placeholders = ",".join("?" for _ in spaces)
    conn.execute(f"DELETE FROM region_embeddings WHERE space IN ({placeholders})", spaces)
    conn.execute(f"DELETE FROM video_frame_regions WHERE space IN ({placeholders})", spaces)
    conn.execute("UPDATE images SET cloth_indexed_at=NULL WHERE pose_indexed_at IS NOT NULL")
    conn.execute("DELETE FROM video_axis_scans WHERE axis='clothing'")


def _migration_21_startup_columns(conn: sqlite3.Connection) -> None:
    """Version the former every-startup additive column checks.

    These columns were historically added after ``SCHEMA`` and outside the
    migration ledger. Keeping the guarded checks in this numbered migration
    lets an existing v20 database gain them transactionally while preserving
    the same idempotent behavior for a fresh database.
    """
    for table, col, ddl in (
        ("pose_instances", "orientation", "TEXT NOT NULL DEFAULT 'unknown'"),
        ("pose_instances", "orientation_confidence", "REAL NOT NULL DEFAULT 0.0"),
        ("pose_instances", "orientation_reason", "TEXT"),
        ("collections", "pinned", "INTEGER NOT NULL DEFAULT 0"),
        ("images", "cover_indexed_at", "TEXT"),
        ("video_frames", "sharpness", "REAL"),
    ):
        if col not in _existing_columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def _migration_23_nudenet_index(conn: sqlite3.Connection) -> None:
    # NudeNet becomes the exposure verdict of record: one row per pose instance
    # (photos and video frames), plus the per-image mark that makes a re-pose
    # re-queue the image — the same pattern as the neighborhood axes.
    conn.execute(NUDENET_PERSONS_DDL)
    conn.execute(NUDENET_PERSONS_INDEX_DDL)
    if "nudenet_indexed_at" not in _existing_columns(conn, "images"):
        conn.execute("ALTER TABLE images ADD COLUMN nudenet_indexed_at TEXT")


def _migration_24_nudenet_garment_crops(conn: sqlite3.Connection) -> None:
    """Rebuild both garment-shaped axes after they stopped using SegFormer-B2.

    The clothing axis now cuts where NudeNet's covered boxes are, with the
    skeleton crop as the fallback, and exposure reads NudeNet's covered/exposed
    verdict for torso and hips (arms and legs keep the skin ratio).  Neither
    vector changed shape, but both describe different pixels, and mixing old
    with new would make ranking depend on backfill order — the same reasoning,
    and the same remedy, as migration 18.

    The garment-locator vote table goes too: it belonged to a B2-vs-NudeNet
    comparison the user decided not to run.
    """
    spaces = tuple(f"cloth_{part}_{family}" for part in ("upper", "lower")
                   for family in ("dino", "clip", "color"))
    placeholders = ",".join("?" for _ in spaces)
    conn.execute(f"DELETE FROM region_embeddings WHERE space IN ({placeholders})", spaces)
    conn.execute(f"DELETE FROM video_frame_regions WHERE space IN ({placeholders})", spaces)
    conn.execute("UPDATE images SET cloth_indexed_at=NULL WHERE pose_indexed_at IS NOT NULL")
    conn.execute("DELETE FROM video_axis_scans WHERE axis='clothing'")
    # Exposure: the superseded vectors are exactly the ones carrying the old
    # algorithm's tag, so they can be removed by name rather than by guessing.
    conn.execute("DELETE FROM region_embeddings WHERE space='cloth_coverage' AND model='skin-ycbcr-v1'")
    conn.execute("DELETE FROM video_frame_regions WHERE space='cloth_coverage' AND model='skin-ycbcr-v1'")
    conn.execute("UPDATE images SET cover_indexed_at=NULL WHERE pose_indexed_at IS NOT NULL")
    conn.execute("DELETE FROM video_axis_scans WHERE axis='exposure'")
    conn.execute("DROP TABLE IF EXISTS garment_locator_votes")


def _migration_25_remove_caption_feature(conn: sqlite3.Connection) -> None:
    """Remove the caption proof of concept, tables and all.

    Florence-2 generation was retired on 2026-09-23 because its checkpoints
    pin ``transformers==4.49`` and SAM2 needs 4.56+; the user then decided the
    stored captions were not worth keeping either. With nothing able to write
    a caption and nothing left to read, three tables, two settings and a job
    kind were describing a feature that no longer exists.

    ``init_db`` takes a full database backup before any migration runs, so the
    rows are recoverable from ``data/backups/`` if that judgement changes.

    Queued and historical ``caption_index`` jobs go too: the handler is no
    longer registered, and startup recovery would otherwise requeue work that
    can only fail with "unknown kind".
    """
    for table in ("caption_embeddings", "image_captions_fts", "image_captions"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute("DELETE FROM settings WHERE key IN ('caption_enabled', 'caption_model')")
    conn.execute("DELETE FROM artifact_status WHERE artifact IN ('caption', 'caption_embedding')")
    conn.execute("DELETE FROM jobs WHERE kind='caption_index'")


_STEPS_V31_COLUMNS = (
    "id, trail_id, step_index, from_image_id, from_video_id, from_ts, to_kind, to_id, "
    "to_ts, weights, modes, rank, created_at")


def _migration_31_frame_trail_steps(conn: sqlite3.Connection) -> None:
    """Allow exploration trails to start from and end at video frames.

    SQLite cannot drop NOT NULL on ``from_image_id``, so rebuild the table from
    SCHEMA and copy existing image-origin rows with NULL ``from_video_id`` /
    ``from_ts`` / ``to_ts``. Fresh libraries already have the new table.
    """
    cols = _existing_columns(conn, "neighborhood_steps")
    if "from_video_id" not in cols:
        ddl = SCHEMA[SCHEMA.index("CREATE TABLE IF NOT EXISTS neighborhood_steps"):]
        ddl = ddl[:ddl.index(");") + 2].replace(
            "CREATE TABLE IF NOT EXISTS neighborhood_steps",
            "CREATE TABLE neighborhood_steps_v31")
        conn.execute(ddl)
        conn.execute(
            f"INSERT INTO neighborhood_steps_v31 ({_STEPS_V31_COLUMNS}) "
            "SELECT id, trail_id, step_index, from_image_id, NULL, NULL, to_kind, to_id, "
            "NULL, weights, modes, rank, created_at FROM neighborhood_steps")
        conn.execute("DROP TABLE neighborhood_steps")
        conn.execute("ALTER TABLE neighborhood_steps_v31 RENAME TO neighborhood_steps")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_steps_trail "
                     "ON neighborhood_steps(trail_id, step_index)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_steps_from "
                     "ON neighborhood_steps(from_image_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_steps_from_video "
                 "ON neighborhood_steps(from_video_id, from_ts)")


def _migration_32_collection_skips(conn: sqlite3.Connection) -> None:
    """Add neutral recommendation feedback without rewriting membership or labels."""
    conn.execute("""CREATE TABLE IF NOT EXISTS collection_recommendation_skips (
        collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
        media_type TEXT NOT NULL, media_id INTEGER NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY (collection_id, media_type, media_id))""")


def _migration_33_video_bookmarks(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS video_bookmarks (
        id INTEGER PRIMARY KEY,
        video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        ts_ms INTEGER NOT NULL CHECK(ts_ms >= 0), label TEXT NOT NULL DEFAULT '',
        source_signature TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        UNIQUE(video_id, ts_ms, source_signature))""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_video_bookmarks_video "
                 "ON video_bookmarks(video_id, ts_ms)")



def _migration_34_moment_frames(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS moment_frames (
        video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        ts REAL NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(video_id, ts))""")


def _migration_35_minor_blocks(conn: sqlite3.Connection) -> None:
    """Minor-protection block tables (app/minor_guard.py). Versioned so older
    scans cannot silently flip blocked rows back from missing=1 to missing=0."""
    conn.execute("""CREATE TABLE IF NOT EXISTS minor_blocks (
        image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
        size INTEGER, mtime REAL,            -- 判斷當時的檔案指紋;換了就重判
        score REAL NOT NULL, model TEXT NOT NULL,
        blocked_at TEXT NOT NULL,
        allowed INTEGER NOT NULL DEFAULT 0   -- 使用者放行的誤判
    )""")
    # Videos: block the entire video if any frame triggers; ts is the triggering frame.
    conn.execute("""CREATE TABLE IF NOT EXISTS minor_video_blocks (
        video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
        size INTEGER, mtime REAL,
        score REAL NOT NULL, ts REAL, model TEXT NOT NULL,
        blocked_at TEXT NOT NULL,
        allowed INTEGER NOT NULL DEFAULT 0
    )""")
    # Per-video rowid watermark on video_frames: sweeps inspect only newly inserted/rewritten rows.
    conn.execute("""CREATE TABLE IF NOT EXISTS minor_video_checks (
        video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        max_rowid INTEGER NOT NULL
    )""")


def _migration_36_replay_clips(conn: sqlite3.Connection) -> None:
    columns = {r[1] for r in conn.execute("PRAGMA table_info(video_bookmarks)")}
    for name, ddl in (("start_ms", "INTEGER"), ("end_ms", "INTEGER"),
                      ("revision", "INTEGER NOT NULL DEFAULT 1"),
                      ("use_for_recommendation", "INTEGER NOT NULL DEFAULT 0")):
        if name not in columns:
            conn.execute(f"ALTER TABLE video_bookmarks ADD COLUMN {name} {ddl}")
    # Preserve the old, explicitly enabled moment-source policy for existing
    # points. New saves have an independent, save-only default.
    raw = conn.execute("SELECT value FROM settings WHERE key='lucky.taste_sources.v1'").fetchone()
    import json
    try:
        enabled = raw is None or json.loads(raw[0]).get("moments_enabled", False) is True
    except (ValueError, TypeError, AttributeError):
        enabled = False
    if enabled and "use_for_recommendation" not in columns:
        conn.execute("UPDATE video_bookmarks SET use_for_recommendation=1")
    # moment_features: no longer written since moment_sync creates searchable frames (see app/moment_features.py); kept for existing DBs.
    conn.execute("""CREATE TABLE IF NOT EXISTS moment_features (
        bookmark_id INTEGER NOT NULL REFERENCES video_bookmarks(id) ON DELETE CASCADE,
        model_id TEXT NOT NULL, recipe_version INTEGER NOT NULL,
        source_signature TEXT NOT NULL, assignment_revision INTEGER NOT NULL,
        requested_ts REAL NOT NULL, actual_ts REAL NOT NULL, vector BLOB NOT NULL,
        created_at TEXT NOT NULL, PRIMARY KEY(bookmark_id, model_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS replay_lists (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS replay_list_items (
        list_id INTEGER NOT NULL REFERENCES replay_lists(id) ON DELETE CASCADE,
        bookmark_id INTEGER NOT NULL REFERENCES video_bookmarks(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, PRIMARY KEY(list_id, bookmark_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS search_recipes (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, payload TEXT NOT NULL,
        revision INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")


def _migration_37_moment_undo(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS moment_delete_undo (
        token TEXT PRIMARY KEY, video_id INTEGER NOT NULL,
        expires_at REAL NOT NULL, payload TEXT NOT NULL)""")


def _migration_38_remove_exposure_review(conn: sqlite3.Connection) -> None:
    """Drop retired exposure_review and Sapiens2 comparison tables."""
    for table in (
        "sapiens_nudenet_boxes",
        "sapiens_nudenet_runs",
        "sapiens_person_maps",
        "sapiens_runs",
        "exposure_annotation_events",
        "exposure_annotations",
    ):
        conn.execute(f"DROP TABLE IF EXISTS {table}")


MIGRATIONS = [
    (1, "legacy-additive-columns", _migration_1_legacy_additive),
    (2, "artifact-lifecycle-and-clear-events", _migration_2_artifact_and_event_actions),
    (3, "scalar-precision-gates", _migration_3_precision_gate),
    (4, "optional-caption-search", _noop_migration),
    (5, "optional-face-recognition", _noop_migration),
    (6, "video-frame-face-recognition", _noop_migration),
    (7, "optional-caption-embeddings", _noop_migration),
    (8, "collection-recommendations", _migration_8_collection_recommendations),
    (9, "video-frame-pose", _noop_migration),
    (10, "rtmpose-halpe26-pose-index", _migration_10_rtmpose_halpe26),
    (11, "media-view-events", _migration_11_media_views),
    (12, "neighborhood-axis-marks", _replay_column_migrations),
    (13, "app-managed-trash", _migration_13_app_trash),
    (14, "person-decisions", _migration_14_person_decisions),
    (15, "clothing-fallback-crops", _migration_15_clothing_fallback_crops),
    (16, "video-frame-axes", _migration_16_video_frame_axes),
    (17, "masked-clothing-vectors", _migration_17_masked_clothing_vectors),
    (18, "segformer-b2-clothing-vectors", _migration_18_segformer_b2_clothing_vectors),
    (19, "exposure-human-annotations", _noop_migration),
    (20, "sapiens-exposure-runs", _noop_migration),
    (21, "startup-additive-columns", _migration_21_startup_columns),
    (22, "sapiens-nudenet-boxes", _noop_migration),
    (23, "nudenet-index", _migration_23_nudenet_index),
    (24, "nudenet-garment-crops", _migration_24_nudenet_garment_crops),
    (25, "remove-caption-feature", _migration_25_remove_caption_feature),
    (26, "scene-sam2-mark", _replay_column_migrations),
    (27, "sam2-clothing-and-frame-outcomes", _replay_column_migrations),
    (28, "sam2-exposure", _replay_column_migrations),
    (29, "smart-albums", _replay_column_migrations),
    (30, "reference-frames", _noop_migration),
    (31, "frame-trail-steps", _migration_31_frame_trail_steps),
    (32, "neutral-collection-feedback", _migration_32_collection_skips),
    (33, "independent-video-bookmarks", _migration_33_video_bookmarks),
    (34, "searchable-moment-frames", _migration_34_moment_frames),
    (35, "minor-blocks", _migration_35_minor_blocks),
    (36, "replay-clips-and-explicit-moment-intent", _migration_36_replay_clips),
    (37, "complete-moment-delete-undo", _migration_37_moment_undo),
    (38, "remove-exposure-review", _migration_38_remove_exposure_review),
]


def _database_schema_version() -> int:
    if not DB_PATH.is_file():
        return 0
    conn = sqlite3.connect(DB_PATH, timeout=5)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if not exists:
            return 0
        row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
        return int(row[0] or 0)
    finally:
        conn.close()


def _assert_startup_transaction_boundary(operation: str) -> None:
    """Refuse startup/schema work while this thread owns an open write txn.

    ``init_db`` owns the transaction it starts. Calling it from a feature's
    transaction would otherwise make ``BEGIN IMMEDIATE`` fail and the generic
    error path would roll back the caller's unrelated writes. The check also
    runs before the online backup, which cannot safely snapshot an uncommitted
    write from this connection.
    """
    conn = getattr(_local, "conn", None)
    if conn is not None and conn.in_transaction:
        raise RuntimeError(
            f"{operation} cannot run inside an active database transaction"
        )


def _backup_before_migration(from_version: int) -> Path:
    """Use SQLite's online backup API so committed WAL contents are included."""
    _assert_startup_transaction_boundary("database backup")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = BACKUP_DIR / (
        f"library.pre-v{from_version}-to-v{CURRENT_SCHEMA_VERSION}.{stamp}.sqlite3")
    source = sqlite3.connect(DB_PATH, timeout=30)
    target = sqlite3.connect(dest)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    return dest


def _execute_schema(conn: sqlite3.Connection) -> None:
    """Execute the schema-of-record without ``executescript`` auto-commit.

    ``sqlite3.Connection.executescript`` commits a pending transaction before
    executing its input. Splitting complete statements lets startup keep the
    schema DDL and numbered migrations inside the one transaction opened by
    ``init_db``; a failed upgrade can therefore roll back to its backup point.
    """
    pending: list[str] = []
    for line in SCHEMA.splitlines(keepends=True):
        pending.append(line)
        script = "".join(pending)
        if not sqlite3.complete_statement(script):
            continue
        statement = script.strip()
        if statement:
            conn.execute(statement)
        pending.clear()
    if "".join(pending).strip():
        raise RuntimeError("database schema contains an incomplete SQL statement")


def init_db() -> None:
    # Check before version discovery and backup so rejecting a nested startup
    # operation cannot roll back the caller's transaction.
    _assert_startup_transaction_boundary("init_db")
    previous_version = _database_schema_version()
    if previous_version > CURRENT_SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema version {previous_version} is newer than "
            f"supported version {CURRENT_SCHEMA_VERSION}"
        )
    if DB_PATH.is_file() and previous_version < CURRENT_SCHEMA_VERSION:
        _backup_before_migration(previous_version)
    conn = get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _execute_schema(conn)
        for version, name, migrate in MIGRATIONS:
            if version <= previous_version:
                continue
            migrate(conn)
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations(version, name, applied_at) VALUES (?,?,?)",
                (version, name, now()))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    _migrate_thumb_layout()


# ---- small helpers used across modules ----

def not_reference_frame(alias: str) -> str:
    """SQL predicate ensuring `alias` (with video_id and ts) is not a reference-only frame.
    Apply to all queries that treat video frames as search candidates."""
    return (f"NOT EXISTS (SELECT 1 FROM reference_frames rf "
            f"WHERE rf.video_id = {alias}.video_id AND rf.ts = {alias}.ts)")


def query(sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    return get_conn().execute(sql, args).fetchall()


@contextmanager
def transaction():
    """Thread-local, nestable write transaction for multi-table invariants."""
    conn = get_conn()
    depth = int(getattr(_local, "transaction_depth", 0))
    savepoint = f"lis_sp_{depth}"
    if depth == 0:
        conn.execute("BEGIN IMMEDIATE")
    else:
        conn.execute(f"SAVEPOINT {savepoint}")
    _local.transaction_depth = depth + 1
    try:
        yield conn
        if depth == 0:
            conn.commit()
        else:
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    except BaseException:
        if depth == 0:
            conn.rollback()
        else:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        raise
    finally:
        _local.transaction_depth = depth


def execute(sql: str, args: tuple = ()) -> int:
    conn = get_conn()
    cur = conn.execute(sql, args)
    if not getattr(_local, "transaction_depth", 0):
        conn.commit()
    return cur.lastrowid


def execute_rowcount(sql: str, args: tuple = ()) -> int:
    """Execute a write and return affected rows for conditional state claims.

    ``execute`` intentionally retains its historical ``lastrowid`` return
    value because enqueue callers depend on it. JobRunner uses this separate
    helper for ``UPDATE ... WHERE state=...`` operations where a successful
    claim must be distinguished from a racing cancellation.
    """
    conn = get_conn()
    cur = conn.execute(sql, args)
    if not getattr(_local, "transaction_depth", 0):
        conn.commit()
    return int(cur.rowcount)


def executemany(sql: str, rows: list[tuple]) -> None:
    conn = get_conn()
    conn.executemany(sql, rows)
    if not getattr(_local, "transaction_depth", 0):
        conn.commit()


def get_setting(key: str, default: str | None = None) -> str | None:
    row = query("SELECT value FROM settings WHERE key=?", (key,))
    return row[0]["value"] if row else default


def set_setting(key: str, value: str) -> None:
    execute("INSERT INTO settings(key, value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def delete_setting(key: str) -> None:
    execute("DELETE FROM settings WHERE key=?", (key,))


def tag_descendants(tag_id: int) -> set[int]:
    """tag_id plus all descendant tag ids (hierarchical taxonomy)."""
    children: dict[int, list[int]] = {}
    for row in query("SELECT id, parent_id FROM tags"):
        if row["parent_id"] is not None:
            children.setdefault(row["parent_id"], []).append(row["id"])
    out = {tag_id}
    stack = [tag_id]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in out:
                out.add(child)
                stack.append(child)
    return out
