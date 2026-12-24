"""Serve the real app on loopback with synthetic photos and an ephemeral database."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading

data = Path(sys.argv[1]).resolve()
if not data.is_dir() or any(data.iterdir()):
    raise RuntimeError("Expected a new, empty browser test directory")
os.environ.update(LIS_DATA_DIR=str(data), LIS_TEST_MODE="1", LIS_MODE="test",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
import uvicorn
from app import db, jobs, models, video, visual_model
from app.main import app

jobs.ensure_worker_started = lambda: None
# The UI exercises real upload decoding, filtering and ranking with fixed vectors.
models.embed_images = lambda key, images: np.tile([1, 0, 0, 0], (len(images), 1)).astype(np.float32)
visual_model.embed_images = lambda images, key=None: models.embed_images(key, images)
db.init_db()
db.set_setting("onboarding_complete", "1")
db.set_setting("videos_enabled", "1")
for i in range(1, 5):
    path = data / f"qa-{i}.jpg"
    Image.new("RGB", (160, 120), (40*i, 48, 96)).save(path)
    image_id = db.execute(
        "INSERT INTO images(path,width,height,size,mtime,indexed_at) VALUES (?,?,?,?,?,?)",
        (str(path), 160, 120, path.stat().st_size, i, db.now()))
    (db.THUMB_DIR / f"{image_id}.jpg").write_bytes(path.read_bytes())
    db.execute("INSERT INTO embeddings(image_id,model,vector) VALUES (?,?,?)",
               (image_id, models.primary_model(), np.eye(4, dtype=np.float32)[i-1].tobytes()))
    if i <= 3:
        tag = db.execute(
            "INSERT INTO tags(name,kind,feature_space,auto_lo,auto_hi,created_at)"
            " VALUES (?,'binary','semantic',0.4,0.9,?)", (f"Tag {i}", db.now()))
        db.execute("INSERT INTO review_queue(image_id,tag_id,score,created_at) VALUES (?,?,0.7,?)",
                   (image_id, tag, db.now()))
album = db.execute("INSERT INTO collections(name,created_at) VALUES ('QA photos',?)", (db.now(),))
db.execute("INSERT INTO collection_items(collection_id,image_id,added_at) VALUES (?,1,?)",
           (album, db.now()))
clip = data / "qa-clip.mp4"
subprocess.run([video.ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi", "-i",
                "color=c=teal:s=160x120:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
               check=True, timeout=30)
vid = db.execute("INSERT INTO videos(path,size,duration,width,height,missing,play_status,vcodec)"
                 " VALUES (?,?,3,160,120,0,'direct','h264')", (str(clip), clip.stat().st_size))
db.execute("INSERT INTO video_frames(video_id,ts,model,vector,thumb) VALUES (?,1,?,?,1)",
           (vid, models.primary_model(), np.eye(4, dtype=np.float32)[0].tobytes()))
Image.new("RGB", (160, 120), "teal").save(db.VIDEO_THUMB_DIR / f"{vid}_1000.jpg")

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="warning",
                                           timeout_graceful_shutdown=4))

    def stop_on_request():
        sys.stdin.readline()
        server.should_exit = True

    threading.Thread(target=stop_on_request, daemon=True).start()
    print(f"UX_FIXTURE_PORT={listener.getsockname()[1]}", flush=True)
    server.run(sockets=[listener])
