from PIL import Image

from app import indexer
from conftest import make_image, unit_vec


def test_image_assets_are_not_reused_after_database_id_reuse(app_db, api_client):
    source = app_db.DATA_DIR / "current.jpg"
    source.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 10), "navy").save(source)
    image_id = make_image(
        app_db, str(source), unit_vec(8, 0), mtime=source.stat().st_mtime)

    thumb = indexer.thumb_path(image_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (6, 5), "navy").save(thumb)

    detail = api_client.get(f"/api/images/{image_id}").json()
    assert detail["mtime"] == source.stat().st_mtime

    thumb_response = api_client.get(f"/api/thumb/{image_id}?v=current-source")
    file_response = api_client.get(f"/api/file/{image_id}?v=current-source")
    assert thumb_response.status_code == 200
    assert file_response.status_code == 200
    assert "no-store" in thumb_response.headers["cache-control"]
    assert "no-store" in file_response.headers["cache-control"]
