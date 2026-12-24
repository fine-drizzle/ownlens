import warnings

from PIL import Image

from app.image_io import oriented_rgb


def test_palette_transparency_bytes_are_flattened_without_pillow_warning():
    image = Image.new("P", (2, 1))
    palette = [0] * 768
    palette[3:6] = [255, 0, 0]
    image.putpalette(palette)
    image.putdata([0, 1])
    image.info["transparency"] = bytes([0, 255])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = oriented_rgb(image)

    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert result.getpixel((1, 0)) == (255, 0, 0)
    assert not [w for w in caught if "Palette images with Transparency" in str(w.message)]


def test_rgba_is_flattened_on_the_same_background():
    image = Image.new("RGBA", (1, 1), (10, 20, 30, 0))
    assert oriented_rgb(image).getpixel((0, 0)) == (255, 255, 255)
