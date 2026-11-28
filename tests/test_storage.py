"""Tests for uploads from any image domain: photos, TIFF microscopy, 16-bit scans, DICOM.

Every upload must end up as a file a browser can show (8-bit JPEG/PNG/WebP/BMP/GIF)
with the same pixel size the boxes refer to.
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db, storage
from app.main import app
from app.storage import prepare_image, stored_name


def encode(image: Image.Image, fmt: str, **options) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def stored(prepared) -> Image.Image:
    return Image.open(BytesIO(prepared.data))


def dicom_bytes(name: str) -> bytes:
    pydicom_data = pytest.importorskip("pydicom.data")
    return Path(pydicom_data.get_testdata_file(name)).read_bytes()


# ---------- files browsers show as they are ----------

@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP", "GIF"])
def test_browser_formats_are_kept_byte_for_byte(fmt):
    data = encode(Image.new("RGB", (40, 30), "teal"), fmt)
    prepared = prepare_image(data, f"x.{fmt.lower()}")
    assert prepared.data == data
    assert (prepared.width, prepared.height, prepared.format, prepared.notes) == (40, 30, fmt, [])


def test_grayscale_and_transparent_images_are_kept():
    for image in (Image.new("L", (10, 10), 128), Image.new("RGBA", (10, 10), (1, 2, 3, 100))):
        data = encode(image, "PNG")
        assert prepare_image(data, "x.png").data == data


# ---------- files that need converting ----------

def test_tiff_becomes_png_with_same_pixels():
    image = Image.new("RGB", (50, 20), "orange")
    prepared = prepare_image(encode(image, "TIFF"), "cells.tif")

    assert prepared.format == "PNG"
    assert prepared.notes == ["TIFF saved as PNG"]
    assert stored(prepared).size == (50, 20)
    assert stored(prepared).getpixel((0, 0)) == image.getpixel((0, 0))


def test_16_bit_image_is_contrast_stretched_not_darkened():
    # A typical microscope or X-ray image: values only use 1000..3000 of 0..65535.
    # Dividing by 256 would give values 3..11, an almost black image.
    values = np.linspace(1000, 3000, 100 * 80).reshape(80, 100).astype(np.uint16)
    prepared = prepare_image(encode(Image.fromarray(values), "PNG"), "scan.png")

    pixels = np.asarray(stored(prepared))
    assert stored(prepared).mode == "L"
    assert pixels.min() == 0 and pixels.max() == 255          # full contrast
    assert "16-bit converted to 8-bit" in prepared.notes


def test_float_tiff_is_converted():
    values = np.random.default_rng(0).normal(0, 1, (30, 40)).astype(np.float32)
    prepared = prepare_image(encode(Image.fromarray(values), "TIFF"), "depth.tiff")
    assert stored(prepared).mode == "L" and stored(prepared).size == (40, 30)


def test_cmyk_jpeg_becomes_rgb_jpeg():
    prepared = prepare_image(encode(Image.new("CMYK", (20, 20), (0, 255, 255, 0)), "JPEG"), "print.jpg")
    assert prepared.format == "JPEG"
    assert stored(prepared).mode == "RGB"
    assert "CMYK converted to 8-bit" in prepared.notes


def test_multi_page_tiff_uses_the_first_page():
    pages = [Image.new("L", (16, 16), v) for v in (10, 200)]
    data = encode(pages[0], "TIFF", save_all=True, append_images=pages[1:])

    prepared = prepare_image(data, "stack.tif")

    assert "first of 2 pages used" in prepared.notes
    assert stored(prepared).getpixel((0, 0)) == 10


def test_huge_image_is_scaled_down():
    prepared = prepare_image(encode(Image.new("L", (12_000, 300)), "PNG"), "panorama.png")
    assert (prepared.width, prepared.height) == (10_000, 250)
    assert "scaled down to 10000 x 250" in prepared.notes


def test_not_an_image_is_refused():
    with pytest.raises(ValueError, match="not a valid image"):
        prepare_image(b"%PDF-1.4 hello", "doc.png")


# ---------- medical images (DICOM) ----------

@pytest.mark.parametrize("name", ["CT_small.dcm", "MR_small.dcm"])
def test_dicom_scans_become_8_bit_png(name):
    prepared = prepare_image(dicom_bytes(name), name)

    image = stored(prepared)
    assert prepared.format == "PNG" and image.mode == "L"
    assert "DICOM saved as PNG" in prepared.notes
    assert np.asarray(image).std() > 20   # real contrast, not a flat grey or black picture


def test_dicom_is_recognised_without_the_suffix():
    # DICOM files often have no suffix at all; the file itself says "DICM".
    assert prepare_image(dicom_bytes("CT_small.dcm"), "IM0001").format == "PNG"


def test_broken_dicom_is_refused_with_a_reason():
    with pytest.raises(ValueError, match="DICOM file could not be read"):
        prepare_image(b"\0" * 128 + b"DICM" + b"\0" * 50, "x.dcm")


# ---------- stored names ----------

@pytest.mark.parametrize("name, fmt, expected", [
    ("photo.JPG", "JPEG", "photo.JPG"),        # unchanged file keeps its name
    ("photo.jpeg", "JPEG", "photo.jpeg"),
    ("photo.jfif", "JPEG", "photo.jpg"),       # rare suffix: renamed to one every browser knows
    ("cells.tif", "PNG", "cells.png"),         # converted: the name says what is stored
    ("ct.dcm", "PNG", "ct.png"),
])
def test_stored_name(name, fmt, expected):
    prepared = storage.PreparedImage(b"", 1, 1, fmt)
    assert stored_name(name, prepared) == expected


# ---------- through the API ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def test_upload_from_any_domain(client):
    project_id = client.post("/api/projects", json={"name": "Mixed", "classes": ["thing"]}).json()["id"]
    files = [
        ("files", ("street.jpg", encode(Image.new("RGB", (64, 48)), "JPEG"), "image/jpeg")),
        ("files", ("cells.tif", encode(Image.new("RGB", (32, 32)), "TIFF"), "image/tiff")),
        ("files", ("ct.dcm", dicom_bytes("CT_small.dcm"), "application/dicom")),
        ("files", ("notes.txt", b"hello", "text/plain")),
    ]

    body = client.post(f"/api/projects/{project_id}/images", files=files).json()

    assert [(u["original_name"], u["file_name"]) for u in body["uploaded"]] == [
        ("street.jpg", "street.jpg"), ("cells.tif", "cells.png"), ("ct.dcm", "ct.png")]
    assert body["uploaded"][0]["notes"] == []
    assert body["skipped"] == [{"file_name": "notes.txt", "reason": "unsupported file type"}]
    # The stored CT scan is served as a PNG the browser can show, at its real size.
    ct = body["uploaded"][2]
    served = client.get(f"/api/images/{ct['id']}/file")
    assert served.headers["content-type"] == "image/png"
    assert Image.open(BytesIO(served.content)).size == (ct["width"], ct["height"]) == (128, 128)


def test_converted_name_is_checked_for_duplicates(client):
    project_id = client.post("/api/projects", json={"name": "Dup", "classes": ["thing"]}).json()["id"]
    png = ("files", ("a.png", encode(Image.new("RGB", (8, 8)), "PNG"), "image/png"))
    tif = ("files", ("a.tif", encode(Image.new("RGB", (8, 8)), "TIFF"), "image/tiff"))

    body = client.post(f"/api/projects/{project_id}/images", files=[png, tif]).json()

    assert [u["file_name"] for u in body["uploaded"]] == ["a.png"]
    assert body["skipped"] == [{"file_name": "a.tif", "reason": "would be stored as a.png, which exists"}]
