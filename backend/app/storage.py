"""Image files on disk. The database keeps facts about each image; this module keeps the pixels.

Users may upload images from any domain: phone photos, street scenes, product shots,
scanned documents, microscope TIFFs, X-ray and CT scans (DICOM). Browsers can only
show a few formats, and only 8 bits per channel. So each upload is checked once and,
if needed, converted to a file that the browser can show and the model can read.
Box coordinates always refer to the stored file, so what the user sees, what the
model sees and what is exported are the same pixels.
"""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app import db

DICOM_SUFFIXES = {".dcm", ".dicom"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".webp", ".gif",
                    ".tif", ".tiff"} | DICOM_SUFFIXES

# Formats every browser shows, and the file suffix we store each one with.
BROWSER_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "GIF": ".gif"}
# Pixel modes with at most 8 bits per channel: browsers show them as they are.
BROWSER_MODES = {"1", "L", "LA", "P", "RGB", "RGBA"}
# Very large scans (satellite, slide scanners) are scaled down to this longest side.
MAX_SIDE = 10_000
Image.MAX_IMAGE_PIXELS = 400_000_000   # allow big scans in; they are scaled down below
EXIF_ORIENTATION = 0x0112


@dataclass
class PreparedImage:
    data: bytes
    width: int
    height: int
    format: str                    # format of the stored file, e.g. "PNG"
    notes: list[str] = field(default_factory=list)   # what was changed, shown to the user


def images_dir() -> Path:
    path = db.DATA_DIR / "images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_path(image_id: int, file_name: str) -> Path:
    """Files are saved as <id><suffix>, e.g. 7.jpg, so two uploads never overwrite each other."""
    return images_dir() / f"{image_id}{Path(file_name).suffix.lower()}"


def stored_name(file_name: str, prepared: PreparedImage) -> str:
    """The name to keep for an upload: unchanged, unless the file type changed
    ("scan.tif" stored as PNG becomes "scan.png", so the name tells the truth)."""
    suffix = Path(file_name).suffix.lower()
    if suffix == BROWSER_FORMATS[prepared.format] or (prepared.format == "JPEG" and suffix == ".jpeg"):
        return file_name
    # Also renames rare JPEG suffixes (.jfif, .jpe) to .jpg, which every browser knows.
    return Path(file_name).stem + BROWSER_FORMATS[prepared.format]


def prepare_image(data: bytes, file_name: str = "") -> PreparedImage:
    """Check that the bytes are an image, and convert them if the browser could not show them.

    Raises ValueError with a reason the user can read if the file cannot be used.
    """
    notes = []
    if Path(file_name).suffix.lower() in DICOM_SUFFIXES or data[128:132] == b"DICM":
        image, source_format = read_dicom(data, notes), "DICOM"
    else:
        try:
            image = Image.open(BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("not a valid image") from exc
        source_format = image.format or "unknown"
        frames = getattr(image, "n_frames", 1)
        if frames > 1:   # multi-page TIFF, animated GIF: the first page is labelled
            image.seek(0)
            image = image.copy()
            notes.append(f"first of {frames} pages used")

    changed = bool(notes)
    if source_format != "DICOM" and image.getexif().get(EXIF_ORIENTATION, 1) != 1:
        # Phone photos are often stored sideways with an EXIF tag saying "rotate me".
        # Browsers obey the tag, but models and our box coordinates see the raw pixels.
        image = ImageOps.exif_transpose(image)
        changed = True
        notes.append("rotated upright")
    if image.mode not in BROWSER_MODES:
        old_mode = image.mode
        image = to_8bit(image)
        changed = True
        notes.append(f"{describe_mode(old_mode)} converted to 8-bit")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        changed = True
        notes.append(f"scaled down to {image.width} x {image.height}")
    if source_format not in BROWSER_FORMATS:
        changed = True
        notes.append(f"{source_format} saved as PNG")

    if not changed:
        return PreparedImage(data, image.width, image.height, source_format)

    # Keep JPEG for photos (small files); everything else becomes lossless PNG.
    out_format = "JPEG" if source_format == "JPEG" and image.mode in {"L", "RGB"} else "PNG"
    buffer = BytesIO()
    image.save(buffer, format=out_format, **({"quality": 95} if out_format == "JPEG" else {}))
    return PreparedImage(buffer.getvalue(), image.width, image.height, out_format, notes)


def describe_mode(mode: str) -> str:
    return {"I;16": "16-bit", "I;16B": "16-bit", "I;16L": "16-bit", "I;16N": "16-bit",
            "I": "32-bit", "F": "floating-point", "CMYK": "CMYK"}.get(mode, mode)


def to_8bit(image: Image.Image) -> Image.Image:
    """Turn any pixel mode into one a browser can show."""
    if image.mode in {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        # Scientific and medical images often use a small part of a 16-bit range.
        # A plain division by 256 would make them almost black, so stretch the
        # contrast between the darkest and brightest 0.5% of pixels instead.
        return Image.fromarray(stretch(np.asarray(image, dtype=np.float32)), mode="L")
    if image.mode in {"RGBa", "RGBX", "La", "PA"}:
        return image.convert("RGBA")
    return image.convert("RGB")   # CMYK, YCbCr, LAB, HSV


def stretch(values: np.ndarray, low_percent: float = 0.5, high_percent: float = 99.5) -> np.ndarray:
    """Map values to 0..255, with the given percentiles becoming black and white."""
    low, high = np.percentile(values, [low_percent, high_percent])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return (np.clip((values - low) / (high - low), 0, 1) * 255).round().astype(np.uint8)


def read_dicom(data: bytes, notes: list[str]) -> Image.Image:
    """Read a DICOM scan (X-ray, CT, MRI, ultrasound) as an 8-bit image."""
    import pydicom   # only needed for DICOM uploads
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    try:
        ds = pydicom.dcmread(BytesIO(data))
        pixels = ds.pixel_array
    except Exception as exc:
        raise ValueError("DICOM file could not be read (compressed DICOM is not supported)") from exc

    samples = int(ds.get("SamplesPerPixel", 1))
    if (samples == 1 and pixels.ndim == 3) or (samples == 3 and pixels.ndim == 4):
        notes.append(f"first of {pixels.shape[0]} frames used")
        pixels = pixels[0]
    if samples == 3:
        return Image.fromarray(stretch(pixels.astype(np.float32), 0, 100), mode="RGB")

    # Raw values to real units (e.g. Hounsfield units for CT), then the viewing
    # window stored in the file, the one a radiologist would see first.
    values = apply_modality_lut(pixels, ds).astype(np.float32)
    has_window = "WindowCenter" in ds or "VOILUTSequence" in ds
    if has_window:
        values = apply_voi_lut(values, ds).astype(np.float32)
    gray = stretch(values, 0, 100) if has_window else stretch(values)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":   # here low values mean white
        gray = 255 - gray
    return Image.fromarray(gray, mode="L")
