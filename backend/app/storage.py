"""Image files on disk. The database keeps facts about each image; this module keeps the pixels."""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app import db

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXIF_ORIENTATION = 0x0112


def images_dir() -> Path:
    path = db.DATA_DIR / "images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_path(image_id: int, file_name: str) -> Path:
    """Files are saved as <id><suffix>, e.g. 7.jpg, so two uploads never overwrite each other."""
    return images_dir() / f"{image_id}{Path(file_name).suffix.lower()}"


def prepare_image(data: bytes) -> tuple[bytes, int, int]:
    """Check the bytes are a real image and return (bytes, width, height), rotated upright.

    Phone photos are often stored sideways with an EXIF tag saying "rotate me".
    Browsers obey the tag, but models and our box coordinates see the raw pixels.
    Rotating once here keeps what the user sees and what the model sees identical.
    """
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("not a valid image") from exc

    if image.getexif().get(EXIF_ORIENTATION, 1) == 1:
        return data, image.width, image.height

    image_format = image.format or "PNG"
    upright = ImageOps.exif_transpose(image)
    buffer = BytesIO()
    upright.save(buffer, format=image_format)
    return buffer.getvalue(), upright.width, upright.height
