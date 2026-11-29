"""Import a COCO dataset zip as a new project: images, labels and boxes in one step.

Accepts what this app's own COCO export writes (annotations.json + images/) and the
usual layouts of other tools: the annotation file may have another name or sit in a
subfolder (Roboflow writes train/_annotations.coco.json), and images are matched by
file name wherever they are in the zip.

The zip is read directly, never unpacked to disk, so a file name like "../../x" cannot
write anywhere. Every image goes through the same checks and conversion as an upload.
"""
import json
import zipfile
from pathlib import Path

from app import db, storage

MAX_FILES = 50_000
MAX_TOTAL_BYTES = 8 * 1024**3   # unpacked size; protects against zip bombs


class ImportError_(ValueError):
    """The zip cannot be imported; the message says why, for the user."""


def find_annotations(z: zipfile.ZipFile) -> dict:
    """The COCO annotation file: annotations.json if present, else any JSON with images and annotations."""
    names = [n for n in z.namelist() if n.lower().endswith(".json")]
    names.sort(key=lambda n: (Path(n).name != "annotations.json", len(n)))
    for name in names:
        try:
            data = json.loads(z.read(name))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("images"), list) and "categories" in data:
            return data
    raise ImportError_("No COCO annotation file found in the zip (a JSON file with images and categories)")


def label_names(coco: dict) -> dict[int, str]:
    """Category id -> label name, keeping every label of the dataset, also ones no box uses yet.
    Only a parent category is left out: Roboflow adds one (e.g. "objects") that no box uses
    and that the real categories name as their supercategory. Names are made unique, ignoring case."""
    used = {a.get("category_id") for a in coco.get("annotations", [])}
    parents = {c.get("supercategory") for c in coco["categories"]}
    categories = [c for c in coco["categories"] if c.get("id") in used or c.get("name") not in parents]         or coco["categories"]
    names, seen = {}, set()
    for c in sorted(categories, key=lambda c: c.get("id", 0)):
        name = str(c.get("name", "")).strip() or f"class {c.get('id')}"
        while name.lower() in seen:
            name += "_"
        seen.add(name.lower())
        names[c["id"]] = name
    return names


def polygon_from(segmentation, sx: float, sy: float) -> list[list[float]] | None:
    """COCO polygons are flat lists [x1, y1, x2, y2, ...]; keep the first one, as point pairs."""
    if isinstance(segmentation, list) and segmentation and isinstance(segmentation[0], list) \
            and len(segmentation[0]) >= 6:
        flat = segmentation[0]
        return [[flat[i] * sx, flat[i + 1] * sy] for i in range(0, len(flat) - 1, 2)]
    return None


def import_coco_zip(zip_path: Path, project_name: str) -> dict:
    try:
        z = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise ImportError_("Not a valid zip file") from exc
    with z:
        infos = z.infolist()
        if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
            raise ImportError_("The zip is too large to import")
        coco = find_annotations(z)
        names = label_names(coco)
        # Images may be anywhere in the zip: match them by file name.
        members = {}
        for info in infos:
            if not info.is_dir():
                members.setdefault(Path(info.filename).name.lower(), info.filename)

        boxes_of = {}
        for a in coco.get("annotations", []):
            boxes_of.setdefault(a.get("image_id"), []).append(a)
        labelled = bool(coco.get("annotations"))

        project_id = db.create_project(project_name, list(names.values()))
        used_names, skipped, n_images, n_boxes = set(), [], 0, 0
        for image in coco["images"]:
            source_name = Path(str(image.get("file_name", ""))).name
            member = members.get(source_name.lower())
            if member is None:
                skipped.append({"file_name": source_name, "reason": "image file missing from the zip"})
                continue
            if Path(source_name).suffix.lower() not in storage.ALLOWED_SUFFIXES:
                skipped.append({"file_name": source_name, "reason": "unsupported file type"})
                continue
            try:
                prepared = storage.prepare_image(z.read(member), source_name)
            except ValueError as exc:
                skipped.append({"file_name": source_name, "reason": str(exc)})
                continue
            file_name = storage.stored_name(source_name, prepared)
            if file_name.lower() in used_names:   # two images with one name in different folders
                file_name = f"{n_images + 1}_{file_name}"
            used_names.add(file_name.lower())

            image_id = db.add_image(project_id, file_name, prepared.width, prepared.height)
            storage.image_path(image_id, file_name).write_bytes(prepared.data)
            # Boxes refer to the size given in the file; the stored image may be smaller (huge scans).
            sx = prepared.width / image["width"] if image.get("width") else 1.0
            sy = prepared.height / image["height"] if image.get("height") else 1.0
            boxes = []
            for a in boxes_of.get(image.get("id"), []):
                if a.get("category_id") not in names or len(a.get("bbox", [])) != 4:
                    continue
                x, y, w, h = (float(v) for v in a["bbox"])
                x1, y1 = max(x * sx, 0), max(y * sy, 0)
                x2, y2 = min((x + w) * sx, prepared.width), min((y + h) * sy, prepared.height)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    boxes.append({"class_name": names[a["category_id"]], "x": x1, "y": y1, "w": x2 - x1,
                                  "h": y2 - y1, "polygon": polygon_from(a.get("segmentation"), sx, sy)})
            # A labelled dataset counts as reviewed; an unlabelled one waits to be labelled.
            db.replace_annotations(image_id, boxes, "done" if labelled else "new")
            n_images += 1
            n_boxes += len(boxes)

    if n_images == 0:
        db.delete_project(project_id)
        raise ImportError_("None of the images could be imported: " +
                           "; ".join(f"{s['file_name']} ({s['reason']})" for s in skipped[:5]))
    return {"project": db.get_project(project_id), "images": n_images, "boxes": n_boxes, "skipped": skipped}
