"""Export a project's labels in three standard formats, packed in one zip with the images.

COCO        one annotations.json for all images.
            Box = [x, y, width, height] in pixels, from the top-left corner. Class ids start at 1.
YOLO        one .txt file per image, one line per box: "class cx cy w h".
            Centre and size are divided by the image size, so all values are 0..1. Class ids start at 0.
Pascal VOC  one .xml file per image.
            Box = xmin ymin xmax ymax as whole pixels, counted from 1 as in the original VOC tools.

The three formats describe the same boxes in different ways; tests/test_export.py
converts each one back to pixels and checks that nothing moved.
"""
import json
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FORMATS = ("coco", "yolo", "voc")


def unique_names(images: list[dict]) -> dict[int, str]:
    """Image id -> file name to use inside the export.

    Label files are named after the image without its suffix, so "a.jpg" and "a.png"
    would both need "a.txt". The second one gets its id in front: "12_a.png".
    """
    used, names = set(), {}
    for image in images:
        name = image["file_name"]
        if Path(name).stem.lower() in used:
            name = f"{image['id']}_{name}"
        used.add(Path(name).stem.lower())
        names[image["id"]] = name
    return names


def clamp_box(a: dict, image: dict) -> tuple[float, float, float, float]:
    """Box corners kept inside the image. The API allows 1 px of slack; exports must not."""
    x1 = min(max(a["x"], 0), image["width"])
    y1 = min(max(a["y"], 0), image["height"])
    x2 = min(max(a["x"] + a["w"], 0), image["width"])
    y2 = min(max(a["y"] + a["h"], 0), image["height"])
    return x1, y1, x2, y2


# ---------- COCO ----------

def build_coco(project: dict, images: list[dict], annotations: dict[int, list[dict]],
               names: dict[int, str]) -> dict:
    category_id = {name: i + 1 for i, name in enumerate(project["classes"])}
    coco = {
        "info": {
            "description": f"AnnotateAI export of project '{project['name']}'",
            "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "images": [],
        "annotations": [],
        "categories": [{"id": category_id[c], "name": c, "supercategory": "none"}
                       for c in project["classes"]],
    }
    for image in images:
        coco["images"].append({"id": image["id"], "file_name": names[image["id"]],
                               "width": image["width"], "height": image["height"]})
        for a in annotations[image["id"]]:
            x1, y1, x2, y2 = clamp_box(a, image)
            w, h = x2 - x1, y2 - y1
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1,
                "image_id": image["id"],
                "category_id": category_id[a["class_name"]],
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": 0,
                # COCO wants polygons as one flat list per shape: [x1, y1, x2, y2, ...]
                "segmentation": [[v for point in a["polygon"] for v in point]] if a.get("polygon") else [],
            })
    return coco


# ---------- YOLO ----------

def yolo_lines(image: dict, annotations: list[dict], classes: list[str]) -> str:
    lines = []
    for a in annotations:
        x1, y1, x2, y2 = clamp_box(a, image)
        cx = (x1 + x2) / 2 / image["width"]
        cy = (y1 + y2) / 2 / image["height"]
        w = (x2 - x1) / image["width"]
        h = (y2 - y1) / image["height"]
        lines.append(f"{classes.index(a['class_name'])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def yolo_data_yaml(classes: list[str]) -> str:
    # json.dumps quotes each name, which is also valid YAML, so odd names stay safe.
    names = ", ".join(json.dumps(c) for c in classes)
    return (
        "# Dataset description for YOLO-style training tools.\n"
        "path: .\n"
        "train: images\n"
        "val: images\n"
        f"nc: {len(classes)}\n"
        f"names: [{names}]\n"
    )


# ---------- Pascal VOC ----------

def voc_xml(image: dict, file_name: str, annotations: list[dict]) -> str:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "JPEGImages"
    ET.SubElement(root, "filename").text = file_name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(image["width"])
    ET.SubElement(size, "height").text = str(image["height"])
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"

    for a in annotations:
        x1, y1, x2, y2 = clamp_box(a, image)
        # VOC counts pixels from 1 and includes both end pixels:
        # a box covering pixels 0..9 (0-based) is written as xmin=1, xmax=10.
        xmin, ymin = round(x1) + 1, round(y1) + 1
        xmax, ymax = max(round(x2), xmin), max(round(y2), ymin)
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = a["class_name"]
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        for tag, value in (("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)):
            ET.SubElement(box, tag).text = str(value)

    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


# ---------- the zip file ----------

def readme(project: dict, images: list[dict], annotations: dict[int, list[dict]], fmt: str) -> str:
    counts = {c: 0 for c in project["classes"]}
    for boxes in annotations.values():
        for a in boxes:
            counts[a["class_name"]] += 1
    lines = [
        f"AnnotateAI export: project '{project['name']}', format {fmt.upper()}",
        f"Created: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Images: {len(images)}",
        f"Boxes: {sum(counts.values())}",
        "",
        "Boxes per class:",
        *[f"  {c}: {n}" for c, n in counts.items()],
        "",
        "Image licences are those of the original images. Check them before sharing.",
    ]
    return "\n".join(lines) + "\n"


def write_zip(out_path: Path, project: dict, images: list[dict], annotations: dict[int, list[dict]],
              fmt: str, image_file) -> None:
    """Write the export to out_path. image_file(image) returns the path of the stored image."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    names = unique_names(images)
    classes = project["classes"]
    image_folder = "JPEGImages" if fmt == "voc" else "images"

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme(project, images, annotations, fmt))
        for image in images:
            # Images are already compressed (JPEG, PNG); squeezing them again only costs time.
            z.write(image_file(image), f"{image_folder}/{names[image['id']]}",
                    compress_type=zipfile.ZIP_STORED)

        if fmt == "coco":
            coco = build_coco(project, images, annotations, names)
            z.writestr("annotations.json", json.dumps(coco, indent=2))
        elif fmt == "yolo":
            z.writestr("classes.txt", "\n".join(classes) + "\n")
            z.writestr("data.yaml", yolo_data_yaml(classes))
            for image in images:
                stem = Path(names[image["id"]]).stem
                z.writestr(f"labels/{stem}.txt", yolo_lines(image, annotations[image["id"]], classes))
        else:
            z.writestr("labels.txt", "\n".join(classes) + "\n")
            stems = [Path(names[image["id"]]).stem for image in images]
            z.writestr("ImageSets/Main/default.txt", "\n".join(stems) + "\n")
            for image, stem in zip(images, stems):
                z.writestr(f"Annotations/{stem}.xml",
                           voc_xml(image, names[image["id"]], annotations[image["id"]]))
