import pytest
from PIL import Image

import sh17_to_coco as s


def test_yolo_box_becomes_pixel_box_and_unknown_classes_are_dropped(tmp_path):
    label = tmp_path / "a.txt"
    # helmet (id 10) centred at (0.5, 0.25), 0.2 wide, 0.1 tall; ear (id 1) is not kept
    label.write_text("10 0.5 0.25 0.2 0.1\n1 0.1 0.1 0.05 0.05\n")

    boxes = s.read_yolo(label, width=1000, height=800)

    assert boxes == [{"class_name": "helmet", "x": 400.0, "y": 160.0, "w": 200.0, "h": 80.0}]


def test_boxes_are_clipped_to_the_image(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.05 0.5 0.2 0.2\n")   # person sticking out of the left edge

    box = s.read_yolo(label, width=100, height=100)[0]

    assert box["x"] == 0.0
    assert box["w"] == pytest.approx(15.0)   # floats: 0.15 * 100 is 15.000000000000002


def test_rare_classes_are_chosen_first():
    common = [{"file_name": f"c{i}.jpg", "boxes": [{"class_name": "person"}]} for i in range(10)]
    rare = [{"file_name": "r.jpg", "boxes": [{"class_name": "helmet"}]}]

    chosen = s.choose_images(common + rare, n=3, seed=0)

    assert "r.jpg" in [c["file_name"] for c in chosen]
    assert len(chosen) == 3


def test_resize_keeps_aspect_ratio(tmp_path):
    src = tmp_path / "big.png"
    Image.new("RGB", (4000, 2000)).save(src)

    scale, width, height = s.resize_and_save(src, tmp_path / "out" / "big.jpg", max_side=1000)

    assert (scale, width, height) == (0.25, 1000, 500)
    assert Image.open(tmp_path / "out" / "big.jpg").size == (1000, 500)


def test_coco_structure():
    records = [{"file_name": "a.jpg", "width": 100, "height": 50,
                "boxes": [{"class_name": "head", "x": 1, "y": 2, "w": 3, "h": 4}]}]

    coco = s.build_coco(records)

    assert coco["images"] == [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 50}]
    assert coco["annotations"][0]["bbox"] == [1, 2, 3, 4]
    assert coco["annotations"][0]["category_id"] == 2   # "head" is second in KEEP
    assert [c["name"] for c in coco["categories"]] == s.KEEP
