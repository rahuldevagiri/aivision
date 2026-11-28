"""Tests for the scripts that turn other-domain datasets into COCO evaluation subsets."""
from bccd_to_coco import build_coco, read_voc
from coco_subset import build_subset, choose_images

VOC = """<annotation>
  <size><width>640</width><height>480</height><depth>3</depth></size>
  <object><name>RBC</name><bndbox><xmin>11</xmin><ymin>21</ymin><xmax>60</xmax><ymax>70</ymax></bndbox></object>
  <object><name>WBC</name><bndbox><xmin>300</xmin><ymin>200</ymin><xmax>250</xmax><ymax>260</ymax></bndbox></object>
  <object><name>Platelets</name><bndbox><xmin>600</xmin><ymin>400</ymin><xmax>700</xmax><ymax>500</ymax></bndbox></object>
  <object><name>Platelets</name><bndbox><xmin>700</xmin><ymin>5</ymin><xmax>800</xmax><ymax>9</ymax></bndbox></object>
  <object><name>RBC</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>9</ymax></bndbox></object>
</annotation>"""


def test_voc_boxes_become_coco_boxes():
    width, height, boxes = read_voc(VOC)
    assert (width, height) == (640, 480)
    assert boxes[0] == ("RBC", [10, 20, 50, 50])          # VOC counts from 1, COCO from 0
    assert boxes[1] == ("WBC", [249, 199, 51, 61])        # swapped corners are repaired
    assert boxes[2] == ("Platelets", [599, 399, 41, 81])  # clipped to the image
    assert boxes[3] == ("RBC", [4, 4, 1, 5])               # xmin == xmax is one pixel wide in VOC
    assert len(boxes) == 4                                 # the box fully outside the image is skipped


def test_bccd_coco_file():
    coco = build_coco([("a.jpg", 640, 480, read_voc(VOC)[2])])
    assert [c["name"] for c in coco["categories"]] == ["RBC", "WBC", "Platelets"]
    assert [a["category_id"] for a in coco["annotations"]] == [1, 2, 3, 1]
    assert coco["annotations"][0]["area"] == 2500


def fake_coco():
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 10, "height": 10, "coco_url": "x"} for i in range(1, 11)]
    annotations = [{"id": i, "image_id": i, "category_id": 1, "bbox": [0, 0, 5, 5], "area": 25, "iscrowd": 0}
                   for i in range(1, 9)]
    annotations.append({"id": 99, "image_id": 1, "category_id": 1, "bbox": [0, 0, 9, 9], "area": 81, "iscrowd": 1})
    annotations.append({"id": 100, "image_id": 9, "category_id": 1, "bbox": [0, 0, 9, 9], "area": 81, "iscrowd": 1})
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person", "x": 0}]}


def test_subset_is_repeatable_and_skips_images_without_boxes():
    coco = fake_coco()
    first, second = choose_images(coco, 5, seed=3), choose_images(coco, 5, seed=3)
    assert first == second
    assert all(img["id"] <= 8 for img in first)   # image 9 has only a crowd box, image 10 none


def test_subset_drops_crowd_boxes_and_extra_fields():
    coco = fake_coco()
    subset = build_subset(coco, [img for img in coco["images"] if img["id"] in (1, 2)])
    assert [a["id"] for a in subset["annotations"]] == [1, 2]
    assert set(subset["images"][0]) == {"id", "file_name", "width", "height"}
    assert subset["categories"] == [{"id": 1, "name": "person"}]
