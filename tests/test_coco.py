import numpy as np
from PIL import Image

from arcim.coco import Coco, cutout, polygon_mask, select


def fake_coco(tmp_path):
    import json
    d = {"categories": [{"id": 1, "name": "cow"}],
         "images": [{"id": 10, "width": 100, "height": 80, "file_name": "a.jpg"},
                    {"id": 11, "width": 100, "height": 80, "file_name": "b.jpg"}],
         "annotations": [
             {"id": 1, "image_id": 10, "category_id": 1, "iscrowd": 0, "area": 400.0, "bbox": [10, 10, 20, 20],
              "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]]},
             {"id": 2, "image_id": 10, "category_id": 1, "iscrowd": 0, "area": 900.0, "bbox": [40, 10, 30, 30],
              "segmentation": [[40, 10, 70, 10, 70, 40, 40, 40]]},
             {"id": 3, "image_id": 11, "category_id": 1, "iscrowd": 0, "area": 1000.0, "bbox": [0, 0, 40, 25],
              "segmentation": [[0, 0, 40, 0, 40, 25, 0, 25]]},  # touches the border
             {"id": 4, "image_id": 11, "category_id": 1, "iscrowd": 1, "area": 2000.0, "bbox": [5, 5, 50, 50],
              "segmentation": {"counts": [], "size": [80, 100]}},
         ]}
    p = tmp_path / "ann.json"
    p.write_text(json.dumps(d))
    return Coco(p)


def test_polygon_mask_area():
    m = polygon_mask([[10, 10, 30, 10, 30, 30, 10, 30]], 80, 100)
    assert m.shape == (80, 100)
    assert abs(m.sum() - 441) <= 41  # 20x20 square, rasterization includes the edges


def test_select_filters_and_orders(tmp_path):
    c = fake_coco(tmp_path)
    got = select(c, "cow", 5, min_area=100)
    assert [a["id"] for a in got] == [2]  # one per image, largest first; border and crowd dropped
    got = select(c, "cow", 5, min_area=100, one_per_image=False)
    assert [a["id"] for a in got] == [2, 1]


def test_cutout_alpha_matches_mask():
    img = Image.new("RGB", (100, 80), (200, 10, 10))
    m = polygon_mask([[10, 10, 30, 10, 30, 30, 10, 30]], 80, 100)
    c = cutout(img, m, [10, 10, 20, 20])
    a = np.asarray(c)
    assert c.mode == "RGBA" and c.size == (20, 20)
    assert (a[..., 3] == 255).all() and (a[..., 0] == 200).all()
