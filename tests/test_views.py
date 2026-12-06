from PIL import Image

from arcim import build
from arcim import openended as O
from arcim import views as W


def test_regions_and_tokens():
    s = 448
    assert W.expected_tokens("native", s, 256, 32) == 256
    assert W.expected_tokens("tile2", s, 256, 32) == 4 * 64
    assert W.expected_tokens("tileov", s, 256, 32) == 4 * 64
    assert W.expected_tokens("thumb", s, 256, 32) == 49
    assert W.expected_tokens("tile2g", s, 256, 32) == 5 * 49
    assert W.expected_tokens("crop", s, 256, 32) == 256
    ov = W.regions("tileov", s, 256)
    assert ov[0][0] == (0, 0, 336, 336) and ov[3][0] == (112, 112, 448, 448)
    g = W.regions("tile2g", s, 256)
    assert g[0][0] == (0, 0, s, s) and len(g) == 5


def test_images_sizes():
    img = Image.new("RGB", (448, 448), "white")
    ims = W.images(img, "tile2g", 1024, 28)
    assert len(ims) == 5 and all(im.size[0] % 28 == 0 for im in ims)
    assert all(w * h <= 204 for w, h in ((im.size[0] // 28, im.size[1] // 28) for im in ims))


def test_asset_role_keeps_first_silhouettes():
    roles = [build.asset_role(i, True, 5, 4) for i in range(12)]
    assert roles[:5] == [("silhouette", i) for i in range(5)]
    assert roles[5:9] == [("part", None)] * 4
    assert roles[9:] == [("silhouette", 5), ("silhouette", 6), ("silhouette", 7)]
    assert build.asset_role(0, False, 5, 4) == ("part", None)


def test_open_classify():
    c = O.classify("A cow made of bananas.", "cow", "arranged", "banana")
    assert c == {"whole": 1, "part": 1, "other": 0, "animal": 1}
    c = O.classify("Sliced carrots", "cow", "arranged", "carrot")
    assert c["whole"] == 0 and c["part"] == 1 and c["animal"] == 0
    c = O.classify("Two horses grazing", "cow", "conflict", "horse")
    assert c["whole"] == 0 and c["part"] == 1 and c["other"] == 0
    c = O.classify("A gray silhouette of a puppy", "dog", "solid", "")
    assert c["whole"] == 1 and c["part"] is None
    c = O.classify("an animal shape", "cat", "arranged", "apple")
    assert c == {"whole": 0, "part": 0, "other": 0, "animal": 1}
    c = O.classify("a scattered pattern", "cat", "scrambled", "apple")
    assert c["animal"] == 0 and c["part"] == 0
    assert O.classify("a duck", "bird", "solid", "")["whole"] == 1
    assert O.classify("the catalog", "cat", "solid", "")["whole"] == 0
