import numpy as np
from PIL import Image

from arcim import metrics as M
from arcim import probe as P
from arcim.coco import ANIMALS, FOODS


def rec(cls, cond, scores, sil=0, n=16, part_kind="food", part_label="banana", r=224, model="clip-b32"):
    return {"model": model, "r": r, "cls": cls, "sil": sil, "cond": cond, "n": n, "part_kind": part_kind,
            "part_label": part_label, "part_side_px": 56.0, "scores": scores}


def onehot(label, k=15):
    s = np.zeros(k)
    s[(ANIMALS + FOODS).index(label)] = 1
    return s.tolist()


def test_score_whole_and_part():
    # whole is the 10-way animal argmax even when a food wins overall
    s = np.zeros(15)
    s[ANIMALS.index("cow")] = 1
    s[len(ANIMALS) + FOODS.index("banana")] = 2
    assert M.score(rec("cow", "arranged", s.tolist())) == (1, 1)
    assert M.score(rec("cow", "arranged", onehot("horse"))) == (0, 0)
    # conflict parts are scored 10-way against the part animal
    assert M.score(rec("cow", "conflict", onehot("horse"), part_kind="animal", part_label="horse")) == (0, 1)
    # no text scores (dino): no part report
    assert M.score(rec("cow", "arranged", np.eye(10)[ANIMALS.index("cow")].tolist())) == (1, None)


def test_sizes():
    g = {"resize": 224, "patch": 16}
    geo, eff = M.sizes(64.0, 448, g)
    assert geo == eff == 2.0
    geo, eff = M.sizes(64.0, 112, g)
    assert geo == 2.0 and eff == 1.0
    assert M.sizes(64.0, "tile2", g) == (4.0, 4.0)


def test_configural_paired():
    recs = [rec("cow", "arranged", onehot("cow"), sil=0), rec("cow", "scrambled", onehot("dog"), sil=0),
            rec("cow", "arranged", onehot("cow"), sil=1), rec("cow", "scrambled", onehot("cow"), sil=1)]
    (row,) = M.configural(recs)
    assert row["configural"] == 0.5 and row["items"] == 2


def test_aggregate_mixed_modes():
    recs = [rec("cow", "arranged", onehot("cow"), r=r) for r in (32, "tile2")]
    rows = M.aggregate(recs, P.GEOMETRY)
    assert {r["r"] for r in rows} == {32, "tile2"}
    assert all(r["whole_acc"] == 1.0 for r in rows)


def test_tiles_and_view():
    im = Image.new("RGB", (448, 448))
    t = P.tiles(im)
    assert len(t) == 4 and all(x.size == (224, 224) for x in t)
    assert P.view(im, 64)[0].size == (64, 64)


def test_centroid_leave_one_out():
    ref = np.eye(3)  # cow sil 0, cow sil 1, dog sil 0
    test = np.array([[1.0, 0, 0]])  # identical to its own reference
    s = P.centroid_scores(test, ref, ["cow", "cow", "dog"], [0, 1, 0], ["cow"], [0], classes=["cow", "dog"])
    assert s[0, 0] == 0.0  # own silhouette left out, so it only sees cow sil 1
    s = P.centroid_scores(test, ref, ["cow", "cow", "dog"], [0, 1, 0], ["cow"], [5], classes=["cow", "dog"])
    assert np.isclose(s[0, 0], 1 / np.sqrt(2))  # other silhouette: both cow refs in the centroid


def test_part_count_effect_paired():
    # two silhouettes: wrong at n=4, right at n=256 -> diff 1; the n=16 record is ignored
    recs = []
    for sil in (0, 1):
        recs.append(rec("cow", "arranged", onehot("horse"), sil=sil, n=4))
        recs.append(rec("cow", "arranged", onehot("cow"), sil=sil, n=256))
        recs.append(rec("cow", "arranged", onehot("horse"), sil=sil, n=16))
    (row,) = M.part_count_effect(recs)
    assert row["items"] == 2 and row["diff"] == 1.0
    assert row["lo"] == 1.0 and row["hi"] == 1.0
    # part report: horse is not the food label, so 0 at n=4; cow is not banana, so 0 at n=256
    assert row["part_rate_n4"] == 0.0 and row["part_rate_n256"] == 0.0
