from arcim import vlm as V


def row(cls, cond, view, pred, sil=0, n=16, part_label=""):
    return {"cls": cls, "sil": sil, "cond": cond, "n": n, "view": view, "pred": pred, "part_label": part_label}


def test_whole_and_part():
    assert V.whole(row("cow", "arranged", "native", "cow")) == 1
    assert V.part(row("cow", "arranged", "native", "cow")) is None
    assert V.part(row("cow", "conflict", "native", "horse", part_label="horse")) == 1


def test_view_diff_paired():
    rows = [row("cow", "arranged", "native", "cow", sil=0), row("cow", "arranged", "tile2", "sheep", sil=0),
            row("cow", "arranged", "native", "dog", sil=1), row("cow", "arranged", "tile2", "cow", sil=1),
            row("cow", "arranged", "native", "cow", sil=2)]  # unpaired, left out
    d = V.view_diff(rows, "tile2", "arranged", [16])
    assert d["items"] == 2 and d["diff"] == 0.0


def test_cells_and_share():
    rows = [row("cow", "conflict", "native", "horse", part_label="horse"),
            row("cow", "conflict", "native", "cow", part_label="horse", sil=1)]
    c = V.cells(rows)[("native", "conflict", 16)]
    assert c["items"] == 2 and c["whole_acc"] == 0.5 and c["part_rate"] == 0.5
    assert V.pred_share(rows, "native") == {"horse": 0.5, "cow": 0.5}


def test_view_diff_averages_within_silhouette():
    rows = [row("cow", "arranged", "native", "cow", n=16), row("cow", "arranged", "tile2", "dog", n=16),
            row("cow", "arranged", "native", "cow", n=64), row("cow", "arranged", "tile2", "cow", n=64)]
    d = V.view_diff(rows, "tile2", "arranged", [16, 64])
    assert d["items"] == 1 and d["diff"] == -0.5


def test_excess_drop():
    rows = [row("cow", "solid", "native", "cow", n=0), row("cow", "solid", "tile2", "cow", n=0),
            row("cow", "arranged", "native", "cow", n=16), row("cow", "arranged", "tile2", "dog", n=16)]
    d = V.excess_drop(rows, "tile2", [16])
    assert d["items"] == 1 and d["diff"] == -1.0


def test_pair_diff():
    rows = [row("cow", "arranged", "native", "cow", n=256), row("cow", "arranged", "native", "dog", n=4),
            row("cow", "arranged", "tile2", "cow", n=4)]
    d = V.pair_diff(rows, "native", ("arranged", 256), ("arranged", 4))
    assert d["items"] == 1 and d["diff"] == 1.0
