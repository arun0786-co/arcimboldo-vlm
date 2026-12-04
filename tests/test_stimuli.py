import numpy as np
from PIL import Image

from arcim import stimuli as S


def ellipse(size=S.SIZE):
    yy, xx = np.mgrid[:size, :size]
    return ((yy - 224) / 120.0) ** 2 + ((xx - 224) / 180.0) ** 2 <= 1


def red_square():
    a = np.zeros((20, 20, 4), np.uint8)
    a[..., 0] = 255
    a[..., 3] = 255
    return Image.fromarray(a, "RGBA")


def test_normalize_mask_fits_and_centers():
    m = np.zeros((100, 300), bool)
    m[20:60, 50:250] = True
    out = S.normalize_mask(m)
    ys, xs = np.nonzero(out)
    assert out.shape == (448, 448)
    assert abs((xs.max() - xs.min() + 1) - 0.8 * 448) <= 2
    assert abs((xs.max() + xs.min()) / 2 - 223.5) <= 1.5


def test_disk_area():
    assert abs(S.disk_mask(30000).sum() - 30000) / 30000 < 0.01


def test_cells_partition_mask():
    m = ellipse()
    for n in (4, 16, 64):
        cent, area = S.cells(m, n, seed=1)
        assert cent.shape == (n, 2)
        assert area.sum() == m.sum()
        assert (area > 0).all()
        assert m[cent[:, 0].round().astype(int), cent[:, 1].round().astype(int)].mean() > 0.9


def test_pack_clipped_to_mask_and_mostly_covered():
    m = ellipse()
    img = np.asarray(S.pack(m, [red_square()], 16, seed=0))
    red = (img[..., 0] > 200) & (img[..., 1] < 60)
    assert not red[~m].any()  # nothing outside the silhouette
    assert red[m].mean() > 0.9  # few gaps inside


def test_pack_deterministic():
    m = ellipse()
    a = np.asarray(S.pack(m, [red_square()], 16, seed=3))
    b = np.asarray(S.pack(m, [red_square()], 16, seed=3))
    assert (a == b).all()


def test_layout_shared_between_conditions():
    a, b = S.layout(16, 5, 7), S.layout(16, 5, 7)
    assert all((a[k] == b[k]).all() for k in a)


def test_solid_and_downsample():
    m = ellipse()
    img = S.solid(m, (10, 20, 30))
    assert S.mean_color(img, m) == (10, 20, 30)
    assert S.downsample(img, 32).size == (32, 32)
