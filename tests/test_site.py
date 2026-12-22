from datetime import date, timedelta

import numpy as np

from pixel_patrol.analysis import site
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.pipeline import parse_period

H = W = 80


def _s1(n, add_object=False, seed=0):
    rng = np.random.default_rng(seed)
    dates = [date(2022, 2, 1) + timedelta(days=4 * i) for i in range(n)]
    db = -15 + rng.normal(0, 2.5, (n, H, W))     # speckled field
    db[:, 10:14, 10:14] = 5.0                     # fixed building
    if add_object:
        db[:, 40:48, 40:50] += 8.0                # 0.8 ha of new equipment
    vv = 10 ** (db / 10)
    return ImageStack(np.stack([vv, vv / 5], -1).astype(np.float32), dates, ["VV", "VH"],
                      np.arange(W) * 10.0, -np.arange(H) * 10.0, None)


def test_parse_period():
    assert (parse_period("2020-02").start, parse_period("2020-02").end) == (date(2020, 2, 1), date(2020, 2, 29))
    assert parse_period("2021").end == date(2021, 12, 31)


def test_change_cluster_found_above_noise():
    p = site.SiteParams()
    a, b = _s1(8, seed=1), _s1(8, add_object=True, seed=2)
    noise = site.noise_floor_ha(a, p)
    cl = site.change_clusters(site.backscatter_change(a, b, p), lambda r, c: (0.0, 0.0), p, top=10**6)
    big = [c for c in cl if c["area_ha"] > max(noise, p.min_significant_ha)]
    assert len(big) == 1 and big[0]["change"] == "brighter"
    assert 40 <= big[0]["row"] <= 48 and 40 <= big[0]["col"] <= 50
    static = site.static_mask([a, b], p)
    assert static[12, 12] and not static[44, 45]
