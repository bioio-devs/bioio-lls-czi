#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np

from bioio_lls_czi import calibration as C


def test_estimate_offset_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(0)
    nz, shift = 60, 37
    texture = rng.normal(0, 40, (nz + 20, 64, 600))
    texture = C.ndi.gaussian_filter(texture, (0.8, 1.5, 1.5))
    A = (100 + np.abs(texture[:nz]) * 8).astype(np.uint16)
    B = (100 + np.abs(texture[shift : shift + nz]) * 8).astype(np.uint16)

    e = C.estimate_offset(lambda zs: A[list(zs)], lambda zs: B[list(zs)], nz, 40.0)
    assert e["s"] == shift
    assert abs(e["s_sub"] - shift) < 0.5
    assert e["contrast"] >= C.MIN_CONTRAST
    assert not e["edge"]


def test_offset_rules() -> None:
    good = [dict(junction=0, s_sub=234.6, contrast=0.05, edge=False)] * 3
    bad = [dict(junction=1, s_sub=200.0, contrast=0.01, edge=False)] * 3
    offsets, why = C.decide_offsets(good + bad, [237.5, 237.5])
    assert offsets == [235, 235]
    assert "median of 3 estimates" in why[0]
    assert "median of all 3" in why[1]
    assert C.decide_offsets(bad, [237.5, 237.5])[0] == [238, 238]


def test_shading_rules() -> None:
    agree = [dict(ratio=0.99, frac=0.06)] * 3
    assert C.decide_shading(agree)[0] == 0.99
    assert C.decide_shading([dict(ratio=0.99, frac=0.01)] * 3)[0] == 1.0
    disagree = [
        dict(ratio=0.90, frac=0.06),
        dict(ratio=1.0, frac=0.06),
        dict(ratio=1.1, frac=0.06),
    ]
    assert C.decide_shading(disagree)[0] == 1.0
