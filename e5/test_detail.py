"""Contraste local de luminancia: conservar fondo, color y rango."""

import numpy as np
import render_final


def test_detail_boundaries():
    image = np.full((32, 32, 3), (90, 110, 130), dtype=np.uint8)
    image[:, 16:] += 60
    mask = np.ones((32, 32), dtype=np.float32)
    mask[:10] = 0
    assert hasattr(render_final, "detail_luma")
    result = render_final.detail_luma(image, mask)
    delta = result.astype(int) - image
    assert not delta[:10].any()
    assert not delta[:, :5].any()
    assert delta[20, 16, 0] > 0 > delta[20, 15, 0]
    assert np.abs(delta).max() <= 5
    assert np.all(delta == delta[:, :, :1])
