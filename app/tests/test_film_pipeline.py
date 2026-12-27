"""Exercise the film handoff and complete serialized processing chain."""
import numpy as np
from PIL import Image

from qingying.engine import load_document, render_with_alpha, export_document, srgb_to_linear
from qingying.recipe import save_recipe, load_recipe
from qingying import film


def test_film_receives_linear_pixels_after_exposure(monkeypatch, tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (8, 9), (100, 80, 60)).save(path)
    doc = load_document(path)
    observed = []

    def fake_film(linear, params):
        observed.append(linear.copy())
        return np.full_like(linear, .25)

    monkeypatch.setattr(film, "apply_film", fake_film)
    rgb, _ = render_with_alpha(doc, {"film_enabled": True, "exposure": 1})
    np.testing.assert_allclose(observed[0], doc.rgb * 2, atol=1e-7)
    np.testing.assert_allclose(rgb, .25, atol=1e-7)


def test_real_film_filter_recipe_and_alpha_export(tmp_path):
    y, x = np.mgrid[:96, :128].astype(np.float32)
    rgb = np.stack((x/127, y/95, .15 + .7*x*y/(127*95)), axis=-1)
    alpha = np.broadcast_to(np.rint(x/127*255).astype(np.uint8), (96,128))
    rgba = np.concatenate((np.rint(rgb*255).astype(np.uint8), alpha[...,None]), axis=-1)
    source = tmp_path / "source.png"
    Image.fromarray(rgba).save(source)
    doc = load_document(source)
    params = {"film_enabled": True, "film_stock": "kodak_portra_400",
              "film_paper": "kodak_portra_endura", "film_grain": 0,
              "film_halation": 0, "film_amount": 65,
              "filter_style": "fresh_mint", "filter_amount": 30, "exposure": .2}
    result, result_alpha = render_with_alpha(doc, params)
    plain, _ = render_with_alpha(doc, {})
    assert np.isfinite(result).all()
    assert np.abs(result-plain).mean() > .005
    np.testing.assert_array_equal(result_alpha, doc.alpha)
    recipe_path = tmp_path / "film.json"
    save_recipe(recipe_path, doc, params)
    restored = load_recipe(recipe_path)
    again, _ = render_with_alpha(doc, restored["params"], portrait_state=restored["portrait_state"])
    np.testing.assert_array_equal(result, again)
    output = tmp_path / "rendered.png"
    export_document(doc, params, output)
    with Image.open(output) as decoded:
        assert decoded.info["icc_profile"]
        np.testing.assert_array_equal(np.asarray(decoded)[...,3], alpha)
        np.testing.assert_array_equal(np.asarray(decoded)[...,:3], np.rint(result*255).astype(np.uint8))
