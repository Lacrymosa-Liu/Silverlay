"""Automatic part filling. Only segmentation and hand models use fixtures."""
from __future__ import annotations

import hashlib
import cv2
import numpy as np
import pytest

from qingying import engine, hair_part as part, hand_masks, recipe, segmentation
from tests.test_hairline_auto import _scene


@pytest.fixture(autouse=True)
def _empty_cache():
    part.close()
    yield
    part.close()


def _photo(monkeypatch, *, mode="visible", tilt=0., width=621, span=.46, centers=(.5,)):
    _, _, faces, _ = _scene(monkeypatch, tilt=tilt, width=width, span=span, centers=centers)
    angle = np.deg2rad(tilt)
    h = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-h[1], h[0]])
    yy, xx = np.indices((width, width), np.float32)/(width-1)
    image = np.full((width, width, 3), .31, np.float32)
    sem = np.zeros((width, width, 6), np.uint8)
    sem[..., 0] = 255
    for cx in centers:
        u = np.float32(((xx-cx)*h[0]+(yy-.53)*h[1])/span)
        t = np.float32(((xx-cx)*v[0]+(yy-.53)*v[1])/span)
        face = (np.abs(u) < .48) & (t >= -.415) & (t < .6)
        hair = (np.abs(u) < .48) & (t < -.415) & (t >= -.94)
        if mode == "bald":
            face |= hair
            hair[:] = False
        sem[hair | face] = 0
        sem[..., 1][hair] = 255
        sem[..., 3][face] = 255
        image[face] = [.72, .52, .45]
        texture = .022*np.cos(t*215+u*14) + .018*np.sin(t*72+u*40)
        tint = [.12, .09, .085] if mode != "silver" else [.81, .80, .78]
        image[hair] = np.float32(tint)+texture[hair, None]
        axis = .043 + .19*(t+.51) + .011*np.sin(t*18.)
        warm = [.46, .325, .275]
        if mode == "reflection":
            warm = [.74, .78, .83]
        if mode == "silver":
            warm = [.91, .88, .84]
        band = np.exp(-.5*((u-axis)/.022)**2)
        if mode == "plain":
            band[:] = 0.
        if mode == "detached":
            band[t > -.636] = 0.
        if mode == "pin":
            pin = hair & (np.abs(u-axis) < .056)
            sem[pin] = 0
            sem[..., 5][pin] = 255
        image[hair] += band[hair, None]*(np.float32(warm)-image[hair])
    calls = []
    def segment(doc):
        calls.append(doc.width)
        if doc.width != width:
            return cv2.resize(sem, (doc.width, doc.height)), None
        return sem, None
    monkeypatch.setattr(segmentation, "_semantic", segment)
    monkeypatch.setattr(hand_masks, "detect", lambda _:[])
    doc = engine.Document("part.jpg", engine.srgb_to_linear(image),
                          source_hash=hashlib.sha256(image.tobytes()).hexdigest())
    return doc, image, faces, calls


def test_parameter_domain_and_noop_cost(monkeypatch):
    doc, rgb, (face,), calls = _photo(monkeypatch)
    assert part.apply(doc, rgb, face, 0) is rgb
    assert part.apply(doc, rgb, None, 100) is rgb
    assert part.inspect(doc, None)["status"] == "no_face"
    for invalid in (True, -1, 101, "2", None, np.nan, np.inf):
        with pytest.raises(ValueError):
            part.apply(doc, rgb, face, invalid)
    with pytest.raises(ValueError):
        part.apply(doc, rgb[..., 0], face, 100)
    assert not calls


@pytest.mark.parametrize("mode", ["bald", "silver", "pin", "reflection", "plain", "detached"])
def test_skin_silver_highlights_and_ornaments_do_not_qualify(monkeypatch, mode):
    doc, rgb, (face,), _ = _photo(monkeypatch, mode=mode)
    info = part.inspect(doc, face)
    assert info["status"] != "ok" and info["message"]
    assert part.apply(doc, rgb, face, 100) is rgb


@pytest.mark.parametrize("tilt", [-31., 0., 24.])
def test_real_donor_texture_monotone_strength_and_forehead_protection(monkeypatch, tilt):
    doc, rgb, (face,), calls = _photo(monkeypatch, tilt=tilt)
    original = rgb.copy()
    info = part.inspect(doc, face)
    assert info["status"] == "ok" and info["width_px"] > 3
    weak = part.apply(doc, rgb, face, 50)
    strong = part.apply(doc, rgb, face, 100)
    np.testing.assert_allclose(weak, (strong+rgb)*.5, atol=1e-6)
    difference = (rgb-strong).mean(2)
    assert difference.max() > .13
    assert difference.min() >= -.001
    assert np.quantile(difference, .98) < .001
    np.testing.assert_array_equal(strong[rgb[..., 0] > .7], rgb[rgb[..., 0] > .7])
    np.testing.assert_array_equal(strong[:18], rgb[:18])
    np.testing.assert_array_equal(strong[:, :17], rgb[:, :17])
    np.testing.assert_array_equal(rgb, original)
    assert len(calls) == 1
    assert np.all(np.isfinite(strong)) and strong.dtype == np.float32


def test_only_the_current_donors_supply_pixels(monkeypatch):
    doc, rgb, (face,), calls = _photo(monkeypatch)
    layer = part._plan(doc, face, ())
    frame = part._frame(face, doc.width, doc.height)
    box = part._bounds(layer, frame)
    weights = part._weights(layer, frame, box)
    y, x = np.unravel_index(weights.sum(2).argmax(), weights.shape[:2])
    y += box[1]
    x += box[0]
    shift = round(layer.shift*frame[2]/part._UNIT)
    donor = rgb.copy()
    for d in (-shift, shift):
        donor[y-1:y+2, x+d-2:x+d+3] = [.032, .019, .015]
    base = part.apply(doc, rgb, face, 100)
    changed = part.apply(doc, donor, face, 100)
    assert np.max(base[y, x]-changed[y, x]) > .035
    np.testing.assert_array_equal(rgb[y, x], donor[y, x])
    assert len(calls) == 1
    # A prior correction left the scalp dark. Borrowing lighter hair is forbidden.
    dark = rgb.copy()
    dark[y-1:y+2, x-1:x+2] = 0.
    np.testing.assert_array_equal(part.apply(doc, dark, face, 100)[y, x], dark[y, x])


def test_cached_detection_respects_neighbour_and_transparent_donor(monkeypatch):
    doc, rgb, (face,), calls = _photo(monkeypatch)
    assert part.inspect(doc, face)["status"] == "ok"
    region = part._plan(doc, face, ())
    frame = part._frame(face, doc.width, doc.height)
    x0, y0, x1, y1 = part._bounds(region, frame, donor=True)
    near = [{"bbox":[.4, .22, .19, .3]}]
    assert part.inspect(doc, face, near)["status"] == "overlap"
    assert part.apply(doc, rgb, face, 93, near) is rgb
    doc.alpha = np.ones(rgb.shape[:2], np.float32)
    doc.alpha[1, 0] = 0.
    assert part.inspect(doc, face)["status"] == "ok"
    doc.alpha[(y0+y1)//2, x0+6] = .55
    assert part.inspect(doc, face)["status"] == "alpha"
    assert part.apply(doc, rgb, face, 93) is rgb
    assert len(calls) == 1


def test_missing_model_recovers_and_hand_over_crown_wins(monkeypatch):
    doc, rgb, (face,), _ = _photo(monkeypatch)
    def absent(_):
        raise OSError
    monkeypatch.setattr(hand_masks, "detect", absent)
    assert part.inspect(doc, face)["status"] == "unavailable"
    assert part.apply(doc, rgb, face, 100) is rgb
    monkeypatch.setattr(hand_masks, "detect", lambda _: [np.array([[.45,.20], [.52,.34]])])
    assert part.inspect(doc, face)["status"] == "hand"
    assert part.apply(doc, rgb, face, 100) is rgb


def test_source_preview_and_cancel(monkeypatch):
    doc, rgb, (face,), calls = _photo(monkeypatch)
    small = engine.prepare_preview(doc, 311)
    pre, post = part.inspect(small, face), part.inspect(doc, face)
    assert pre["status"] == post["status"] == "ok"
    assert abs(pre["width_px"]*2-post["width_px"]) < .01
    assert len(calls) == 1
    snapshot = rgb.copy()
    def stop():
        stop.count += 1
        if stop.count >= 3:
            raise engine.RenderCancelled
    stop.count = 0
    with pytest.raises(engine.RenderCancelled):
        part.apply(doc, rgb, face, 100, (), stop)
    np.testing.assert_array_equal(rgb, snapshot)


def test_native_tiles_have_no_horizontal_join(monkeypatch):
    doc, rgb, (face,), _ = _photo(monkeypatch, width=1461, span=.50, tilt=18.)
    layer = part._plan(doc, face, ())
    frame = part._frame(face, doc.width, doc.height)
    x0, y0, x1, y1 = box = part._bounds(layer, frame)
    assert y1-y0 > 256
    base = rgb[y0:y1, x0:x1]
    field = part._weights(layer, frame, box)
    protection = part._guard(rgb, box, frame[2])
    offset = np.float32(frame[1][0]*(layer.shift*frame[2]/part._UNIT))
    reference = base.copy()
    for j, direction in enumerate((-1, 1)):
        donor = part._translate(rgb, box, offset*direction)
        diff = base-donor
        gate = part.smooth(cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)*60)
        reference -= diff*(field[..., j]*gate*protection*.84)[..., None]
    actual = part.apply(doc, rgb, face, 100)
    np.testing.assert_allclose(actual[y0:y1, x0:x1], reference, atol=2e-6)


def test_independent_people_recipe_and_surface_restore(monkeypatch, tmp_path):
    doc, _, (first, second), calls = _photo(monkeypatch, span=.33, centers=(.25, .75))
    state = {"face":first, "people":[{"face":second, "params":{"hair_part_fill":100}}]}
    base = engine.render(doc, {})
    after = engine.render(doc, {}, portrait_state=state)
    np.testing.assert_array_equal(base[:, :310], after[:, :310])
    delta = (base-after).mean(2)
    assert delta.max() > .13
    y, x = np.unravel_index(delta.argmax(), delta.shape)
    state["hair_restore"] = [{"target":"part", "strength":1., "radius":.011,
                             "points":[[x/(doc.width-1), y/(doc.height-1)]]}]
    path = tmp_path/"two.json"
    recipe.save_recipe(path, doc, {}, state)
    item = recipe.load_recipe(path)
    replay = engine.render(doc, item["params"], portrait_state=item["portrait_state"])
    np.testing.assert_array_equal(replay[y, x], base[y, x])
    assert np.max(np.abs(replay-base)) > .10
    assert len(calls) == 1


def test_short_crown_part_with_fringe_not_connected_to_forehead():
    """Two textured hair masses around a warm scalp ridge on the crown."""
    y,x=np.indices((part._H,part._W),np.float32)
    axis=228.+.0035*(y-88.)**2
    dx=x-axis
    hair=((y>38.+.0017*(x-part._CX)**2)&(y<300)&(abs(x-part._CX)<170))
    left_texture=3.0*np.sin(x*.48+y*.41)+2.2*np.cos(y*.65+x*.27)
    right_texture=3.8*np.sin(x*.43-y*.45)+1.8*np.cos(y*.55-x*.19)
    texture=np.where(dx<0,left_texture,right_texture)
    gray=27.+texture
    # Localized part; its lower endpoint is entirely inside the fringe.
    band=np.exp(-.5*(dx/8.5)**2)*np.exp(-.5*((y-93.)/17.)**2)*hair
    gray+=58.*band
    warm=3.+22.*band
    red=1.+9.*band
    sem=np.zeros((part._H,part._W,4),np.uint8)
    sem[...,3]=255
    sem[hair]=[255,0,0,0]
    ridge=part._ridge(gray,warm,sem)
    result=part._crown_path(gray,warm,red,sem,ridge)
    assert result is not None
    xx,yy=result
    assert np.max(abs(xx-axis[yy,xx]))<12
    assert yy.min()>40 and yy.max()<145



@pytest.mark.parametrize("mode", ["side-lit", "red-scalp"])
def test_part_validation_accepts_strong_ridge_with_asymmetric_light_or_red_tint(mode):
    yy,xx=np.indices((part._H,part._W),dtype=np.float32)
    y=np.arange(62,221,2,dtype=np.int32)
    center=325 if mode=="side-lit" else 232
    x=np.full_like(y,center)
    # A plausibly exposed strip with two dark, textured donor bands.
    band=np.exp(-.5*((xx-center)/8.)**2)
    left=24. if mode=="side-lit" else 37.
    right=79. if mode=="side-lit" else 48.
    hair=np.where(xx<center,left,right)+3.*np.sin(yy*.82)
    gray=np.float32(hair+band*(135.-hair))
    tint0,tint1=(3.,15.) if mode=="side-lit" else (6.,8.5)
    warm=np.float32(tint0+band*(tint1-tint0))
    red=np.float32(3.+band*8.)
    sem=np.zeros((part._H,part._W,4),np.uint8)
    sem[...,0]=255
    sem[223:,:,0]=0;sem[223:,:,1]=255
    assert part._validate(x,y,55.,gray,warm,red,sem)
    # Same geometry but a cool specular stripe, rather than scalp.
    neutral=np.float32(3.-band*4.)
    assert not part._validate(x,y,55.,gray,neutral,neutral,sem)


def test_amber_part_needs_corresponding_warm_forehead_and_dark_flanks():
    yy,xx=np.indices((part._H,part._W),dtype=np.float32)
    y=np.arange(50,221,2,dtype=np.int32);x=np.full_like(y,240)
    ridge=np.exp(-.5*((xx-240.)/8.)**2)
    gray=np.float32(50.+3.*np.sin(yy*.82)+ridge*74.)
    warm=np.float32(43.+ridge*27.)
    red=np.float32(29.+ridge*19.)
    sem=np.zeros((part._H,part._W,4),np.uint8);sem[...,0]=255
    sem[223:,:,0]=0;sem[223:,:,1]=255
    gray[223:]=170.;warm[223:]=88.;red[223:]=60.
    assert part._validate(x,y,65.,gray,warm,red,sem)
    # Same warm strip but a cooler nearby forehead: may be a dye/reflection.
    warm[223:]=40.;red[223:]=27.
    assert not part._validate(x,y,65.,gray,warm,red,sem)


def test_neutral_part_requires_crown_connection_and_two_different_hair_flows():
    yy,xx=np.indices((part._H,part._W),dtype=np.float32)
    y=np.arange(62,221,2,dtype=np.int32);x=np.full_like(y,240)
    ridge=np.exp(-.5*((xx-240.)/8.)**2)
    left=43.+3.*np.sin(.24*xx+.75*yy)
    right=45.+3.*np.sin(.24*xx-.75*yy)
    hair=np.where(xx<240,left,right)
    gray=np.float32(hair+ridge*(92.-hair))
    warm=np.full_like(gray,6.);red=np.full_like(gray,5.)
    sem=np.zeros((part._H,part._W,4),np.uint8)
    sem[44:223,:,0]=255;sem[223:,:,1]=255
    gray[223:]=150.;warm[223:]=52.;red[223:]=34.
    assert part._validate(x,y,60.,gray,warm,red,sem)
    # The same strip on hair but detached from the crown.
    sem[:44,:,0]=255
    assert not part._validate(x,y,60.,gray,warm,red,sem)
