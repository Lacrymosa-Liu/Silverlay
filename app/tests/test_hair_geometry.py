import copy
import json

import cv2
import numpy as np
import pytest

from qingying.hair_geometry import apply_hairline, _build_inverse_maps, _guide


def grid(height=240, width=300):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    return np.stack((x/(width-1), y/(height-1), .5+.25*np.sin(x*.2)*np.cos(y*.2)), axis=-1)


def guide(points=None, radius=.1):
    return {"points": points or [[.2, .33], [.5, .3], [.8, .33]], "radius": radius}


def test_none_and_zero_are_exact_independent_identity():
    rgb = grid()
    alpha = rgb[..., 0].copy()
    for line, amount in [(None, 100), (guide(), 0)]:
        output, a = apply_hairline(rgb, line, amount, alpha)
        np.testing.assert_array_equal(output, rgb)
        np.testing.assert_array_equal(a, alpha)
        assert not np.shares_memory(output, rgb)
        assert not np.shares_memory(a, alpha)


@pytest.mark.parametrize("amount", [-100, -35, 35, 100])
def test_real_boundary_moves_requested_distance_with_existing_pixels(amount):
    height, width = 240, 300
    rgb = np.full((height,width,3), .85, np.float32)
    rgb[:80] = .1  # Existing hair/forehead boundary.
    line = guide([[.2, 79.5/(height-1)], [.8, 79.5/(height-1)]])
    output, _ = apply_hairline(rgb, line, amount)
    boundary = np.flatnonzero(output[:,150,0] >= .475)[0] - .5
    assert abs(boundary - (79.5 + width*.1*.3*amount/100)) <= 1
    assert output.min() >= rgb.min() and output.max() <= rgb.max()
    np.testing.assert_array_equal(output[125:], rgb[125:])  # Brow/eye region.


def test_guide_order_and_repeated_points_do_not_change_result():
    line = guide()
    first, _ = apply_hairline(grid(), line, 80)
    reverse = {**line, "points": list(reversed(line["points"]))}
    repeated = {**line, "points": [line["points"][0], *line["points"]]}
    np.testing.assert_array_equal(first, apply_hairline(grid(), reverse, 80)[0])
    np.testing.assert_array_equal(first, apply_hairline(grid(), repeated, 80)[0])


def test_angled_line_uses_its_normal_instead_of_image_y():
    line = guide([[.2,.2],[.8,.65]], .08)
    height, width = 240, 300
    points, radius = _guide(line, width, height)
    rect, mx, my, active = _build_inverse_maps(height, width, points, radius, 100)
    x0,y0,x1,y1 = rect
    yy,xx = np.mgrid[y0:y1,x0:x1]
    dx,dy = mx-xx, my-yy
    tangent = points[-1]-points[0]
    np.testing.assert_allclose((dx*tangent[0]+dy*tangent[1])[active], 0, atol=.006)
    assert dx[active].mean() > 0 and dy[active].mean() < 0


@pytest.mark.parametrize("points", [
    [[0,0],[.35,.02],[.8,0]],
    [[.15,.2],[.4,.1],[.6,.3],[.85,.2]],
    [[.05,.1],[.95,.9]],
    [[.5,.1],[.5,.9]],
])
@pytest.mark.parametrize("amount", [-100,100])
def test_extreme_field_has_fixed_borders_and_no_folds(points, amount):
    height,width = 180,240
    line = guide(points, .16)
    p,r = _guide(line,width,height)
    (x0,y0,x1,y1),mx,my,_ = _build_inverse_maps(height,width,p,r,amount)
    yy,xx = np.mgrid[y0:y1,x0:x1]
    displacement = np.hypot(mx-xx,my-yy)
    assert displacement.max() <= r*.3+1e-4
    dyx,dxx = np.gradient(mx.astype(np.float64))
    dyy,dxy = np.gradient(my.astype(np.float64))
    assert np.min(dxx*dyy-dxy*dyx) > .2
    original = grid(height,width)
    result,_ = apply_hairline(original,line,amount)
    for a,b in [(result[0],original[0]),(result[-1],original[-1]),(result[:,0],original[:,0]),(result[:,-1],original[:,-1])]:
        np.testing.assert_array_equal(a,b)


def test_support_fades_smoothly_and_does_not_touch_eyes_or_distant_background():
    source = grid()
    line = guide([[.25,.3],[.75,.3]], .08)
    points,radius = _guide(line,300,240)
    (x0,y0,x1,y1),mx,my,active = _build_inverse_maps(240,300,points,radius,100)
    displacement = np.arange(y0,y1,dtype=np.float32)[:,None]-my
    assert np.max(np.abs(np.diff(displacement,axis=0))) < .75
    result,_ = apply_hairline(source,line,100)
    yy,xx = np.mgrid[:240,:300]
    closest_x = np.clip(xx,points[0,0],points[1,0])
    outside = np.hypot(xx-closest_x,yy-points[0,1]) > radius*1.3+.01
    np.testing.assert_array_equal(result[outside],source[outside])
    np.testing.assert_array_equal(result[120:180],source[120:180])


def test_alpha_is_premultiplied_and_resampled_once(monkeypatch):
    source = grid()
    source[:80] = [1,0,0]  # Hidden red must not bleed into visible blue.
    source[80:] = [0,0,1]
    alpha = np.ones((240,300),np.float32)
    alpha[:80] = 0
    rgb_before,alpha_before = source.copy(),alpha.copy()
    line = guide([[.2,.33],[.8,.33]])
    calls=[]
    real_remap=cv2.remap
    def observed(*args,**kwargs):
        calls.append(args[0].shape)
        return real_remap(*args,**kwargs)
    monkeypatch.setattr(cv2,"remap",observed)
    result,a=apply_hairline(source,line,75,alpha)
    assert calls == [(240,300,4)]
    visible = a > 1e-6
    np.testing.assert_allclose(result[visible,0],0,atol=1e-7)
    np.testing.assert_allclose(result[visible,2],1,atol=1e-7)
    assert np.max(np.abs(a-alpha)) > .1
    np.testing.assert_array_equal(source,rgb_before)
    np.testing.assert_array_equal(alpha,alpha_before)
    np.testing.assert_array_equal(result[:30],source[:30])


def test_saved_line_replays_without_mutation_or_cumulative_processing():
    source=grid()
    snapshot=source.copy()
    line=guide()
    line_before=copy.deepcopy(line)
    first,_=apply_hairline(source,line,85)
    replay,_=apply_hairline(source,json.loads(json.dumps(line)),85)
    np.testing.assert_array_equal(first,replay)
    np.testing.assert_array_equal(source,snapshot)
    assert line == line_before
    reset,_=apply_hairline(source,line,0)
    np.testing.assert_array_equal(reset,source)


def test_geometry_is_consistent_at_preview_and_original_resolution():
    line=guide()
    small,_=apply_hairline(grid(240,300),line,100)
    large,_=apply_hairline(grid(480,600),line,100)
    # Coordinate ramps expose normalized displacement independent of texture.
    scaled=cv2.resize(large[...,:2],(300,240),interpolation=cv2.INTER_AREA)
    np.testing.assert_allclose(small[...,:2],scaled,atol=.003)


@pytest.mark.parametrize("line,amount", [
    ({"points":[[.2,.3]],"radius":.1},50),
    (guide([[.2,.3],[.2,.3]]),50),
    (guide([[.2,.3],[1.1,.3]]),50),
    (guide(radius=0),50),
    (guide(radius=.0049),50),
    (guide(radius=.2001),50),
    (guide(radius=.31),50),
    (guide(),float("nan")),
    (guide(),101),
    (guide(),True),
])
def test_invalid_inputs_are_explicitly_rejected(line,amount):
    with pytest.raises(ValueError):
        apply_hairline(grid(),line,amount)
