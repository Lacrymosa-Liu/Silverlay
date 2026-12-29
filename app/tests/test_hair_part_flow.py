"""Scalp exposure, illuminated hair and broken paths on an eye-aligned patch."""
import cv2
import numpy as np
import pytest

from qingying import hair_part as part


def _scene(kind):
    y, x = np.indices((part._H, part._W), dtype=np.float32)
    u = x - part._CX - .09 * (y - 128.)
    scalp = np.exp(-.5 * (u / 8.) ** 2)
    hair = (y >= 45) & (y < 212)
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[hair, 0] = 255
    sem[y >= 212, 1] = 255
    sem[y < 45, 3] = 255
    if kind == "ribbon":
        # Equally warm and bright, but the direction continues through the
        # entire strip. The fibres are oblique to the path on both sides.
        texture = 6. * np.cos(.52 * u + .34 * y)
    elif kind == "grain":
        texture = np.random.default_rng(37).normal(0., 4., y.shape)
    else:
        texture = 5. * np.cos(.31 * u + np.where(u < 0., .51, -.51) * y)
    if kind == "broken":
        scalp[(y > 111) & (y < 135)] = 0.
    rgb = np.float32([40., 34., 32.]) + texture[..., None] + scalp[..., None] * [80., 58., 56.]
    rgb[y >= 212] = [184., 134., 122.]
    rgb[y < 45] = 90.
    return np.uint8(rgb), sem


def test_warm_reflection_and_diffuse_grain_lack_separating_flows():
    assert part._fit(*_scene("split")).status == "ok"
    for kind in ("ribbon", "grain"):
        assert part._fit(*_scene(kind)).field is None


@pytest.mark.parametrize("kind, expected", [("split", True), ("broken", False)])
def test_check_includes_the_dark_rows_skipped_by_the_path(kind, expected):
    rgb, _ = _scene(kind)
    gray = part._blur(cv2.cvtColor(np.float32(rgb), cv2.COLOR_RGB2GRAY), 1.45)
    y = np.r_[58:110:2, 136:200:2]
    x = np.rint(part._CX + .09 * (y - 128.)).astype(int)
    assert part._separated(gray, x, y) == expected


@pytest.mark.parametrize("amplitude, expected", [(1.5, False), (5., True)])
def test_a_gap_needs_independent_evidence_of_radiating_hair(amplitude, expected):
    _, sem = _scene("split")
    y, x = np.indices(sem.shape[:2], dtype=np.float32)
    u = x - part._CX - .09 * (y - 128.)
    root = np.exp(-.5 * (u / 8.) ** 2)
    grain = np.random.default_rng(11).normal(0., 7., y.shape)
    texture = amplitude * np.cos(.48 * u + .52 * y * np.sign(u))
    gray = part._blur(35. + 64. * root + texture + grain, 1.45)
    rows = np.r_[58:110:2, 136:200:2]
    cols = np.rint(part._CX + .09 * (rows - 128.)).astype(int)
    assert part._validate(cols, rows, 50., gray, 5. + 20. * root, 5. + 16. * root, sem) == expected


@pytest.mark.parametrize("light, expected", [
    ("forehead", "ok"), ("spot", "reflection"), ("cool_skin", "reflection"),
])
def test_widening_warm_root_has_to_continue_into_lit_skin(light, expected):
    photo, sem = _scene("split")
    y, x = np.indices(photo.shape[:2], dtype=np.float32)
    u = x - part._CX - .09 * (y - 128.)
    falloff = np.clip((y - 158.) / 40., 0., 1.)
    if light == "spot":
        falloff = np.exp(-.5 * ((y - 145.) / 10.) ** 2)
    bright = np.exp(-.5 * (u / 8.) ** 2) * falloff
    photo = np.float32(photo) + bright[..., None] * np.float32([92., 104., 100.])
    photo[y >= 212] = [199., 213., 232.] if light == "cool_skin" else [241., 216., 201.]
    result = part._fit(np.uint8(np.clip(photo + .5, 0., 255.)), sem)
    assert result.status == expected
    if result.field is not None:
        used = np.nonzero(result.field.sum(2))[0]
        assert result.y + used.max() < 212


def _competing_ridges(mode, side):
    y, x = np.indices((part._H, part._W), dtype=np.float32)
    u = (x - part._CX) * side
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[(y >= 42) & (y < 218), 0] = 255
    sem[y >= 218, 1] = 255
    sem[y < 42, 3] = 255
    raw = 37. + 4. * np.cos(.32 * u + .58 * y * np.sign(u + 39.)) + 2. * np.cos(.66 * y + .15 * u)
    hair = np.array([43., 38., 37.5])
    rgb = raw[..., None] + (hair - 37.)
    root = np.exp(-.5 * ((u + 39. + .1 * (y - 145)) / 8.5) ** 2) * np.clip((y - 95.) / 13., 0., 1.)
    glare = np.exp(-.5 * ((u - 62.) / 8.) ** 2)
    if mode != "reflection":
        tint = (113., 91., 87.) if mode == "split" else (156., 105., 84.)
        rgb += root[..., None] * (np.array(tint) - hair)
    rgb += glare[..., None] * [101., 112., 97.]
    rgb[y >= 218] = [183., 157., 142.] if mode == "dye" else [184., 134., 122.]
    rgb[y < 42] = 90.
    return np.uint8(rgb), sem


@pytest.mark.parametrize("side", [-1, 1])
def test_secondary_path_recovers_real_split_beside_brighter_reflection(side):
    # The long, cooler reflection is the highest-scoring luminance ridge.
    rgb, sem = _competing_ridges("split", side)
    a = np.float32(rgb)
    gray = part._blur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 1.45)
    warm = part._blur(a[..., 0] - a[..., 2], 1.85)
    first = part._path(part._ridge(gray, warm, sem)[::2], sem[..., 1])
    assert (first[0][-1] - part._CX) * side > 35
    result = part._fit(rgb, sem)
    assert result.status == "ok"
    rows, cols = np.nonzero(result.field.sum(axis=2) > .1)
    assert ((result.x + cols - part._CX) * side < 0).all()
    assert result.y + rows.max() < 218
    assert not result.field.flags.writeable


@pytest.mark.parametrize("mode", ["reflection", "dye"])
def test_secondary_path_requires_exposed_scalp_with_compatible_colour(mode):
    assert part._fit(*_competing_ridges(mode, 1)).field is None


def test_transfer_preserves_a_narrow_irregular_core_and_keeps_donors_on_their_side():
    layer = part._fit(*_scene("split"))
    rows = np.arange(80, 190)
    centre = np.rint(part._CX + .09 * (rows - 128.)).astype(int)

    def at(offset):
        return layer.field[rows - layer.y, centre + offset - layer.x].mean(axis=0)

    core, left, right = at(0), at(-9), at(9)
    assert .4 < core.sum() < min(left.sum(), right.sum()) - .15
    assert left[0] > .8 and left[1] < .1
    assert right[1] > .8 and right[0] < .1
    assert np.all(layer.field >= 0.) and layer.field.sum(axis=2).max() < 1.00001


def _amber_bend(side, turn, beads=False):
    """A dark side part next to the strongest light on a glossy lock."""
    y, x = np.indices((part._H, part._W), np.float32)
    p = (x - part._CX) * side
    u = p + 46. - turn * ((y - 150.) / 66.)**2
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[(y >= 42) & (y < 218), 0] = 255
    sem[y >= 218, 1] = 255
    sem[y < 42, 3] = 255
    texture = 4. * np.cos(.33 * u + .59 * y * np.sign(u)) + 2. * np.cos(.66 * y + .15 * u)
    hair = np.float32([43., 38., 37.5])
    rgb = hair + texture[..., None]
    root = np.exp(-.5 * (u / 7.)**2) * np.clip((y - 81.) / 12., 0., 1.)
    rgb += root[..., None] * (np.array([131., 83., 65.]) - hair)
    rgb += np.exp(-.5 * ((p - 68.) / 7.5)**2)[..., None] * [100., 122., 109.]
    if beads:
        rgb += (40. * root * np.sin(y * .66))[..., None]
    rgb[y >= 218] = [184., 134., 113.]
    rgb[y < 42] = 90.
    return np.uint8(np.clip(rgb + .5, 0, 255)), sem


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("turn", [27., 36.])
def test_warm_curved_part_keeps_its_forehead_anchor_in_both_directions(side, turn):
    # A straight-line check can truncate a genuine arc near its crown.
    layer = part._fit(*_amber_bend(side, turn))
    assert layer.status == "ok"
    y, x = np.where(layer.field.sum(2) > .18)
    y += layer.y
    x += layer.x
    assert y.min() < 100 and 200 < y.max() < 218
    error = (x - part._CX) * side + 46. - turn * ((y - 150.) / 66.)**2
    assert np.percentile(abs(error), 95) < 19.


@pytest.mark.parametrize("side", [-1., 1.])
def test_repeated_glints_on_a_curve_do_not_qualify_as_exposed_scalp(side):
    assert part._fit(*_amber_bend(side, 30., beads=True)).field is None


@pytest.mark.parametrize("extent, expected", [(14, False), (20, True), (27, True)])
def test_short_crown_ridge_needs_enough_continuous_bright_rows(extent, expected):
    rgb, sem = _scene("split")
    rgb[55 + extent:212] = [40, 34, 32]
    result = part._fit(rgb, sem)
    assert (result.field is not None) == expected
    if expected:
        assert result.y + np.where(result.field.sum(2) > .05)[0].max() < 100


@pytest.mark.parametrize("rise, expected", [(8., True), (60., False)])
def test_colour_retry_requires_independent_lock_shading_beside_the_root(rise, expected):
    # The same warm central ridge on a broad forehead can win a colour
    # search. All three bands brighten together when the coverage thins.
    y, x = np.indices((part._H, part._W), dtype=np.float32)
    u = x - part._CX - .12 * (y - 152.)
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[(y > 48) & (y < 216), 0] = 235
    sem[y >= 216, 1] = 255
    base = 39. + rise * np.clip((y - 116.) / 86., 0., 1.)
    texture = 5. * np.cos(.35 * u + .57 * y * np.sign(u))
    root = np.exp(-.5 * (u / 10.)**2)
    gray = base + texture + 30. * root
    warm, red = .35 * base + 25. * root, .22 * base + 15. * root
    gray[y >= 216], warm[y >= 216], red[y >= 216] = 180., 93., 58.
    rows = np.r_[116:198:2]
    cols = np.rint(part._CX + .12 * (rows - 152.)).astype(int)
    path = part._rooted_segment((cols, rows, 31.), gray, warm, red, sem, np.ones_like(gray),
                                strict_hue=True)
    assert (path is not None) == expected


@pytest.mark.parametrize("side", [-1, 1])
def test_clipped_donor_does_not_erase_texture_or_weaken_the_other_side(side):
    y, x = np.indices((part._H, part._W), np.float32)
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[(y >= 42) & (y < 214), 0] = 255
    sem[y >= 214, 1] = 255
    rows = np.arange(60, 201, 2)
    cols = np.full_like(rows, part._CX)
    u = (x - part._CX) * side
    gray = np.where(u > 0, 1., 32.) + 70. * np.exp(-.5 * (u / 7.)**2)
    patch = part._field(gray, np.full_like(gray, 16.), sem, cols, rows)
    assert patch.status == "ok"
    clipped = patch.field[128 - patch.y, part._CX + 8 * side - patch.x]
    detailed = patch.field[128 - patch.y, part._CX - 8 * side - patch.x]
    assert .20 < clipped.sum() < .55
    assert detailed.sum() > .84
