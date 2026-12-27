"""Appearance checks, not medical acne detection or learned aesthetic scores."""
import cv2
import numpy as np
import pytest

from qingying.portrait import apply_skin
from qingying.portrait_features import apply_features


def skin_fixture(size=512):
    photo = np.empty((size, size, 3), np.float32)
    photo[:] = [.72, .53, .43]
    mask = np.zeros((size, size), np.float32)
    margin = size//16
    mask[margin:-margin, margin:-margin] = 1
    return photo, mask


@pytest.mark.parametrize("colour,radius", [
    ((.45,.31,.25),2), ((.45,.31,.25),3), ((.45,.31,.25),5),
    ((.82,.32,.30),3), ((.96,.91,.83),2), ((.96,.91,.83),3),
])
def test_compact_dark_red_bright_defects_actually_fade(colour, radius):
    image, mask = skin_fixture()
    expected = image[256,256].copy()
    cv2.circle(image,(256,256),radius,colour,-1)
    result = apply_features(image,mask,None,{"skin_blemish":100,"skin_algorithm_version":2})
    before = np.linalg.norm(image[256,256]-expected)
    after = np.linalg.norm(result[256,256]-expected)
    assert after < before*.8, f"radius={radius}: residual={after/before:.3f}"


def test_detail_control_preserves_adjustable_fine_texture():
    image,mask = skin_fixture()
    yy,xx = np.mgrid[:512,:512]
    tone = (.5+.04*np.sin(xx/12)+.02*((xx+yy)%2*2-1)).astype(np.float32)
    image[:] = tone[...,None]
    def texture(rgb):
        lum = rgb[...,0]
        return np.std((lum-cv2.GaussianBlur(lum,(0,0),.8))[80:-80,80:-80])
    original = texture(image)
    retained = [texture(apply_skin(image,mask,100,0,detail=value,version=2))/original
                for value in (0,60,100)]
    assert .15 < retained[0] < .5
    assert .55 < retained[1] < .9
    assert .95 < retained[2] < 1.05
    assert retained[0] < retained[1] < retained[2]


@pytest.mark.parametrize("level", [.5,.78,.93])
def test_flat_bright_skin_is_not_darkened(level):
    image,mask = skin_fixture()
    image[:] = level
    result=apply_features(image,mask,None,{"skin_shine":100,"skin_algorithm_version":2})
    np.testing.assert_array_equal(result,image)


def test_local_specular_peak_reduces_without_darkening_distant_skin():
    image,mask = skin_fixture()
    yy,xx = np.mgrid[:512,:512]
    peak = np.exp(-((xx-260)**2+(yy-240)**2)/(2*16**2)).astype(np.float32)
    image += (1-image)*peak[...,None]*.78
    result=apply_features(image,mask,None,{"skin_shine":68,"skin_algorithm_version":2})
    assert float(result[240,260].mean()) < float(image[240,260].mean())-.025
    assert float(result[240,260].mean()) > .65
    np.testing.assert_array_equal(result[40:90,40:90],image[40:90,40:90])


def test_long_hair_line_is_not_mistaken_for_compact_defects():
    image,mask = skin_fixture()
    cv2.line(image,(120,180),(380,180),(.25,.18,.13),2)
    result=apply_features(image,mask,None,{"skin_blemish":100,"skin_algorithm_version":2})
    np.testing.assert_array_equal(result,image)


def test_zero_no_mutation_and_explicit_feature_exclusion():
    image,mask = skin_fixture()
    cv2.circle(image,(256,256),2,(.96,.91,.83),-1)
    mask[240:275,240:275]=0
    yy,xx=np.mgrid[:512,:512]
    image+=(((xx+yy)%2)*.015).astype(np.float32)[...,None]
    original=image.copy();original_mask=mask.copy()
    np.testing.assert_array_equal(apply_skin(image,mask,0,0,detail=0,version=2),original)
    np.testing.assert_array_equal(apply_features(image,mask,None,{}),original)
    smooth=apply_skin(image,mask,100,0,detail=60,version=2)
    result=apply_features(smooth,mask,None,{"skin_shine":100,"skin_blemish":100,"skin_algorithm_version":2})
    np.testing.assert_array_equal(result[mask==0],original[mask==0])
    np.testing.assert_array_equal(image,original)
    np.testing.assert_array_equal(mask,original_mask)
    assert result.dtype==np.float32 and np.isfinite(result).all()


@pytest.mark.parametrize("feature", ["smooth","shine","blemish","combined"])
def test_half_size_preview_tracks_full_size_effect(feature):
    image,mask=skin_fixture(768)
    yy,xx=np.mgrid[:768,:768]
    wave=(.016*np.sin(xx/1.8)+.035*np.sin(xx/18)*np.sin(yy/17)).astype(np.float32)
    image+=wave[...,None]
    peak=np.exp(-((xx-410)**2+(yy-320)**2)/(2*24**2)).astype(np.float32)
    image+=(1-image)*peak[...,None]*.65
    cv2.circle(image,(260,350),3,(.45,.31,.25),-1)
    def process(rgb,skin):
        if feature in ("smooth","combined"):
            rgb=apply_skin(rgb,skin,68,0,detail=60,version=2)
        return apply_features(rgb,skin,None,{
            "skin_shine":68 if feature in ("shine","combined") else 0,
            "skin_blemish":68 if feature in ("blemish","combined") else 0,
            "skin_algorithm_version":2})
    full=process(image,mask)
    smaller=cv2.resize(image,(384,384),interpolation=cv2.INTER_AREA)
    preview=process(smaller,cv2.resize(mask,(384,384),interpolation=cv2.INTER_AREA))
    resized=cv2.resize(full,(384,384),interpolation=cv2.INTER_AREA)
    difference=np.abs(resized-preview)
    assert float(difference.mean())<.004
    assert float(np.quantile(difference,.999))<.035
