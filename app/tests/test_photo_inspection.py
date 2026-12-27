"""Face inspection is view state. History summaries are derived from snapshots."""
from __future__ import annotations
from copy import deepcopy
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from qingying import fit_face,framing,history_panel,local_masks,recipe
from qingying.canvas import PhotoCanvas


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def canvas(app):
    w=PhotoCanvas()
    w.resize(960,600)
    image=QImage(36,24,QImage.Format.Format_RGB32)
    w.set_images(image,image,(3600,2400))
    yield w
    w.close()


def field():
    yy,xx=np.mgrid[0:301,0:451]
    return np.dstack([xx/450.,yy/300.]).astype(np.float32)


def test_focus_bookmark_survives_subject_switch_and_returns_manual_view(canvas):
    canvas.set_zoom(.81)
    canvas.offset=QPointF(82.,-64.25)
    canvas.split=.51
    canvas.source_map=field()
    assert canvas.inspect_person([.1,.2,.23,.41])
    assert abs(canvas.split-.215)<.003
    assert not canvas.inspect_person([.1,.2,.23,.41],follow=True)
    assert canvas.inspect_person([.63,.41,.2,.34],follow=True)
    assert abs(canvas.split-.73)<.003
    assert canvas.inspect_person([.63,.41,.2,.34])
    assert canvas.zoom_scale==.81 and canvas.offset==QPointF(82.,-64.25)
    assert canvas.face_bookmark is None and canvas.split==.51


@pytest.mark.parametrize("turns",[0,1,2,3])
@pytest.mark.parametrize("mirror",[True,False])
def test_inspect_rotated_crop_with_visible_target(canvas,turns,mirror):
    frame={**framing.default_frame(),"turns":turns,"mirror":mirror,"angle":7.,
           "bounds":[.04,.08,.95,.93]}
    canvas.source_map=framing.transform(field(),frame,linear=True)
    canvas.logical_size=framing.final_size(3600,2400,frame)
    assert canvas.inspect_person([.30,.24,.25,.35])
    x,y=canvas.from_source((.425,.415))
    assert abs(x-canvas.split)<.007
    rect=canvas.image_rect()
    assert abs(rect.x()+rect.width()*x-canvas.width()/2)<26.
    assert abs(rect.y()+rect.height()*y-canvas.height()/2)<26.
    canvas.set_native(False)
    assert canvas.face_bookmark is None
    assert canvas.inspect_person([.30,.24,.25,.35])
    canvas.set_zoom(.49)
    assert canvas.face_bookmark is None
    canvas.clear()
    assert not canvas.inspect_person([.30,.24,.25,.35])


def test_hidden_subject_does_not_jump_to_an_arbitrary_corner(canvas):
    canvas.source_map=field()[:,:220]
    assert not canvas.inspect_person([.72,.48,.21,.2])
    assert canvas.zoom_scale is None
    assert canvas.inspect_person([.32,.34,.27,.18])
    assert .3<canvas.split<.99 and canvas.face_bookmark is not None
    assert not canvas.inspect_person([.72,.48,.21,.2],follow=True)
    assert canvas.face_bookmark is None and canvas.zoom_scale is None


def test_history_distinguishes_masks_and_parameters():
    class Test:
        def control_title(self,k):
            return k
    mock=Test()
    old=recipe.default_params(),recipe.validate_portrait_state(None)
    assert history_panel.describe(mock,None,old)==("初始状态",[])
    left,right=local_masks.new_mask("radial"),local_masks.new_mask("luma")
    left["name"]="左侧镜片"
    right["name"]="衣料"
    right["adjust"]["highlights"]=-35.
    both=deepcopy(old)
    both[1]["masks"]=[left,right]
    label,steps=history_panel.describe(mock,old,both)
    assert "左侧镜片" in label and steps[-1]==("高光","—","-35")
    only=deepcopy(both)
    only[1]["masks"].pop(0)
    assert "移除蒙版 · 左侧镜片" in history_panel.describe(mock,both,only)[0]
    duplicate=deepcopy(both)
    duplicate[1]["masks"].reverse()
    assert history_panel.describe(mock,both,duplicate)[0]=="调整蒙版顺序"
    adjusted=deepcopy(both)
    adjusted[1]["masks"][1]["adjust"]["highlights"]=-15.
    assert history_panel.describe(mock,both,adjusted)==("蒙版 · 衣料",[("2 · 高光","-35","-15")])
    new=deepcopy(adjusted)
    new[1]["frame"]=dict(framing.default_frame(),angle=1.2,turns=1,mirror=True,bounds=[.03,.03,.97,.97])
    label,rows=history_panel.describe(mock,adjusted,new)
    assert label=="裁剪与校平" and len(rows)==5
    assert rows[0][2]=="90°" and rows[1][2]=="开启"
    assert right["adjust"]["highlights"]==-35.


@pytest.mark.parametrize("stats,text,outline",[
    ({},"面部区域",False),
    (dict(eye_frame_risk=.81),"镜框",False),
    (dict(hand_eyes=.92),"手部",False),
    (dict(hand_jaw=.74),"下颌",True),
    (dict(cut_eyes=True),"超出画面",False),
    (dict(width_proxy=54.),"过小",True),
    (dict(yaw_proxy=.72),"侧脸",False),
    (dict(roll_proxy=.72),"倾斜",True),
])
def test_protection_reason_matches_measurement(stats,text,outline):
    measurements={"width_proxy":160.,**stats} if stats else {}
    assert text in fit_face.caution(measurements,outline=outline)
