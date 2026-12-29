"""Compare-and-replace portrait presets using the active person's own photograph."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from typing import NamedTuple
import time

from PySide6.QtCore import Qt,QTimer,QSignalBlocker
from PySide6.QtGui import QImage,QPixmap,QPainter,QPainterPath,QPen,QColor
from PySide6.QtWidgets import (QGridLayout,QCheckBox,QButtonGroup,QHBoxLayout,
                              QVBoxLayout,QWidget,QSizePolicy,QDialog,QApplication)

from . import beauty,treatments,commercial,engine,recipe,batch,display_color,grooming,person_style,style_router
from .analysis import INTENTS
from .canvas import rgb_image
from .control_widgets import PresetButton
from .dialogs import choice
from .preview_cache import PreviewCache
from .shell import box,button,label,tool,hline

TABS={"full":"人像","film":"胶片","shape":"脸型","makeup":"妆容","filter":"滤镜","classic":"经典"}
NAMES={"full":"人像风格","shape":"独立脸型","makeup":"独立妆容"}
TIPS={
    "full":"一键调整肤质、五官、妆容和选定的光色范围",
    "film":"六套真实胶卷与冲印风格，直接查看本张照片的预览",
    "shape":"只调整当前人物的脸型和五官比例",
    "makeup":"独立调整唇色、腮红与眉眼妆感",
    "filter":"独立调整整张照片的色彩风格",
    "classic":"早期版本的人像方案与兼容选项",
}
TILES={
    "full":{k:(v.name,v.description) for k,v in beauty.LOOKS.items()},
    "shape":beauty.SHAPES,
    "makeup":{k:(v.name,grooming.TIPS.get(k,f"{v.name}妆感，调整唇妆、眉眼、颊色"))
              for k,v in beauty.PALETTES.items()},
}
DETAIL={"cover":"提亮人物，协调脸颈与背景。",
        "natural":"强化上镜效果而保持真实光影。整体精修与塑形力度分别控制，可保留原妆。",
        "bridal":"提净白衣，柔化高光与肤色过渡。",
        "campaign":"背景偏冷，强调轮廓与明暗。",
        "balance":"测量亮度与中性色，保留高低调。",
        "portrait":"保留皮肤细纹，减淡局部瑕疵。",
        "studio":"平整肤质，提升眉眼层次。",
        "glow":"柔化反差，保留眼神光。",
        "editorial":"强调下颌线与轮廓光。"}


def _cropped(image,face):
    # For a wide shot the face is still the subject of the comparison.
    x,y,w,h=face["bbox"]
    size=round(max(1.,min(image.width(),image.height(),max(image.width()*w,image.height()*h)*1.36)))
    left=max(0,min(image.width()-size,round((x+w*.5)*image.width()-size*.5)))
    top=max(0,min(image.height()-size,round((y+h*.49)*image.height()-size*.5)))
    return image.copy(left,top,size,size)


def preview_edge(master,face,ratio=1.):
    # Each sidebar preview is about 100 logical px wide. Render enough
    # independent face pixels for that view at the monitor's pixel density.
    # Linked comparisons are separately rendered on the main editor proxy.
    x,y,w,h=face["bbox"]
    size=max(w*master.width,h*master.height,1.)
    target=min(275.,max(178.,138.*ratio))
    return max(418,min(1080,round(target*max(master.width,master.height)/size)))


class ContourNote(NamedTuple):
    reason:str
    can_try:bool
    crop:QImage


def _contour_note(doc,master,profile,baseline,faces,options,reason,cancel):
    """Test the opt-in alternative before offering it. Show source landmarks only."""
    face=baseline[1]["face"]
    allowed=False
    if options["scope"]=="shape":
        _,_,trial=batch.auto_pair(master,*baseline,faces,**{
            **options,"scope":"outline","face_preset":"vline","shape":74.})
        allowed=bool(trial.get("fit",{}).get("applied"))
    if cancel():
        raise engine.RenderCancelled()
    image=display_color.preview_image(rgb_image(engine.linear_to_srgb(doc.rgb),doc.alpha),profile)
    if allowed:
        w,h=image.width()-1,image.height()-1
        pts=face["landmarks"]
        line=QPainterPath()
        for index,point in enumerate((132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361)):
            x,y=pts[point][:2]
            (line.moveTo if not index else line.lineTo)(x*w,y*h)
        qp=QPainter(image)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        span=max(1.,max(w*face["bbox"][2],h*face["bbox"][3])/148.)
        for color,weight in (("#80303850",3.3),("#E8D4DDFF",1.8)):
            qp.setPen(QPen(QColor(color),span*weight))
            qp.drawPath(line)
        qp.end()
    return ContourNote(reason,allowed,_cropped(image,face))


def _example(doc,source,cache,baseline,faces,options,profile,cancel,*,suggest=False):
    p,state,report=batch.auto_pair(source,*baseline,faces,**options)
    if cancel():
        raise engine.RenderCancelled()
    if options["scope"] in ("shape","outline") and not report["measurements"].get("shape_ok"):
        from .fit_face import caution
        reason=caution(report["measurements"],outline=options["scope"]=="outline")
        # A general eligibility veto applies to every form. A rejected solve
        # may be specific to just one tile; keep the others accessible.
        if suggest and not report.get("fit"):
            return _contour_note(doc,source,profile,baseline,faces,options,reason,cancel)
        raise ValueError(reason)
    if not report["measurements"].get("portrait_available"):
        raise ValueError("缺少可靠的人脸区域")
    # This small comparison always shows the selected face in the original
    # framing, so a tilted/cropped photo or film border cannot hide a preset.
    state["frame"]=None
    p.update(film_border="none",film_date=False)
    rgb,alpha=engine.render_with_alpha(doc,p,portrait_state=state,cache=cache,cancel_check=cancel)
    cut=_cropped(rgb_image(rgb,alpha),state["face"])
    picture=display_color.preview_image(cut,profile)
    return (picture,report.get("recommendation")) if suggest else picture


class DirectionStep(NamedTuple):
    """Session-only UI context. Deliberately never retain a preview or a widget."""
    source: tuple
    params: dict
    auto: tuple
    origin: tuple | None
    mixed: tuple | None
    report: dict
    applied: dict
    controls: dict


class Directions:
    def direction_bar(self,ins):
        self.direction_tab="full"
        self.look_id="signature"
        self.form_id="follow"
        self._last_auto=None
        self._last_mix=None
        self._applied_tiles={}
        self._suggestion=None
        self._follow_subject=True
        self._auto_origin=None
        self._subject_owner=None
        self._style_route=style_router.Suggestion("neutral","导入后自动推荐")
        self._family_owner=None
        self._browse={}
        self._tile_frames={}
        self._amount_by_tab={}
        self._keep_group=False
        self._next_direction=None
        self._direction_history=OrderedDict()
        self.dir_bar,row=box("directionBar",margins=(2,2,2,2),gap=2)
        self.dir_actions={}
        self.dir_group=QButtonGroup(self)
        for key,title in TABS.items():
            b=button(title,lambda key=key:self.change_direction_tab(key),style="directionTab",tip=TIPS[key],check=True)
            b.setFixedHeight(28)
            b.setChecked(key=="full")
            self.dir_group.addButton(b)
            self.dir_actions[key]=b
            row.addWidget(b,1)
        ins.addWidget(self.dir_bar)
        self._dir_timer=QTimer(self)
        self._dir_timer.setSingleShot(True)
        self._dir_timer.timeout.connect(self._start_directions)
        self._dir_job=None
        self._dir_cache=OrderedDict()
        self._dir_errors={}
        self._dir_guard=None
        self._dir_generation=0
        self._dir_context=None
        self._dir_requests=[]
        self._dir_buffer=None
        self._dir_dirty=True

    def _reset_direction_session(self,*,clear_cache=False):
        """Retire outstanding source work, including cached views of the last job."""
        self._dir_timer.stop()
        self._auto_timer.stop()
        self._next_direction=None
        self._dir_generation+=1
        self._dir_requests=[]
        self._dir_dirty=True
        self._dir_errors.clear()
        self._dir_guard=None
        self.contour_photo.clear()
        self._guard_display()
        self._dir_context=self._dir_buffer=self._dir_baseline=None
        self._subject_owner=self._family_owner=None
        self._shape_revealed=False
        self._browse.clear()
        self._tile_frames.clear()
        self._last_auto=self._auto_origin=self._last_mix=None
        self._applied_tiles={}
        self._suggestion=None
        self._follow_subject=True
        self.form_id="follow"
        self.look_id=beauty.AUTO_BY_SCENE.get(self.auto_intent.currentData(),"signature")
        self._default_palette(reset=True)
        self._spot_owner=self._draft_owner=self._draft=self._drag_session=None
        for tile in self.tiles:
            tile.set_image(pending=True)
            tile.setChecked(False)
        if clear_cache:
            self._direction_history.clear()
            self._dir_cache.clear()
            self.thumbnail_cache.clear()
            self.thumbnail_errors.clear()
            self.thumbnail_requests=[]
            from .style_cards import IMAGE
            for cards in self.card_lists.values():
                for i in range(cards.count()):
                    item=cards.item(i)
                    item.setData(Qt.ItemDataRole.UserRole+1,None)
                    item.setData(IMAGE,None)
                    item.setIcon(self._thumbnail_icon())

    def build_auto(self,layout):
        from .ui import Adjustment,CardColumn
        layout.setContentsMargins(0,2,3,3)
        layout.setSpacing(4)
        self.film_quick,film_row=box("directionBody",margins=(0,3,0,0),gap=5)
        self.home_film_presets=self._film_preset_combo(film_row)
        self.home_film_presets.setAccessibleName("首页胶片预设")
        self.home_film_presets.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        film_row.setStretch(0,1)
        self.film_gallery=button("预览六款",lambda:self.change_direction_tab("film"),"film","quiet",
                                 tip="用当前照片预览六款胶片")
        film_row.addWidget(self.film_gallery)
        self.direction_area,content=box("directionBody",True,(2,0,2,0),4)
        self.portrait_content=content
        layout.addWidget(self.direction_area)
        head,row=box("panelbar",gap=5)
        self.dir_status=label("人像风格","fileInfo")
        self.dir_status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        row.addWidget(self.dir_status,1)
        self.recommend_button=button("用推荐",self.apply_recommendation,style="quiet",
                                     tip="根据当前人物的光线、妆感与表情重新应用推荐风格")
        self.recommend_button.setFixedHeight(25)
        row.addWidget(self.recommend_button)
        self.dir_reset=button("恢复",self.restore_direction,"reset","quiet","回到应用这组建议之前")
        self.dir_reset.setFixedHeight(25)
        row.addWidget(self.dir_reset)
        self.enlarge=button("放大对照",self.direction_dialog,"compare","quiet","在同一窗口放大比较当前人物的方案")
        self.enlarge.setFixedHeight(25)
        row.addWidget(self.enlarge)
        content.addWidget(head)
        self.collection_bar,collection=box("segbox",margins=(2,2,2,2),gap=2)
        self.collection_group=QButtonGroup(self)
        self.collections={}
        for key,title in (("default","自动推荐"),("women","女士风格"),("men","男士风格")):
            card=button(title,lambda k=key:self.switch_collection(k),style="seg",check=True,
                        tip="浏览这一组方案。点击卡片才应用。")
            card.setAccessibleName(title)
            card.setFixedHeight(25)
            self.collections[key]=card
            self.collection_group.addButton(card)
            collection.addWidget(card,1)
        self.collections["default"].setChecked(True)
        content.addWidget(self.collection_bar)
        self.outline_only=QCheckBox("仅下颌   ·   保留眉眼与鼻部比例")
        self.outline_only.setToolTip("适合眼镜等情况。勾选后预览六款，再点击一款调整下颌角和下巴宽度、长度。")
        self.outline_only.clicked.connect(self._outline_changed)
        content.addWidget(self.outline_only)
        self.dir_empty=label("导入人像后预览风格","hint")
        self.dir_empty.setWordWrap(True)
        self.dir_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dir_empty.setMinimumHeight(75)
        content.addWidget(self.dir_empty)
        self.photo_actions,links=box("panelbar",True,gap=6)
        links.addWidget(button("曝光与高光",lambda:self.focus_control("exposure"),"light","normal"))
        links.addWidget(button("白平衡与色彩",lambda:self.focus_control("temperature"),"color","normal"))
        links.addWidget(button("局部修饰",lambda:self.tabs.setCurrentIndex(6),"mask","normal"))
        content.addWidget(self.photo_actions)
        self.tiles_area=QWidget()
        grid=QGridLayout(self.tiles_area)
        grid.setContentsMargins(0,0,0,0)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(4)
        self.tiles=[]
        self._tile_columns=3
        self.tile_group=QButtonGroup(self)
        self.tile_group.setExclusive(False)
        for i in range(6):
            b=PresetButton("","","")
            b.clicked.connect(lambda checked=False,index=i:self.click_direction(index))
            self.tile_group.addButton(b,i)
            grid.addWidget(b,i//3,i%3)
            self.tiles.append(b)
        for i in range(3):
            grid.setColumnStretch(i,1)
        self.contour_help,notice=box("contourNotice",True,(12,12,12,12),10)
        top,info=box("noticeInfo",gap=12)
        self.contour_photo=label("","noticeCrop")
        self.contour_photo.setFixedSize(96,96)
        self.contour_photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.addWidget(self.contour_photo)
        note=QVBoxLayout()
        note.setContentsMargins(0,0,0,0)
        note.setSpacing(6)
        self.contour_title=label("","noticeTitle")
        self.contour_title.setWordWrap(True)
        self.contour_body=label("","noticeBody")
        self.contour_body.setWordWrap(True)
        for text in (self.contour_title,self.contour_body):
            text.setMinimumWidth(120)
            note.addWidget(text)
        note.addStretch()
        info.addLayout(note,1)
        notice.addWidget(top)
        self.try_outline=button("预览仅下颌方案",self.outline_only.click,"compare","normal",
                                "只预览下颌和下巴，不改变当前参数")
        notice.addWidget(self.try_outline)
        self.contour_help.hide()
        grid.addWidget(self.contour_help,0,0,2,3)
        content.addWidget(self.tiles_area)
        self.dir_description=label("","dirDescription")
        self.dir_description.setWordWrap(True)
        content.addWidget(self.dir_description)
        # Keep strength and apply together, even with an open histogram,
        # a group portrait, or the optional controls scrolled into view.
        strengths,sliders=box("panelbar",True,gap=4)
        self.direction_footer_layout.addWidget(strengths)
        self.balanced_strength=Adjustment("整体力度",0,100,inline=True)
        self.auto_shape=Adjustment("塑形力度",0,100,inline=True)
        self.auto_paint=Adjustment("妆容浓度",0,100,inline=True)
        self._auto_timer=QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(235)
        self._auto_timer.timeout.connect(self._repeat_if_current)
        for control,value in ((self.balanced_strength,92),(self.auto_shape,74),(self.auto_paint,100)):
            control.reset_value=value
            control.set_value(value)
            control.changing.connect(self._auto_changed)
            control.committed.connect(self._commit_direction)
            sliders.addWidget(control)
        self.auto_shape.setToolTip("0 保留比例。侧脸、遮挡或脸部尺寸不合适时将跳过自动塑形。")
        self.shape_notice,row=box("panelbar",gap=4)
        self.shape_reason=label("","fileInfo")
        self.shape_reason.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        row.addWidget(self.shape_reason,1)
        self.shape_setting=button("查看设定",self._show_shape_setting,style="quiet")
        self.shape_setting.setFixedHeight(23)
        row.addWidget(self.shape_setting)
        self.shape_notice.hide()
        self._shape_revealed=False
        sliders.insertWidget(2,self.shape_notice)
        self.single_actions,row=box("panelbar",gap=7)
        self.only_reset=button("原始比例",self.neutral_direction,style="normal")
        self.manual_link=button("分项微调",self.detail_direction,"tune","normal")
        row.addWidget(self.only_reset,1)
        row.addWidget(self.manual_link,1)
        self.direction_footer_layout.addWidget(self.single_actions)

        self.controls_row,row=box("panelbar",gap=6)
        self.auto_intent=choice(INTENTS.items())
        self.auto_intent.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.auto_intent.setAccessibleName("全图处理方案")
        row.addWidget(self.auto_intent,1)
        self.just_person=QCheckBox("仅人像")
        self.just_person.setToolTip("保持当前全局光色、背景、衣物、画质及头发")
        self.just_person.clicked.connect(self._options_changed)
        row.addWidget(self.just_person)
        self.keep_color=QCheckBox("保留原妆")
        self.keep_color.setToolTip("风格只调比例、肤质、光影和眼神，不叠加唇色、腮红、眼影或眼线。")
        self.keep_color.clicked.connect(self._original_color_changed)
        row.addWidget(self.keep_color)
        self.more_options=button("范围",self.expand_options,"chevron","quiet","设置各调整分组与多人处理",check=True)
        row.addWidget(self.more_options)
        self.direction_footer_layout.addWidget(self.controls_row)
        self.auto_group,params=box("directionOptions",True,(9,7,9,7),6)
        self.auto_makeup=choice(beauty.MAKEUP_CHOICES)
        self.auto_makeup.setCurrentIndex(self.auto_makeup.findData("defined"))
        self.auto_makeup.setAccessibleName("妆容色系")
        params.addWidget(self.auto_makeup)
        self.auto_help=label("","hint")
        self.auto_help.setWordWrap(True)
        params.addWidget(self.auto_help)
        choices=QGridLayout()
        choices.setHorizontalSpacing(4)
        choices.setVerticalSpacing(6)
        self.auto_checks={}
        for i,(key,name,default) in enumerate((
            ("include_light","光线与色彩",True),("include_face","肤质与五官",True),
            ("include_detail","画质优化",True),("include_hair","头发修整与光泽",True),
            ("include_scene","人物与环境",True),("all_people","所有人物",False))):
            w=QCheckBox(name)
            w.setChecked(default)
            choices.addWidget(w,i//2,i%2)
            w.clicked.connect(self._options_changed)
            self.auto_checks[key]=w
        params.addLayout(choices)
        self.auto_group.hide()
        content.addWidget(self.auto_group)
        self.action_row,row=box("panelbar",gap=6)
        self.balanced_button=button("一键精修",self.run_direction,"auto","primary")
        self.batch_auto_button=button("批量精修",self.batch_auto_dialog,"stack","normal","按每张照片分别分析，应用至选中照片")
        for b,weight in ((self.balanced_button,3),(self.batch_auto_button,2)):
            b.setFixedHeight(35)
            row.addWidget(b,weight)
        self.direction_footer_layout.addWidget(self.action_row)
        self.direction_footer_layout.addWidget(self.film_quick)
        self.auto_report=label("","hint")
        self.auto_report.setWordWrap(True)
        # A one-line summary replaces this space after an edit. Avoid
        # moving the strength track while the user is reaching for it.
        report_policy=self.auto_report.sizePolicy()
        report_policy.setRetainSizeWhenHidden(True)
        self.auto_report.setSizePolicy(report_policy)
        self.auto_report.hide()
        content.addWidget(self.auto_report)
        self.auto_intent.currentIndexChanged.connect(self._intent_changed)
        self.auto_makeup.activated.connect(self._palette_changed)
        self.legacy_box=QWidget()
        self.filters_box=QWidget()
        self.film_presets_box=QWidget()
        self.legacy_layout=CardColumn(self.legacy_box)
        self.filters_layout=CardColumn(self.filters_box)
        self.film_presets_layout=CardColumn(self.film_presets_box)
        for widget,col in ((self.legacy_box,self.legacy_layout),(self.filters_box,self.filters_layout),
                           (self.film_presets_box,self.film_presets_layout)):
            col.setContentsMargins(0,0,0,0)
            col.setSpacing(6)
            layout.addWidget(widget)
            widget.hide()
        self._section(self.legacy_layout,"经典美颜  ·  兼容旧配方")
        self.skin_v3_check=QCheckBox("保护细节并独立祛瑕")
        self.skin_v3_check.clicked.connect(self._set_skin_pipeline)
        self.legacy_layout.addWidget(self.skin_v3_check)
        self._set_tile_names()
        self._auto_configure()
        return self.legacy_layout,self.filters_layout

    def _guard_display(self):
        if not hasattr(self,"contour_help"):
            return
        note=self._dir_guard
        show=bool(note and self.direction_tab=="shape" and self.portrait.get("face")
                  and not self.tiles_area.isHidden() and not self._dir_dirty)
        self.contour_help.setVisible(show)
        for tile in self.tiles:
            tile.setVisible(not show)
        if self.direction_tab=="shape" and self.portrait.get("face"):
            self.auto_shape.setVisible(not show)
            self.enlarge.setVisible(not show)
        if not show:
            return
        self.dir_status.setText("保留当前比例")
        self.contour_title.setText(note.reason)
        self.contour_body.setText("下颌线可以单独调整。切换预览不会修改照片。" if note.can_try else
                                  "暂不自动塑形。可用分项微调，或返回风格调整肤质和光线。")
        self.try_outline.setVisible(note.can_try)
        self.dir_description.setText("原片定位线  ·  只调整下颌与下巴" if note.can_try else
                                     "原片局部  ·  已保留现有调整")
        self.dir_description.setToolTip(self.dir_description.text())
        self.contour_photo.setAccessibleName(self.dir_description.text())

    def _outline_changed(self):
        self._auto_timer.stop()
        self._dir_dirty=True
        self._auto_configure()

    def _intent_changed(self,*_):
        intent=self.auto_intent.currentData()
        if intent in beauty.AUTO_BY_SCENE and not self.just_person.isChecked():
            self.look_id=beauty.AUTO_BY_SCENE[intent]
            self.form_id="follow"
            self._default_palette()
        self._options_changed()

    def _default_palette(self,reset=False):
        # Keep the automatic choice per person. A photographer's explicit
        # "preserve" applies to the selected scope, including all people.
        if reset:
            self._keep_group=False
        mode="none" if self._keep_group else "defined"
        self.auto_makeup.setCurrentIndex(self.auto_makeup.findData(mode))
        self.keep_color.setChecked(self._keep_group or treatments.get(self._subject()).palette=="none")

    def _original_color_changed(self,*_):
        self._keep_group=self.keep_color.isChecked()
        if self._keep_group:
            self.auto_makeup.setCurrentIndex(self.auto_makeup.findData("none"))
        else:
            neutral=treatments.get(self._subject()).palette=="none"
            mode=beauty.LOOKS[self.look_id].palette if neutral else "defined"
            self.auto_makeup.setCurrentIndex(self.auto_makeup.findData(mode))
        self._options_changed()

    def _palette_changed(self,*_):
        color=self.auto_makeup.currentData()
        self._keep_group=color=="none"
        self.keep_color.setChecked(color=="none" or (treatments.get(self._subject()).palette=="none"
                                                     and color in ("defined","soft")))
        self._options_changed()

    def apply_recommendation(self):
        if self.locked() or not self.doc or self.direction_tab!="full":
            return
        self._browse.pop("full",None)
        self._follow_subject=True
        self.look_id=(self._suggestion or {}).get("id","signature")
        self.form_id="follow"
        self._default_palette()
        self._auto_configure()
        self.apply_auto()

    def _options_changed(self,*_):
        self._auto_configure()
        self._auto_changed()
        self._commit_direction()

    def expand_options(self):
        self._auto_configure()
        self.tabs.widget(2).verticalScrollBar().setValue(0)

    def change_direction_tab(self,key):
        if key in TABS and self._analyzing_direction():
            self._next_direction=key
            self.dir_actions[key].setChecked(True)
            return
        if self.locked() or key not in TABS:
            self.dir_actions[self.direction_tab].setChecked(True)
            return
        self._auto_timer.stop()
        # Remember standalone strengths separately. Changing lip concentration
        # on the makeup page must not weaken every later coordinated preset.
        amounts=(self.auto_shape.number.value(),self.auto_paint.number.value())
        self._amount_by_tab[self.direction_tab]=amounts
        new_shape,new_paint=self._amount_by_tab.get(key,self._amount_by_tab.get("full",amounts))
        self.auto_shape.set_value(new_shape)
        self.auto_paint.set_value(new_paint)
        self.direction_tab=key
        self._display_tools()
        self.dir_actions[key].setChecked(True)
        self.direction_area.setVisible(key in NAMES)
        self.film_quick.setVisible(key=="full")
        self.film_presets_box.setVisible(key=="film")
        self.filters_box.setVisible(key=="filter")
        self.legacy_box.setVisible(key=="classic")
        self.thumbnail_status.setVisible(key in ("film","filter","classic"))
        self.tabs.widget(2).verticalScrollBar().setValue(0)
        self._set_tile_names()
        self._auto_configure()
        self._dir_context=None
        self._dir_dirty=True
        self._refresh_style_thumbnails()
        self._queue_directions()

    def switch_collection(self,group):
        """Filter the six previews. Browsing alone never changes the photo."""
        if self.locked() or self.direction_tab not in ("full","makeup"):
            self.collections[self._browse.get(self.direction_tab,"default")].setChecked(True)
            return
        self._browse[self.direction_tab]=group
        self._auto_configure()

    def _outside_recommendation(self):
        """The collection tabs are for browsing, never for changing treatment."""
        return (self.direction_tab=="full" and self._style_available and self._follow_subject
                and self._browse.get("full","default")!="default"
                and (self._collection()=="men")!=(self._style_route.family=="men"))

    def _sync_collection(self,available):
        tab=self.direction_tab
        visible=available and tab in ("full","makeup")
        self.collection_bar.setVisible(visible)
        if not visible or self.tabs.currentIndex()!=2:
            return
        face=self.portrait.get("face")
        source=self.preview
        if not face or source is None:
            return
        requested=self._subject()
        who=(id(source),batch.person_key(face),self.display_profile.key)
        marker=who,requested
        if marker!=self._family_owner:
            self._shape_revealed=False
            if not self._family_owner or self._family_owner[0]!=who:
                self._tile_frames.clear()
                self._dir_generation+=1
                for tile in self.tiles:
                    tile.set_image(pending=True)
            self._family_owner=marker
            self._browse.clear()
            self._style_route=person_style.direction(source,face,requested)
            self._dir_dirty=True
        button=self.collections["default"]
        paired=tab=="makeup" and not self._follow_subject
        name=("男士" if self.look_id in beauty.MENS_LOOKS else "女士") if paired else self._style_route.title
        title="随当前风格" if paired else "自动推荐" if requested=="auto" else "随人物设定"
        button.setText(title)
        button.setAccessibleName(title)
        button.setToolTip(f"当前推荐{name}风格。{self._style_route.reason}\n可自由浏览其他风格，点击缩略图应用。")
        self._set_tile_names()

    def _collection(self):
        tab=self.direction_tab
        selected=self._browse.get(tab,"default")
        if selected!="default":
            return selected
        if tab=="makeup" and not self._follow_subject and self.look_id in beauty.LOOKS:
            return "men" if self.look_id in beauty.MENS_LOOKS else "women"
        return self._style_route.family

    def _set_tile_names(self):
        tab=self.direction_tab
        if tab not in TILES:
            return
        self.collections[self._browse.get(tab,"default")].setChecked(True)
        male=self._collection()=="men"
        if tab=="full":
            options=beauty.MENS_LOOKS if male else beauty.WOMEN_LOOKS
        elif tab=="makeup":
            options=grooming.PALETTES if male else beauty.WOMEN_PALETTES
        else:
            options=beauty.SHAPES
        for btn,key in zip(self.tiles,options,strict=True):
            title,detail=TILES[tab][key]
            if btn.identity!=key:
                self._dir_dirty=True
                self._dir_generation+=1
                self._dir_guard=None
                btn.identity=key
                btn.setText(title)
                btn.setToolTip(detail)
                btn.setAccessibleName(title)
                btn.setAccessibleDescription(detail)
                btn.set_image(self._tile_frames.get((tab,key)),pending=True)

    def _subject(self):
        if self.portrait.get("face"):
            return self.subject_select.currentData() or "auto"
        return "auto"

    def choose_subject(self,*_):
        """Apply the chosen treatment to this face, retaining other people's edits."""
        if self.locked() or not self.doc or not self.portrait.get("face"):
            self.subject_select.setCurrentIndex(self.subject_select.findData(self.params.get("subject_treatment","auto")))
            return
        self._auto_timer.stop()
        self._follow_subject=True
        self._browse.clear()
        self._suggestion=None
        self.form_id="follow"
        self._default_palette(reset=True)
        self.auto_checks["all_people"].setChecked(False)
        self._dir_dirty=True
        self._auto_configure()
        self.apply_auto()

    def _sync_subject(self):
        face=self.portrait.get("face") or {}
        stored=self.params.get("subject_treatment","auto")
        owner=(self.current_path,tuple(face.get("bbox",())),stored)
        if owner==self._subject_owner:
            return
        changed=self._subject_owner is None or self._subject_owner[:2]!=owner[:2]
        self._subject_owner=owner
        if changed or stored!=self._subject():
            self._auto_timer.stop()
            self.subject_select.setCurrentIndex(self.subject_select.findData(stored))
            self.form_id="follow"
            self._follow_subject=True
            self._suggestion=None
            self._default_palette(reset=True)
            self._dir_dirty=True
            if changed:
                self._last_auto=self._auto_origin=self._last_mix=None
                self._applied_tiles={}

    def _ids(self):
        makeup=self.auto_makeup.currentData() or "none"
        if self.direction_tab=="full" and (self.keep_color.isChecked() or
                (treatments.get(self._subject()).palette=="none" and makeup in ("defined","soft"))):
            makeup="none"
        return beauty.resolve(self.auto_intent.currentData(),self.look_id,self.form_id,makeup)

    def _checked_id(self):
        return dict(zip(NAMES,self._ids())).get(self.direction_tab)

    @staticmethod
    def _look_layer_key(key):
        # Film and creative filters are independently chosen after or before
        # portrait work. They are not produced by auto_pair.
        return key.startswith("film_") or key in ("filter_style","filter_amount")

    @classmethod
    def _same_portrait_edit(cls,left,right):
        return left[1]==right[1] and all(
            left[0].get(key)==right[0].get(key)
            for key in left[0].keys()|right[0].keys() if not cls._look_layer_key(key))

    def _with_current_look(self,snapshot):
        params,state=deepcopy(snapshot)
        params.update({k:deepcopy(v) for k,v in self.params.items() if self._look_layer_key(k)})
        return params,state

    def _mixed(self):
        return bool(self._last_mix and self._last_mix[0] is self._last_auto and
                    self._same_portrait_edit((self.params,self.portrait),self._last_mix[1]))

    def _auto_current(self):
        match=self._last_auto
        return bool(match and match[0] is self.preview and match[1]==self.current_path
                    and (self._same_portrait_edit((self.params,self.portrait),match[3]) or self._mixed()))

    def _remember_direction(self):
        if not self._auto_current():
            return
        # The parameter object survives a photo switch even when detection
        # refreshes the face metadata. A new edit at the same index must not
        # inherit an abandoned redo branch. Keep the same bound as undo.
        params=self.history[self.history_index][0]
        amounts=dict(self._amount_by_tab)
        amounts[self.direction_tab]=(self.auto_shape.number.value(),self.auto_paint.number.value())
        controls=dict(intent=self.auto_intent.currentData(),makeup=self.auto_makeup.currentData(),
                      look=self.look_id,form=self.form_id,follow=self._follow_subject,
                      suggestion=self._suggestion,group=self._keep_group,keep=self.keep_color.isChecked(),
                      person=self.just_person.isChecked(),outline=self.outline_only.isChecked(),
                      checks={k:w.isChecked() for k,w in self.auto_checks.items()},
                      strength=self.balanced_strength.number.value(),amounts=amounts)
        step=DirectionStep((self.current_path,self.doc.source_hash),params,self._last_auto[2:],
                           self._auto_origin,self._last_mix[1:] if self._mixed() else None,
                           self.last_report.get(self.current_path,{}),dict(self._applied_tiles),controls)
        self._direction_history[id(params)]=step
        self._direction_history.move_to_end(id(params))
        if len(self._direction_history)>80:
            self._direction_history.popitem(last=False)

    def _restore_direction_step(self):
        self._auto_timer.stop()
        self._sync_subject()
        params=self.history[self.history_index][0]
        step=self._direction_history.get(id(params))
        if not step or step.params is not params or step.source!=(self.current_path,self.doc.source_hash):
            return
        expected=step.mixed[0] if step.mixed else step.auto[1]
        if not self._same_portrait_edit((self.params,self.portrait),expected):
            return
        self._direction_history.move_to_end(id(params))
        self._auto_origin=step.origin
        self._last_auto=(self.preview,self.current_path,*step.auto)
        self._shape_revealed=False
        self._last_mix=(self._last_auto,*step.mixed) if step.mixed else None
        self._applied_tiles=dict(step.applied)
        self.last_report[self.current_path]=step.report
        c=step.controls
        self.look_id,self.form_id=c["look"],c["form"]
        self._follow_subject,self._suggestion=c["follow"],c["suggestion"]
        self._keep_group=c["group"]
        with QSignalBlocker(self.auto_intent):
            self.auto_intent.setCurrentIndex(self.auto_intent.findData(c["intent"]))
        self.auto_makeup.setCurrentIndex(self.auto_makeup.findData(c["makeup"]))
        self.keep_color.setChecked(c["keep"])
        self.just_person.setChecked(c["person"])
        self.outline_only.setChecked(c["outline"])
        for key,value in c["checks"].items():
            self.auto_checks[key].setChecked(value)
        self._amount_by_tab=dict(c["amounts"])
        amounts=self._amount_by_tab
        shape,paint=amounts.get(self.direction_tab,amounts.get("full",(74,100)))
        self.balanced_strength.set_value(c["strength"])
        self.auto_shape.set_value(shape)
        self.auto_paint.set_value(paint)
        self._dir_dirty=True

    def _show_shape_setting(self):
        self._shape_revealed=True
        self._shape_controls(True)
        self.auto_shape.slider.setFocus(Qt.FocusReason.OtherFocusReason)

    def _shape_controls(self,visible):
        # Display the measured result instead of suggesting a non-zero amount
        # changed protected geometry. Retain the real input for reapplication.
        report=(self.last_report.get(self.current_path) or {}) if self._auto_current() else {}
        m=report.get("measurements",{})
        guarded=bool(visible and self.direction_tab=="full" and report.get("scope")=="full"
                     and report.get("shape") and m.get("portrait_available") and not m.get("shape_ok",True)
                     and not report.get("other_people"))
        if not guarded:
            self._shape_revealed=False
        else:
            from .fit_face import caution
            reason=caution(m)+"，已保留原比例"
            tip=f"{reason}。塑形设定为 {self.auto_shape.number.value():g}，本次未应用。"
            self.shape_reason.setText(reason)
            self.shape_reason.setToolTip(tip)
            self.shape_setting.setAccessibleName("查看塑形设定。"+tip)
            self.shape_setting.setToolTip(tip)
        show=guarded and not self._shape_revealed and not self.more_options.isChecked()
        if self.shape_notice.isHidden()==show:
            self.shape_notice.setVisible(show)
            if report:
                self._set_report_summary(report)
        self.auto_shape.setVisible(visible and not show)
        self.auto_shape.label.setText("塑形设定" if guarded else "塑形力度")

    def _auto_configure(self,*_):
        if not hasattr(self,"tiles_area"):
            return
        tab=self.direction_tab
        full=tab=="full"
        subset=tab in ("shape","makeup")
        face=bool(self.portrait.get("face"))
        intent=self.auto_intent.currentData()
        studio=intent in commercial.INTENTS
        wants=full and self.just_person.isChecked() and face and studio
        portrait=intent!="balance"
        on=(self.auto_checks["include_face"].isChecked() or wants) and portrait
        available=face and (subset or (studio and on))
        self._style_available=available
        self._sync_subject()
        self._sync_collection(available)
        self.subject_select.setVisible(self.tabs.currentIndex()==2 and full and available)
        self.subject_select.setToolTip("智能分型按本张推荐。手动选择优先，按人物保存。\n"+treatments.get(self._subject()).tip)
        self.subject_select.setEnabled(self.balanced_strength.number.value()>0)
        self.dir_bar.setVisible(self.tabs.currentIndex()==2)
        attached=self.tabs.currentIndex()==2 and tab in NAMES
        self.direction_footer.setVisible(attached)
        self.tabs.follow_content(attached)
        self.auto_help.setText("仅修改当前面部的肤质、脸型和妆容。" if wants else DETAIL[intent])
        scope=full and self.more_options.isChecked()
        from .theme import icon
        caption="收起" if scope else "范围"
        if self.more_options.text()!=caption:
            self.more_options.setText(caption)
            self.more_options.setIcon(icon("up" if scope else "chevron"))
        self.dir_empty.setVisible(not available and not scope)
        self.photo_actions.setVisible(bool(full and self.doc and not face and not scope))
        self.dir_empty.setText("导入后自动定位人物" if not self.doc else
                               "本机人像分析不可用，可重新检测或继续手动调整。" if self.analysis_error and not face else
                               "未定位到可靠人脸，可点击下方工具或使用自动调光。" if not face and full else
                               "未定位到可靠人脸，可先重新检测。" if not face else
                               "已选择单独处理方案。切回自然上镜、商业精修、高调柔光或时尚大片即可搭配人像风格。")
        self._fit_preset_tiles()
        self.keep_color.setVisible(face and full and studio and on)
        self.dir_reset.setVisible(self._auto_current())
        self.balanced_strength.setVisible(full)
        self._shape_controls(tab=="shape" or (full and face and on))
        self.auto_paint.setVisible(tab=="makeup" or (full and self.more_options.isChecked() and face and studio))
        self.auto_shape.setEnabled(face and (on or subset))
        self.auto_paint.setEnabled(face and (on or subset) and not (full and self.keep_color.isChecked()))
        self.outline_only.setVisible(tab=="shape" and face)
        self.single_actions.setVisible(subset)
        self.single_actions.setEnabled(face)
        self.only_reset.setText(("复位下颌" if self.outline_only.isChecked() else "原始比例")
                                if tab=="shape" else "卸除妆感")
        self.controls_row.setVisible(full)
        self.action_row.setVisible(full)
        self.auto_group.setVisible(full and self.more_options.isChecked())
        self.auto_checks["include_face"].setEnabled(portrait and not wants)
        self.auto_checks["include_hair"].setEnabled(portrait and not wants)
        self.auto_checks["include_scene"].setEnabled(studio and not wants)
        self.auto_checks["include_light"].setEnabled(not wants)
        self.auto_checks["include_detail"].setEnabled(not wants)
        for key,control in self.auto_checks.items():
            if key!="all_people":
                control.setVisible(not wants)
        self.auto_checks["all_people"].setVisible(len(self.faces)>1)
        hair=portrait and self.auto_checks["include_hair"].isChecked()
        self.auto_checks["all_people"].setEnabled((on or hair) and len(self.faces)>1)
        neutral=treatments.get(self._subject()).palette=="none"
        self.keep_color.setToolTip(
            "当前人物的方案默认保留原妆。其他人物仍按各自方案处理。" if neutral and not self._keep_group
            else "保留所选人物原妆。勾选「所有人物」时，合影中的每个人都不增加妆感。")
        self.auto_makeup.setVisible(face and studio and (neutral or not self.keep_color.isChecked()))
        self.auto_makeup.setEnabled(studio and on and face and (neutral or not self.keep_color.isChecked()))
        self.just_person.setVisible(face)
        self.just_person.setEnabled(studio and face)
        rollback=self._auto_current() and self._last_auto[4]==self._choices()
        review=not rollback and self._outside_recommendation()
        applicable=self.balanced_strength.number.value()>0 and (wants or any(
            w.isChecked() and w.isEnabled() for k,w in self.auto_checks.items() if k!="all_people"))
        self.balanced_button.setEnabled(rollback or review or applicable)
        self.balanced_button.setText("分项微调" if rollback else
                                     "返回推荐" if review else
                                     "自动调光" if full and self.doc and not face else
                                     "应用推荐" if full and available and self._follow_subject else "一键精修")
        glyph="tune" if rollback else "inspect"
        if self.balanced_button.property("glyph")!=glyph:
            self.balanced_button.setIcon(icon(glyph,"#172143",18,hover="#111932"))
            self.balanced_button.setProperty("glyph",glyph)
        self.balanced_button.setAccessibleName(self.balanced_button.text())
        self.balanced_button.setToolTip("按肤质、五官、妆容等分组微调，拖动查看前后差别。" if rollback else
                                       "返回推荐预览，不改变照片。点击缩略图可直接应用当前组的风格。" if review else
                                       "按当前设置分析原片，生成可修改的参数。")
        self._update_selection()
        self._queue_directions()

    def _fit_scope(self):
        """On larger displays, keep the contact sheet while editing scope."""
        scope=self.direction_tab=="full" and self.more_options.isChecked()
        available=self._style_available
        show=available and (not scope or self.height()>=1000)
        self.collection_bar.setVisible(show and self.direction_tab in ("full","makeup"))
        self.tiles_area.setVisible(show)
        self.dir_description.setVisible(show)
        self.enlarge.setVisible(show)
        self.recommend_button.setVisible(self.direction_tab=="full" and show and not self._follow_subject)
        return scope and show

    def _short_directions(self, short):
        # Keep the adjustment and apply controls within reach. The remaining
        # options share the portrait page's existing scroll area.
        content=self.portrait_content
        fixed=self.direction_footer_layout
        if short:
            content.insertWidget(content.indexOf(self.auto_group),self.controls_row)
            content.addWidget(self.film_quick)
            self.action_row.layout().addWidget(self.more_options)
        else:
            fixed.insertWidget(fixed.indexOf(self.action_row),self.controls_row)
            fixed.addWidget(self.film_quick)
            self.controls_row.layout().addWidget(self.more_options)
        self.controls_row.setVisible(self.direction_tab=="full")
        self.film_quick.setVisible(self.direction_tab=="full")
        self.more_options.show()

    def _update_selection(self):
        tab=self.direction_tab
        if tab not in TILES:
            return
        selected=self._checked_id()
        binding=self._applied_tiles if self._auto_current() else {}
        active=binding.get(tab)
        if tab=="shape" and active:
            previous=self._last_auto[4].get("scope")
            if (previous=="outline")!=self.outline_only.isChecked():
                active=None
        if tab=="full" and active and self._last_auto[4]!=self._choices():
            active=None
        # The default look is only a fallback while analysis is running.
        # Do not recommend it or a previous sitter's look on the new photo.
        pending=(tab=="full" and self._follow_subject and self._style_available
                 and not binding and not self._suggestion)
        for b in self.tiles:
            b.preview_only=b.identity==selected and not active and not pending
            b.setChecked(b.identity==active)
            b.update()
        detail=TILES[tab].get(selected,("", "已保留原始比例"))[1]
        if pending:
            detail="正在分析当前人物，也可直接选择风格。"
        if tab=="full" and self._suggestion and self._follow_subject:
            detail=self._suggestion["name"]+"  ·  "+self._suggestion["reason"]
        if tab=="makeup" and selected=="none":
            detail="当前无附加妆感。"
        if tab=="full" and (binding.get("makeup") or binding.get("shape")) and not active:
            form=beauty.SHAPES.get(binding.get("shape"),("原始比例",))[0]
            palette=beauty.PALETTES.get(binding.get("makeup"))
            detail="组合    "+form+"   ·   "+(palette.name if palette else "无附加妆感")
        if tab=="shape" and self.outline_only.isChecked():
            detail="只改 V 形轮廓、下巴宽度和下巴长度。"
        browsing=tab in ("full","makeup") and selected not in {t.identity for t in self.tiles}
        if browsing and self._browse.get(tab,"default")!="default":
            current=TILES[tab].get(active)
            detail=("当前 "+current[0]+"。 " if current else "")+"点击缩略图应用这一组的风格。"
        self.dir_description.setText(detail)
        self.dir_description.setToolTip(detail)
        status="   ·   已应用" if active else "   ·   待选" if self.portrait.get("face") and not self.tiles_area.isHidden() else ""
        if tab=="full" and binding and not active:
            status="   ·   组合"
        title=NAMES[tab]+status
        if tab=="full" and self._follow_subject and self._style_available and not active:
            title="正在分析人像" if pending else "推荐风格   ·   待应用"
        if tab=="full" and not self.dir_reset.isHidden():
            title="已应用" if active else "已组合" if binding else "人像风格"
        if self._mixed() and tab=="full" and active:
            title="已微调"
        if self._outside_recommendation():
            title="浏览风格"
        if tab=="full" and self.doc and not self.portrait.get("face"):
            title="全图调整"
        self.dir_status.setText("精修范围" if tab=="full" and self.more_options.isChecked() else title)
        self._guard_display()

    @staticmethod
    def _active_directions(previous,report):
        # Applied indicators must follow the measured patch, including geometry
        # skipped by the pose guard. Suggested defaults do not get a check mark.
        direction=report.get("direction") or {}
        measurements=report.get("measurements",{})
        if not measurements.get("portrait_available"):
            return {}
        tab=report.get("scope","full")
        if tab=="full":
            return {"full":direction.get("look"),"shape":direction.get("face_preset"),
                    "makeup":direction.get("makeup")} if direction and report["patch"] else {}
        if not report["patch"]:
            return dict(previous)
        current=dict(previous)
        current.pop("full",None)
        if tab in ("shape","outline"):
            current["shape"]=direction.get("face_preset") if report.get("shape") else "none"
        if tab=="makeup":
            current["makeup"]=direction.get("makeup") if direction.get("makeup_strength") else "none"
        return current

    def _choices(self,option=None):
        tab=self.direction_tab if self.direction_tab in NAMES else "full"
        look=self.look_id
        shape=self.form_id
        palette=self.auto_makeup.currentData() or "defined"
        intent=self.auto_intent.currentData()
        # A preview can finish while export has temporarily disabled the
        # inspector. Only the local settings determine the applied recipe.
        options={k:w.isChecked() and w.isEnabledTo(self.auto_group) for k,w in self.auto_checks.items()}
        if tab=="full" and self.just_person.isChecked() and self.just_person.isEnabledTo(self.controls_row):
            options.update(include_face=True,include_light=False,include_scene=False,include_detail=False,include_hair=False)
        if tab!="full":
            intent="cover"
            options.update(include_face=True,include_light=False,include_scene=False,include_detail=False,
                           include_hair=False,all_people=False)
        if option:
            if tab=="full":
                look,shape,palette=option,"follow","defined"
            elif tab=="shape":
                shape=option
            else:
                palette=option
        if tab=="full" and intent in commercial.INTENTS:
            if self._keep_group:
                palette="none"
            if self._follow_subject and not option:
                look="per_photo"
        options.update(intent=intent,look=look,face_preset=shape,makeup=palette,subject=self._subject(),
                       strength=self.balanced_strength.number.value() if tab=="full" else 100.,
                       shape=self.auto_shape.number.value() if self.auto_shape.isEnabledTo(self.direction_footer) else 0.,
                       makeup_strength=self.auto_paint.number.value(),
                       scope="outline" if tab=="shape" and self.outline_only.isChecked() else tab)
        return options

    def _baseline(self,scope):
        if not self._auto_current():
            return self.snapshot()
        old=self._last_auto[4]["scope"]
        if scope=="full" and self._auto_origin is not None:
            return self._with_current_look(self._auto_origin)
        if old==scope:
            return self._with_current_look(self._last_auto[2])
        return self.snapshot()

    def click_direction(self,index):
        if self.locked() or not self.doc or not self.portrait.get("face"):
            self._update_selection()
            return
        tile=self.tiles[index]
        if tile.error:
            self.statusBar().showMessage(tile.error,5500)
            self._update_selection()
            return
        selected=tile.identity
        if self.direction_tab=="full":
            self._follow_subject=False
            self.look_id=selected
            self.form_id="follow"
            self._default_palette()
        elif self.direction_tab=="shape":
            self.form_id=selected
        else:
            self._keep_group=False
            self.keep_color.setChecked(False)
            self.auto_makeup.setCurrentIndex(self.auto_makeup.findData(selected))
        self._update_selection()
        self.apply_auto()

    def neutral_direction(self):
        if self.direction_tab=="shape":
            self.form_id="none"
        else:
            self._keep_group=True
            self.keep_color.setChecked(True)
            self.auto_makeup.setCurrentIndex(self.auto_makeup.findData("none"))
        self.apply_auto()

    def detail_direction(self):
        name="脸型" if self.direction_tab=="shape" else "妆容"
        self.tabs.setCurrentIndex(5)
        self.subnav_buttons[name].click()
        self.tabs.widget(5).verticalScrollBar().setValue(0)

    def run_direction(self):
        if self._auto_current() and self._last_auto[4]==self._choices():
            self.adjust_direction()
        elif self._outside_recommendation():
            self.more_options.setChecked(False)
            self.switch_collection("default")
            self.tabs.widget(2).verticalScrollBar().setValue(0)
        else:
            self.apply_auto()

    def adjust_direction(self):
        from .mix_ui import Breakdown
        if self.locked() or not self._auto_current():
            return
        report=self.last_report.get(self.current_path)
        if not report:
            return
        self._auto_timer.stop()
        expected=self.snapshot()
        path=self.current_path
        dlg=Breakdown(self,self._with_current_look(self._last_auto[2]),report)
        accepted=dlg.exec()==QDialog.DialogCode.Accepted
        values=dlg.mix.resolve()
        target=dlg.jump
        dlg.deleteLater()
        if not accepted or self.locked() or self.current_path!=path or self.snapshot()!=expected:
            return
        if values!=self.params:
            self.params=values
            self._last_mix=((self._last_auto,self.snapshot(),dict(dlg.mix.amounts))
                            if not self._same_portrait_edit(self.snapshot(),self._last_auto[3]) else None)
            self._sync_controls()
            self.commit()
            self.request_render()
        if target in self.controls:
            self.focus_control(target)

    def restore_direction(self):
        if self.locked() or not self._auto_current():
            return
        self._auto_timer.stop()
        self.params,self.portrait=self._with_current_look(self._auto_origin or self._last_auto[2])
        self._last_auto=self._auto_origin=self._last_mix=None
        self._applied_tiles={}
        self.last_report.pop(self.current_path,None)
        self._sync_controls()
        self.commit()
        self.request_render()

    def _auto_changed(self,*_):
        if self.syncing or self.locked():
            return
        # A zero-strength preview has to restore the original session values.
        # It should not silently move a treatment to a different face.
        if self.direction_tab=="full":
            self.subject_select.setEnabled(self.balanced_strength.number.value()>0)
            if self.balanced_strength.number.value()==0 or not self.balanced_button.isEnabled():
                self._auto_configure()
        self._dir_dirty=True
        self._queue_directions()
        if ((self._auto_current() and self.direction_tab=="full")
                or (self.direction_tab in ("shape","makeup") and self.portrait.get("face"))):
            self._auto_timer.start()
            self._queue_direction_drag()
        elif self.direction_tab=="full" and self._drag_session:
            self.statusBar().showMessage("调整风格预览，点击应用后更新照片。",3500)

    def _queue_direction_drag(self):
        session=self._drag_session
        controls=(self.balanced_strength.slider,self.auto_shape.slider,self.auto_paint.slider)
        if (not session or session.slider not in controls or not session.slider.isSliderDown()
                or self.display_revision!=self.revision):
            return
        session.direction=self.direction_tab
        if not session.matches(self.canvas,self.preview):
            self._preview_state("松开后应用精修")
            return
        # Coalesce pointer events. A short click needs only the final pass.
        session.direction_pending=True
        if not self.timer.isActive() and not self.active_job:
            self.timer.start(32)
        if self.canvas.interaction is None:
            self._preview_state("正在预览精修力度")

    def _direction_drag_job(self,session):
        # The worker only sees a copy of the choices and the original
        # baseline. Release is the sole writer of parameters and history.
        session.direction_pending=False
        if (session.direction!=self.direction_tab or not session.slider.isSliderDown()
                or not session.matches(self.canvas,self.preview) or self.display_revision!=self.revision):
            return
        options=self._choices()
        baseline=self._baseline(options["scope"])
        faces=deepcopy(self.faces)
        profile,clipping=self.display_profile,self.clipping
        revision=self.revision
        cache=self.render_cache
        def cancelled():
            return (self._disposed or self._drag_session is not session or self.jobs or self.needs_render
                    or self.revision!=revision or session.owner is not self.preview
                    or self.direction_tab!=session.direction or getattr(self,"_loading_path",None) is not None)
        def precise(doc,p,state):
            # Same serial worker and mask as the main preview. Reuse only
            # fully rendered stages with matching document and signatures.
            mask=self._cached_mask(doc,state,p,False)
            return engine.render_with_alpha(doc,p,portrait_mask=mask,portrait_state=state,
                                            cancel_check=cancelled,cache=cache)
        def work():
            try:
                if cancelled():
                    return
                p,state,_=batch.auto_pair(session.owner,*baseline,faces,**options)
                if not cancelled():
                    return session.portrait(p,state,profile,clipping,cancelled,precise)
            except (OSError,ValueError,RuntimeError,MemoryError):
                # The authoritative analysis on release handles diagnostics.
                return
        def show(patch):
            if (cancelled() or not session.matches(self.canvas,self.preview)
                    or profile is not self.display_profile or clipping!=self.clipping):
                return
            self.canvas.set_feedback(patch)
            self.canvas.edit_ready=patch is None
            self._preview_state("快速预览 · 松开后应用" if patch else "松开后应用精修")
        self._start_worker("render",work,show,"正在预览精修力度")

    def _commit_direction(self):
        # Mouse release, Return and double-click reset must win over the
        # debounce timer. Otherwise a fast switch or export gets old pixels.
        if self._auto_timer.isActive():
            self._auto_timer.stop()
            self._repeat_if_current()

    def _analyzing_direction(self):
        return ((self.active_job is not None and self.active_job[0].kind=="analysis")
                or any(job[0]=="analysis" for job in self.jobs))

    def _finish_direction(self):
        key,self._next_direction=self._next_direction,None
        if key is not None:
            self.change_direction_tab(key)

    def _repeat_if_current(self):
        if (self.locked() or self.direction_tab not in NAMES or not self.doc
                or self.tabs.currentIndex()!=2 or self.workspace_stack.currentIndex()!=1):
            return
        if self.direction_tab=="full" and not self._auto_current():
            return
        if any(ctrl.slider.isSliderDown() for ctrl in (self.balanced_strength,self.auto_shape,self.auto_paint)):
            self._auto_timer.start()
            return
        if (self.direction_tab!="full" or self.balanced_button.isEnabled() or
                (self._auto_current() and self.balanced_strength.number.value()==0)):
            self.apply_auto()

    def apply_auto(self):
        if self.locked() or self.doc is None:
            return
        self._auto_timer.stop()
        self.commit()
        choices=self._choices()
        if self._auto_current() and self._last_auto[4]==choices:
            self._auto_configure()
            return
        if not self._auto_current():
            self._auto_origin=self.snapshot()
        baseline=self._baseline(choices["scope"])
        previous=dict(self._applied_tiles) if self._auto_current() else {}
        doc=self.preview
        faces=deepcopy(self.faces)
        def work():
            return batch.auto_pair(doc,*baseline,faces,**choices)
        def done(result):
            self.params,self.portrait,report=result
            self._last_mix=None
            self._last_auto=(doc,self.current_path,baseline,self.snapshot(),choices)
            self._applied_tiles=self._active_directions(previous,report)
            if choices["scope"]=="full" and self._follow_subject and report.get("recommendation"):
                self._suggestion=report["recommendation"]
                self.look_id=self._suggestion["id"]
            self.last_report[self.current_path]=report
            self.mask_check.setChecked(False)
            self._sync_controls()
            self.commit()
            self.request_render()
            if choices["scope"]=="full" and report.get("patch",{}).get("hair_silk"):
                self._proof_revision=self.revision
        self.queue_job("analysis",work,done,"正在计算精修参数…")

    def _directions_visible(self):
        return bool(self.thumbnails_active and self.doc and self.direction_tab in TILES
                    and self.portrait.get("face") and not self.tiles_area.isHidden()
                    and not self.thumbnail_closing and not self._disposed)

    def _queue_directions(self):
        if not hasattr(self,"tiles"):
            return
        if not self._directions_visible():
            self._dir_timer.stop()
            self._dir_generation+=1
            self._dir_context=None
            self._dir_requests=[]
            return
        if not self._dir_dirty and self._dir_context is not None:
            self._dir_timer.start(50)
            return
        self._dir_dirty=True
        self._guard_display()
        self._dir_generation+=1
        self.enlarge.setEnabled(False)
        self._dir_timer.start(120)

    def _sync_direction_requests(self):
        tab=self.direction_tab
        options=[self._choices(t.identity) for t in self.tiles]
        baseline=self._baseline(options[0]["scope"])
        source=(self._thumbnail_source(),self.display_profile.key)
        context=self._thumbnail_digest((source,tab,baseline,options))
        if context!=self._dir_context:
            self._dir_context=context
            self._dir_generation+=1
            self._dir_requests=[((context,i),opt) for i,opt in enumerate(options)]
            self._dir_errors.clear()
            self._dir_guard=None
            self.contour_photo.clear()
            self._dir_baseline=baseline
            for tile in self.tiles:
                # A parameter change must not blank the last complete pass.
                # The memo belongs to this exact source, person and display.
                tile.set_image(self._tile_frames.get((tab,tile.identity)),pending=True)
                tile.setToolTip(tile.accessibleDescription())
        self._dir_dirty=False
        self._apply_direction_cache()

    def _apply_direction_cache(self):
        ready=failed=0
        for tile,(key,_) in zip(self.tiles,self._dir_requests):
            if key in self._dir_cache:
                ready+=1
                thumb,suggestion=self._dir_cache[key]
                tile.set_image(thumb)
                self._tile_frames[(self.direction_tab,tile.identity)]=thumb
                if suggestion and self.direction_tab=="full":
                    self._suggestion=suggestion
                    if self._follow_subject:
                        self.look_id=suggestion["id"]
                self._dir_cache.move_to_end(key)
            elif key in self._dir_errors:
                failed+=1
                msg=self._dir_errors[key]
                tile.set_image(error=msg)
                tile.setToolTip(msg)
        self.enlarge.setEnabled(ready==6)
        self._update_selection()
        if ready+failed<6:
            # Keep the recommendation, applied or mixed state legible as
            # the other previews load, including on short toolbars.
            progress=self.dir_status.text()+f"    {ready} / 6"
            if self.dir_status.fontMetrics().horizontalAdvance(progress)<=self.dir_status.contentsRect().width():
                self.dir_status.setText(progress)
        elif failed and not ready and not self._dir_guard:
            self.dir_status.setText("预览不可用")
            self.dir_description.setText(next(iter(self._dir_errors.values()))[:64])

    def _start_directions(self):
        if self._dir_job is not None or not self._directions_visible():
            return
        if (self._preview_busy() or self._auto_timer.isActive()
                or self.timer.isActive() or self.refine_timer.isActive()):
            self._dir_timer.start(120)
            return
        if self._dir_dirty or self._dir_context is None:
            self._sync_direction_requests()
        missing=[(key,opts) for key,opts in self._dir_requests if key not in self._dir_cache and key not in self._dir_errors]
        if not missing:
            return
        from .ui import Job
        current=self._checked_id()
        key,options=next((pair for pair in missing if self.tiles[pair[0][1]].identity==current),missing[0])
        master=self.preview
        profile=self.display_profile
        baseline=self._dir_baseline
        faces=deepcopy(self.faces)
        session=self._dir_generation
        edge=preview_edge(master,baseline[1]["face"],self.devicePixelRatioF())
        if (not self._dir_buffer or self._dir_buffer[0] is not master or self._dir_buffer[1]!=edge):
            self._dir_buffer=(master,edge,engine.prepare_preview(master,edge),
                              PreviewCache(max_bytes=15*1024**2,extra_bytes=42*1024**2))
        _,_,proxy,cache=self._dir_buffer
        def cancelled():
            return (session!=self._dir_generation or master is not self.preview or
                    self._disposed or self.thumbnail_closing or not self.thumbnails_active
                    or self._preview_busy())
        def work():
            if cancelled():
                raise engine.RenderCancelled()
            return _example(proxy,master,cache,baseline,faces,options,profile,cancelled,suggest=True)
        job=Job("direction",work)
        self._dir_job=(job,session,key)
        job.signals.result.connect(self._direction_ready)
        self.thumbnail_pool.start(job)

    def _direction_ready(self,kind,pic,error):
        if not self._dir_job:
            return
        job,generation,key=self._dir_job
        self._dir_job=None
        if not self._directions_visible():
            return
        if generation==self._dir_generation:
            if error and error[0]!="cancelled":
                self._dir_errors[key]=error[0]
            elif not error and isinstance(pic,ContourNote):
                self._dir_guard=pic
                scale=self.devicePixelRatioF()
                size=round(96*scale)
                photo=QPixmap.fromImage(pic.crop).scaled(size,size,Qt.AspectRatioMode.KeepAspectRatio,
                                                         Qt.TransformationMode.SmoothTransformation)
                photo.setDevicePixelRatio(scale)
                self.contour_photo.setPixmap(photo)
                self._dir_errors.update((other,pic.reason) for other,_ in self._dir_requests)
            elif not error and pic is not None:
                self._dir_cache[key]=pic
                while len(self._dir_cache)>48:
                    self._dir_cache.popitem(last=False)
            self._apply_direction_cache()
        self._dir_timer.start(14)

    def direction_dialog(self):
        if self.locked() or not self._directions_visible() or any(t.thumbnail is None for t in self.tiles):
            return
        from .look_review import LookReview
        dlg=LookReview(self)
        answer=dlg.exec()
        dlg.deleteLater()
        if 10<=answer<16:
            self.click_direction(answer-10)
