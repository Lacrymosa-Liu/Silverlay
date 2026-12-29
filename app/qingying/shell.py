"""Main-window composition. Layout and actions are separate from editing logic."""
from __future__ import annotations

from PySide6.QtCore import QEvent,Qt,QSize
from PySide6.QtWidgets import (QButtonGroup,QCheckBox,QFrame,QHBoxLayout,QLabel,QLineEdit,QMenu,QPushButton,QScrollArea,QSizePolicy,
                               QSlider,QStackedWidget,QTabWidget,QToolButton,QVBoxLayout,QWidget)
from . import theme
from .canvas import PhotoCanvas
from .studio_theme import icon,logo
from .gallery import PhotoView,Rating,Survey


def box(name,vertical=False,margins=(0,0,0,0),gap=0):
    widget=QWidget()
    widget.setObjectName(name)
    layout=(QVBoxLayout if vertical else QHBoxLayout)(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return widget,layout


def label(text,style="muted"):
    w=QLabel(text)
    w.setObjectName(style)
    w.setTextFormat(Qt.TextFormat.PlainText)
    return w


class SourceCaption(QLabel):
    """Keep the filename extension legible on a narrow editing toolbar."""
    def __init__(self):
        super().__init__()
        self.setObjectName("fileInfo")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText("未打开照片")

    def setText(self,text):
        self.full=text
        self.setAccessibleName(text)
        self._fit()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        text=self.full
        width=self.contentsRect().width()
        metrics=self.fontMetrics()
        if metrics.horizontalAdvance(text)>width:
            order,sep,name=text.partition("    ")
            if sep and order.isdigit():
                text=name
        # The shot number is usually at the end, next to the file type.
        super().setText(metrics.elidedText(text,Qt.TextElideMode.ElideLeft,width))


class InspectorPages(QTabWidget):
    """Let portrait actions follow their content, staying pinned on short screens."""
    _anchor = None

    def follow_content(self, enabled):
        body = self.currentWidget().widget() if enabled else None
        if body is self._anchor:
            return
        if self._anchor is not None:
            self._anchor.removeEventFilter(self)
        else:
            self._full_height = self.maximumHeight()
        self._anchor = body
        if body is None:
            self.setMaximumHeight(self._full_height)
        else:
            body.installEventFilter(self)
            self._fit_body()

    def eventFilter(self, watched, event):
        if watched is self._anchor and event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize,
                                                       QEvent.Type.Show):
            self._fit_body()
        return super().eventFilter(watched, event)

    def _fit_body(self):
        body = self._anchor
        layout = body.layout()
        height = layout.totalHeightForWidth(body.width())
        if height < 0:
            height = layout.sizeHint().height()
        # Extra separation above the strength controls is expendable on
        # a laptop. The scroll area can shrink under the content height.
        limit = max(height, layout.minimumSize().height()) + 8
        if limit != self.maximumHeight():
            self.setMaximumHeight(limit)


def button(text,action=None,glyph=None,style="quiet",tip=None,check=False):
    w=QPushButton(text)
    w.setObjectName(style)
    w.setCheckable(check)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    if action is not None:
        w.clicked.connect(lambda _=False:action())
    if glyph:
        if style=="primary":
            w.setIcon(icon(glyph,"#172143",18,hover="#111932"))
        else:
            w.setIcon(icon(glyph,"#C3C6CF",18,theme.ACCENT))
        w.setIconSize(QSize(17,17))
    if tip:
        w.setToolTip(tip)
    w.setAccessibleName(tip or text or glyph or "操作")
    return w


def tool(glyph,action,tip,check=False):
    b=button("",action,glyph,"icon",tip,check)
    b.setFixedSize(30,28)
    return b


def separator(height=18):
    s=QFrame()
    s.setObjectName("line")
    s.setFixedSize(1,height)
    return s


def hline():
    w=QFrame()
    w.setObjectName("line")
    w.setFixedHeight(1)
    return w


class SideScroll(QScrollArea):
    def __init__(self, content, width, name):
        super().__init__()
        self.setObjectName(name)
        self.setWidgetResizable(True)
        self.setFixedWidth(width)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidget(content)


class ToolRail(SideScroll):
    """Keep the film and portrait switches within reach after visiting History."""
    def __init__(self, content):
        super().__init__(content, 60, "toolRail")
        self.buttons = content.findChildren(QToolButton)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        layout = self.widget().layout()
        room = self.viewport().height()
        # Use the actual viewport. Status bar and window chrome vary with DPI.
        gap, margin = (3, 6) if room >= 600 else (2, 4)
        lines = layout.count() - len(self.buttons) - 1  # exclude the final stretch
        room -= margin*2 + lines + (len(self.buttons)+lines-1)*gap
        row = max(28, min(53, room//len(self.buttons)))
        beside = row < 46
        style = Qt.ToolButtonStyle.ToolButtonTextBesideIcon if beside else Qt.ToolButtonStyle.ToolButtonTextUnderIcon
        px = 16 if beside else 19 if row < 49 else 21
        layout.setContentsMargins(1, margin, 1, margin)
        layout.setSpacing(gap)
        for b in self.buttons:
            b.setToolButtonStyle(style)
            b.setIconSize(QSize(px, px))
            b.setFixedSize(56 if beside else 48, row)


def topbar(o,parent):
    w,row=box("topbar",margins=(16,0,14,0),gap=7)
    o.topbar=w
    parent.addWidget(w)
    w.setFixedHeight(52)
    mark=label("")
    mark.setPixmap(logo(31))
    row.addWidget(mark)
    o.brand_en=label("Silverlay","brand")
    row.addWidget(o.brand_en)
    row.addSpacing(9)
    row.addWidget(separator())
    o.project_button=button("未命名项目",o.project_menu,None,tip="项目、配方与最近打开的文件")
    o.project_button.setMaximumWidth(182)
    row.addWidget(o.project_button)
    o.project_drop=tool("chevron",o.project_menu,"项目菜单")
    o.project_drop.setFixedWidth(20)
    row.addWidget(o.project_drop)
    row.addStretch(1)
    o.mode_buttons=[]
    o.work_group=QButtonGroup(o)
    for i,(name,key) in enumerate((("图库","G"),("精修","E"),("对照","C"))):
        b=button(name,lambda i=i:o.set_workspace(i),style="workspace",tip=name+"  "+key,check=True)
        b.setFixedHeight(51)
        b.setMinimumWidth(75)
        o.mode_buttons.append(b)
        o.work_group.addButton(b,i)
        row.addWidget(b)
    row.addStretch(1)
    o.focus_button=button("专注",lambda:o.set_focus_view(True),"expand",tip="隐藏编辑面板，专注查看照片  F11")
    row.addWidget(o.focus_button)
    o.search_button=button("搜索工具    Ctrl F",o.search_tools,"search","search","在全部参数和工具中查找  Ctrl+F")
    row.addWidget(o.search_button)
    o.open_button=button("导入",o.open_dialog,"in","quiet","导入照片  Ctrl+O")
    row.addWidget(o.open_button)
    o.save_button=tool("save",o.save_whole_project,"保存整个项目  Ctrl+S")
    row.addWidget(o.save_button)
    o.queue_button=tool("queue",o.show_queue,"处理队列")
    row.addWidget(o.queue_button)
    o.export_separator=separator()
    row.addWidget(o.export_separator)
    row.addSpacing(3)
    o.export_button=button("导出",o.export_dialog,"export","primary","导出  Ctrl+Shift+E")
    row.addWidget(o.export_button)
    o.home_help=button("快捷键与本地组件",o.about_dialog)
    row.addWidget(o.home_help)


def toolbar(o,parent):
    tools,row=box("canvasbar",margins=(10,4,10,4),gap=3)
    o.canvas_toolbar=tools
    parent.addWidget(tools)
    tools.setFixedHeight(42)
    o.fit_button=tool("frame",lambda:o.canvas.set_native(False),"适合窗口  F",True)
    o.fit_button.setChecked(True)
    o.zoom_label=button("—",o.zoom_menu,tip="缩放比例")
    o.zoom_label.setFixedWidth(54)
    o.native_button=button("100%",lambda:o.canvas.set_native(True),style="quiet",tip="以原始分辨率检查细节  Z",check=True)
    o.native_button.setFixedWidth(51)
    o.face_zoom_button=tool("detailFace",o.inspect_person,"查看当前人物细节，再按一次恢复视图  D",True)
    o.face_zoom_button.setEnabled(False)
    for w in (o.fit_button,o.zoom_label,o.native_button,o.face_zoom_button,separator()):
        row.addWidget(w)
    o.toolbar_tools={}
    for key,glyph,tip,fn,check in (
        ("pan","pan","抓手  H",lambda:o.activate_tool(0),True),
        ("grid","grid","三分参考线",o.toggle_grid,True),
        ("crop","crop","裁剪、旋转与校平  R",o.edit_frame,False),
        ("heal","heal","修复画笔  J",lambda:o.activate_tool(3),True),
        ("clone","stamp","仿制图章  S",lambda:o.activate_tool(4),True),
        ("mask","mask","局部调整蒙版  M",o.edit_masks,False),
        ("push","liquify","液化  L",lambda:o.activate_tool(9),True),
        ("picker","picker","白平衡取样  I",o.pick_white,True)):
        b=tool(glyph,fn,tip,check)
        o.toolbar_tools[key]=b
        row.addWidget(b)
    o.tools_more=tool("dots",None,"更多工具")
    o.hidden_tools=QMenu(o.tools_more)
    o.tools_more.setMenu(o.hidden_tools)
    def update_menu():
        o.hidden_tools.clear()
        for source in o.toolbar_tools.values():
            if not source.isHidden():
                continue
            action=o.hidden_tools.addAction(source.icon(),source.toolTip())
            action.setEnabled(source.isEnabled())
            action.setCheckable(source.isCheckable())
            action.setChecked(source.isChecked())
            action.triggered.connect(lambda _=False,b=source:b.click())
    o.hidden_tools.aboutToShow.connect(update_menu)
    o.tools_more.hide()
    row.addWidget(o.tools_more)
    row.addStretch(1)
    o.undo_button=tool("undo",o.undo,"撤销  Ctrl+Z")
    o.redo_button=tool("redo",o.redo,"重做  Ctrl+Shift+Z")
    o.reset_button=tool("reset",o.reset,"复位当前照片的所有调整，可撤销")
    for b in (o.undo_button,o.redo_button,o.reset_button,separator()):
        row.addWidget(b)
    o.before_button=button("原图",tip="按住查看调整前的照片  \\")
    o.before_button.pressed.connect(lambda:o._show_before(True))
    o.before_button.released.connect(lambda:o._show_before(False))
    row.addWidget(o.before_button)
    o.compare_button=button("对比",o._toggle_compare,"compare",tip="前后对比  Y  ·  拖动分割线或按 [ ] 移动，双击分割线居中",check=True)
    row.addWidget(o.compare_button)
    o.exit_focus=button("退出专注   Esc",lambda:o.set_focus_view(False),"expand","normal")
    o.exit_focus.hide()
    row.addWidget(o.exit_focus)
    o.tool_status,ts=box("canvasbar",margins=(14,3,14,3),gap=6)
    o.tool_hint=label("","accent")
    o.tool_hint.setWordWrap(True)
    ts.addWidget(o.tool_hint,1)
    ts.addWidget(button("完成",o.finish_tool,style="quiet"))
    parent.addWidget(o.tool_status)
    o.tool_status.hide()


def gallery(o,combo):
    w,row=box("library")
    left,col=box("panelbar",True,(15,20,15,16),6)
    o.gallery_tools=SideScroll(left,202,"galleryTools")
    row.addWidget(o.gallery_tools)
    col.addWidget(label("项目照片","sectionTitle"))
    col.addSpacing(10)
    o.facets={}
    o.facet_group=QButtonGroup(o)
    for k,t,ic in (("all","全部照片","library"),("keep","留用","flag"),("reject","排除","reject"),
                   ("edited","已调整","inspect"),("raw","RAW 原片","stack"),("problem","需要检查","circle")):
        b=button(t,lambda k=k:o.apply_filter(k),ic,"facet",check=True)
        o.facets[k]=b
        col.addWidget(b)
        o.facet_group.addButton(b)
    col.addSpacing(6)
    col.addWidget(hline())
    col.addSpacing(6)
    col.addWidget(label("照片来源","sectionTitle"))
    o.folder_list=combo()
    o.folder_list.addItem("全部文件夹","")
    o.folder_list.setMinimumWidth(0)
    o.folder_list.setMaximumWidth(172)
    o.folder_list.currentIndexChanged.connect(o.filter_photos)
    col.addWidget(o.folder_list)
    col.addWidget(button("导入文件夹",o.open_folder,"folderadd","facet"))
    o.pairs.sidebar(col)
    o.proof_button=button("客户选片",o.client_menu,"proof","facet","制作离线选片册或读取客户选择")
    col.addWidget(o.proof_button)
    def xmp_transfer():
        from .xmp_panel import review_selection
        review_selection(o)
    o.xmp_button=button("XMP 星级与色标",xmp_transfer,"metadata","facet",
                        "为选中的相机 RAW 读取或新建 XMP 选片标记")
    col.addWidget(o.xmp_button)
    col.addStretch(1)
    o.library_info=label("","count")
    o.library_info.setWordWrap(True)
    col.addWidget(o.library_info)
    col.addWidget(button("打开项目",o.open_studio_dialog,"open","facet"))
    body,main=box("galleryMain",True,(14,12,14,5),6)
    row.addWidget(body,1)
    top,actions=box("galleryHeader",margins=(4,0,4,4),gap=10)
    o.library_title=label("全部照片","largeTitle")
    actions.addWidget(o.library_title)
    o.library_count=label("")
    actions.addWidget(o.library_count)
    actions.addStretch(1)
    o.culling_button=button("智能选片",o.culling_dialog,"auto","normal","本地检查对焦、曝光与近似照片  Ctrl+Shift+K")
    actions.addWidget(o.culling_button)
    o.filter_text=QLineEdit()
    o.filter_text.setObjectName("search")
    o.filter_text.setPlaceholderText("搜索文件名或备注")
    o.filter_text.setClearButtonEnabled(True)
    o.filter_text.setMaximumWidth(185)
    o.filter_text.textChanged.connect(o.filter_photos)
    actions.addWidget(o.filter_text)
    o.sort_combo=combo()
    for t,k in (("导入顺序","import"),("文件名","name"),("星级优先","rating"),("色标分组","label"),("留用优先","flag")):
        o.sort_combo.addItem(t,k)
    o.sort_combo.currentIndexChanged.connect(o.sort_photos)
    actions.addWidget(o.sort_combo)
    o.tile_slider=QSlider(Qt.Orientation.Horizontal)
    o.tile_slider.setRange(148,392)
    o.tile_slider.setValue(245)
    o.tile_slider.setFixedWidth(88)
    o.tile_slider.setToolTip("调整缩略图大小")
    o.tile_slider.valueChanged.connect(o.tile_size)
    actions.addWidget(o.tile_slider)
    actions.addWidget(button("逐张精修",o.batch_auto_dialog,"auto","primary","为选中照片分别分析并生成可调节参数"))
    main.addWidget(top)
    o.gallery=PhotoView(o,True)
    main.addWidget(o.gallery,1)
    return w


def filmstrip(o,combo):
    w,col=box("stripbar",True,(0,0,0,0),0)
    bar,row=box("pickerbar",margins=(10,4,10,4),gap=5)
    o.strip_actions=row
    bar.setFixedHeight(38)
    o.strip_add=tool("plus",o.open_dialog,"添加照片  Ctrl+O")
    row.addWidget(o.strip_add)
    o.filter_combo=combo()
    o.filter_combo.setFixedWidth(107)
    for t,k in (("全部照片","all"),("留用","keep"),("未标记","none"),("未排除","usable"),("排除","reject"),
                ("已调整","edited"),("RAW 原片","raw"),("需要检查","problem")):
        o.filter_combo.addItem(t,k)
    for i in range(5,0,-1):
        o.filter_combo.addItem(f"{i} 星及以上",f"rating{i}")
    from .catalog import LABELS
    for i,t in enumerate(LABELS[1:],1):
        o.filter_combo.addItem(t+"色标",f"label{i}")
    o.filter_combo.currentIndexChanged.connect(o.filter_photos)
    row.addWidget(o.filter_combo)
    row.addSpacing(3)
    o.select_button=QCheckBox("全选  0 / 0")
    o.select_button.setTristate()
    o.select_button.setObjectName("selectVisible")
    o.select_button.setCursor(Qt.CursorShape.PointingHandCursor)
    o.select_button.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Fixed)
    o.select_button.clicked.connect(lambda _:o.select_visible())
    row.addWidget(o.select_button)
    row.addSpacing(4)
    row.addWidget(separator())
    o.keep_button=tool("flag",lambda:o.toggle_flag("keep"),"留用  P",True)
    o.reject_button=tool("reject",lambda:o.toggle_flag("reject"),"排除  X",True)
    row.addWidget(o.keep_button)
    row.addWidget(o.reject_button)
    o.rating=Rating()
    o.rating.changed.connect(lambda v:o.mark_photos("rating",v))
    row.addWidget(o.rating)
    o.color_button=tool("circle",o.label_menu,"色标  6–9")
    row.addWidget(o.color_button)
    row.addSpacing(5)
    row.addWidget(separator())
    o.file_info=SourceCaption()
    o.file_info.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
    row.addWidget(o.file_info,1)
    row.addWidget(o.pairs.switch_button())
    o.photo_info=label("","hint")
    o.photo_info.setSizePolicy(QSizePolicy.Policy.Maximum,QSizePolicy.Policy.Preferred)
    o.photo_info.setMaximumWidth(340)
    row.addWidget(o.photo_info)
    o.show_strip=tool("chevron",o.toggle_strip,"收起或展开照片栏")
    row.addWidget(o.show_strip)
    col.addWidget(bar)
    o.filmstrip=PhotoView(o,False)
    o.filmstrip.currentRowChanged.connect(o._switch_photo)
    col.addWidget(o.filmstrip)
    o.strip_panel=w
    return w


def build(o):
    from .ui import ScrollComboBox,Histogram
    from .welcome import welcome
    root,outer=box("root",True)
    o.setCentralWidget(root)
    topbar(o,outer)
    # Two equal navigation destinations and a multi-frame comparison view.
    o.workspace_stack=QStackedWidget()
    # A hidden gallery or welcome page must not impose its size on the editor.
    o.workspace_stack.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
    outer.addWidget(o.workspace_stack,1)
    o.workspace_stack.addWidget(gallery(o,ScrollComboBox))
    editor,body=box("editor")
    o.workspace_stack.addWidget(editor)
    compare,sv=box("survey",True)
    cmpbar,h=box("canvasbar",margins=(14,4,14,4),gap=8)
    o.survey=Survey(o)
    o.survey_title=label("联动对照","sectionTitle")
    h.addWidget(o.survey_title)
    h.addWidget(label("滚轮联动缩放，拖动平移，双击照片精修"))
    h.addStretch()
    h.addWidget(button("适合窗口",o.survey.reset_view,"frame"))
    sv.addWidget(cmpbar)
    sv.addWidget(o.survey,1)
    o.workspace_stack.addWidget(compare)
    o.editor_left,lv=box("imagearea",True)
    body.addWidget(o.editor_left,1)
    o.canvas=PhotoCanvas()
    o.canvas.setMinimumHeight(144)
    toolbar(o,lv)
    o.canvas.zoom_changed.connect(o._zoom_changed)
    o.canvas.stroke_finished.connect(o._stroke)
    o.canvas.spot_finished.connect(o.finish_spot)
    o.canvas.liquify_finished.connect(lambda s:o._manual_record("liquify",s))
    o.canvas.protect_finished.connect(lambda s:o._manual_record("liquify_protect",s))
    o.canvas.hint.connect(lambda s:o.statusBar().showMessage(s,9000))
    o.canvas.point_picked.connect(o.consume_pick)
    o.canvas_stack=QStackedWidget()
    o.canvas_stack.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
    o.welcome=welcome(o)
    o.canvas_stack.addWidget(o.welcome)
    o.canvas_stack.addWidget(o.canvas)
    lv.addWidget(o.canvas_stack,1)
    o.strip=filmstrip(o,ScrollComboBox)
    o.editor_strip=lv
    lv.addWidget(o.strip)
    o.main_stack_layout=outer
    o.sidebar,ins=box("sidebar",True,(12,6,9,7),4)
    o.sidebar.setFixedWidth(334)
    body.addWidget(o.sidebar)
    head,row=box("panelbar",margins=(4,1,2,1),gap=5)
    o.inspector_heading=row
    o.mode_title=label("一键","modeTitle")
    row.addWidget(o.mode_title)
    row.addStretch()
    o.mode_hint=label("","hint")
    row.addWidget(o.mode_hint)
    o.density_button=button("紧凑",o._adjustment_density,style="quiet",check=True,
                            tip="紧凑排列参数，关闭后使用长滑杆。按住 Shift 拖动可微调。")
    o.density_button.setChecked(True)
    o.density_button.setFixedSize(47,26)
    row.addWidget(o.density_button)
    o.histogram_button=tool("tune",o.toggle_histogram,"RGB 直方图",True)
    row.addWidget(o.histogram_button)
    ins.addWidget(head)
    o.histogram=Histogram()
    o.histogram.hide()
    ins.addWidget(o.histogram)
    o.person_bar,r=box("panelbar",margins=(2,0,2,1),gap=4)
    o.face_info=label("尚未定位")
    o.face_info.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
    o.quick_face_info=o.face_info
    r.addWidget(o.face_info,1)
    from . import treatments
    o.subject_select=ScrollComboBox()
    o.subject_select.setAccessibleName("人物处理方式")
    o.subject_select.setFixedWidth(156)
    o.subject_select.setMaxVisibleItems(len(treatments.CHOICES))
    for i,(key,title) in enumerate(treatments.CHOICES):
        o.subject_select.addItem(title,key)
        o.subject_select.setItemData(i,treatments.get(key).tip,Qt.ItemDataRole.ToolTipRole)
    o.subject_select.activated.connect(o.choose_subject)
    o.subject_select.hide()
    o.redetect=tool("frame",lambda:o.detect_portrait(show_mask=False),"重新检测人物")
    o.face_select=ScrollComboBox()
    o.face_select.addItem("请先识别人脸")
    o.face_select.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
    o.face_select.setAccessibleName("当前调整的人物")
    o.face_select.activated.connect(o._select_face)
    o.person_icons,r2=box("panelbar",gap=3)
    o.people_layout=r2
    r.addWidget(o.person_icons)
    r.addWidget(o.face_select,1)
    r.addWidget(o.subject_select)
    o.apply_people=button("同步全部",o.to_all_people,style="quiet",tip="将当前人物的调整同步到本张照片内的所有人")
    r.addWidget(o.apply_people)
    r.addWidget(o.redetect)
    ins.addWidget(o.person_bar)
    o.direction_bar(ins)
    o.tabs=InspectorPages()
    o.tabs.tabBar().hide()
    ins.addWidget(o.tabs,1)
    # Scope and apply must remain reachable on a 1366×768 laptop, including
    # the person selector and the optional histogram.
    o.direction_footer,o.direction_footer_layout=box("directionActions",True,(2,1,3,1),5)
    o.direction_footer.hide()
    ins.addWidget(o.direction_footer)
    ins.addStretch()
    o.inspector_line=hline()
    ins.addWidget(o.inspector_line)
    foot,r=box("panelbar",margins=(1,1,3,0),gap=7)
    o.inspector_foot=foot
    o.preset_button=button("预设",o.preset_menu,"stack","normal","保存、导入和管理预设")
    o.sync_button=button("同步到选中",o.sync_dialog,"sync","normal","选择要同步的参数分组  Ctrl+Shift+S")
    r.addWidget(o.preset_button,1)
    r.addWidget(o.sync_button,2)
    ins.addWidget(foot)
    # Keep the direction switcher reachable during an automatic adjustment.
    # The destination can be selected while the current edit finishes.
    o.edit_regions=(o.person_bar,o.tabs,o.direction_footer,foot)
    rail,rv=box("rail",True,(1,6,1,6),3)
    o.nav_buttons={}
    o.nav_group=QButtonGroup(o)
    for i,name,ic in [(2,"智能","detailFace"),(0,"肤质","skin"),(5,"五官","features"),(1,"头发","hair"),
                      (3,"光线","light"),(4,"色彩","color"),(6,"局部","mask"),(8,"液化","liquify"),(7,"胶片","film")]:
        b=QToolButton()
        b.setObjectName("rail")
        b.setText(name)
        b.setToolTip(name+"调整")
        b.setCheckable(True)
        b.setIcon(icon(ic,"#A9ADB6",22,"#ACBCFF"))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda _,index=i:o.tabs.setCurrentIndex(index))
        o.nav_group.addButton(b,i)
        o.nav_buttons[i]=b
    for i in (2,7,3,4,6,None,0,5,1,8):
        if i is None:
            rv.addWidget(hline())
        else:
            rv.addWidget(o.nav_buttons[i],0,Qt.AlignmentFlag.AlignHCenter)
    rv.addWidget(hline())
    for glyph,text,fn in (("crop","裁剪",o.edit_frame),("history","历史",o.edit_history)):
        b=QToolButton()
        b.setObjectName("rail")
        b.setText(text)
        b.setIcon(icon(glyph))
        b.setToolTip(text)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(fn)
        rv.addWidget(b,0,Qt.AlignmentFlag.AlignHCenter)
    rv.addStretch()
    o.tool_rail=ToolRail(rail)
    body.addWidget(o.tool_rail)
    o.recipe_open_button=button("打开配方",o.open_recipe_dialog)
    o.recipe_open_button.setParent(o)
    o.recipe_open_button.hide()
    o.workspace_stack.setCurrentIndex(1)
    o.mode_buttons[1].setChecked(True)
    o.statusBar().setSizeGripEnabled(False)
    o.preview_marker=label("","previewState")
    o.preview_marker.hide()
    o.statusBar().addPermanentWidget(o.preview_marker)
