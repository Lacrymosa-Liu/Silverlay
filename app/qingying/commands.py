"""Keyboard, search and history for photographers working through a set."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QAction,QKeySequence
from PySide6.QtWidgets import QAbstractSpinBox,QApplication,QLineEdit,QMessageBox

from . import recipe,theme
from .dialogs import ToolSearch
from .portrait_specs import EXTRA_LABELS

ALIASES={"hair_stray_face":"去碎发 祛碎发 额头 脸颊", "hair_stray_background":"去碎发 祛碎发 发缘",
         "hair_crown":"颅顶 高颅顶","hair_root_balance":"发色统一",
         "hair_dye_amount":"发色选择 染发","hairline_auto":"自动发际线", "hair_lustre":"头发光泽",
         "skin_blemish":"祛斑祛痘 祛痘 祛斑","skin_smooth":"质感磨皮","under_eye":"祛黑眼圈",
         "eye_brighten":"亮眼","skin_shine":"祛油光","skin_uniform":"肤色统一","skin_brighten":"肤色透亮",
         "nasolabial":"祛法令纹","hair_fill_amount":"发缝填充","hair_cleanup_amount":"祛碎发",
         "eye_tilt":"倾斜","eye_size":"整体大小","forehead_height":"额头高度",
         "skin_tone":"肤色色温","hairline_shift":"发际线","hair_gloss":"头发光泽",
         "sharp_mask":"锐化蒙板","skin_even":"中性灰平整","face_fill":"补光",
         "mark_guard":"保留痣 妆点 祛痣保护","skin_guard":"保护 眼镜","hair_silver":"淡化亮白细丝","jaw_define":"下颌线增强"}
NON_SLIDERS={"hair_dye":"染发色彩","raw_kelvin":"RAW 指定色温","hsl":"分色调整","curve":"主曲线","curve_red":"红通道曲线","curve_green":"绿通道曲线",
             "curve_blue":"蓝通道曲线","film_enabled":"胶片模拟","film_stock":"更换胶卷","filter_style":"滤镜",
             "portrait_style":"人像方案","grade_scope":"调色范围","lip_color":"唇色","lut_path":"三维 LUT"}


class Commands:
    def install_keys(self):
        self.actions=[]
        for key,fn in (("F11",lambda:self.set_focus_view(not self.focus_view)),
                       ("Ctrl+O",self.open_dialog),("Ctrl+Shift+O",self.open_folder),
                       ("Ctrl+S",self.save_whole_project),("Ctrl+Alt+S",self.save_current),
                       ("Ctrl+Shift+S",self.sync_dialog),("Ctrl+Shift+E",self.export_dialog),
                       ("Ctrl+Shift+K",self.culling_dialog),
                       ("Ctrl+F",self.search_tools),("Ctrl+Z",self.user_undo),
                       ("Ctrl+Y",self.user_redo),("Ctrl+Shift+Z",self.user_redo),
                       ("Ctrl+Alt+Z",self.edit_history),("Ctrl+Alt+O",self.open_studio_dialog)):
            action=QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda checked=False,f=fn:f())
            self.addAction(action)
            self.actions.append(action)

    def inspect_person(self):
        if self.workspace_stack.currentIndex()!=1 or not self.doc:
            return
        face=self.portrait.get("face")
        if not self.locked():
            if not face:
                self.statusBar().showMessage("未定位可靠人脸，可双击想放大的位置。",4500)
            elif not self.canvas.edit_ready and self.canvas.face_bookmark is None:
                self.statusBar().showMessage("正在校正画面，请等预览更新后再定位。",4000)
            else:
                self.canvas.inspect_person(face["bbox"])
        self.face_zoom_button.setChecked(self.canvas.face_bookmark is not None)

    def user_undo(self):
        if self.workspace_stack.currentIndex()!=1:
            self.undo_mark()
        else:
            self.undo()

    def user_redo(self):
        if self.workspace_stack.currentIndex()!=1:
            self.redo_mark()
        else:
            self.redo()

    def keyPressEvent(self,event):
        K=Qt.Key
        key=event.key()
        if key==K.Key_Escape:
            if self.focus_view:
                self.set_focus_view(False)
            elif self.canvas.tool!="pan":
                self.finish_tool()
            elif self.canvas.compare:
                self.compare_button.click()
            elif self.workspace_stack.currentIndex()==2:
                self.set_workspace(1)
            else:
                self.mask_check.setChecked(False)
                self.overlay_toggle.setChecked(False)
                self.canvas.show_mask=False
                self.canvas.update()
            return
        if (self.locked() or isinstance(self.focusWidget(),(QLineEdit,QAbstractSpinBox))
            or QApplication.activeModalWidget()):
            return super().keyPressEvent(event)
        if event.matches(QKeySequence.StandardKey.SelectAll):
            self.select_visible(force=True)
            return
        if event.modifiers()!=Qt.KeyboardModifier.NoModifier:
            return super().keyPressEvent(event)
        if (self.workspace_stack.currentIndex()==1 and self.canvas.compare
                and key in (K.Key_BracketLeft,K.Key_BracketRight)):
            self.canvas.move_split(step=-.05 if key==K.Key_BracketLeft else .05)
            return
        if K.Key_0<=key<=K.Key_5:
            self.mark_photos("rating",key-K.Key_0)
            return
        if K.Key_6<=key<=K.Key_9:
            self.mark_photos("label",key-K.Key_6+1)
            return
        actions={K.Key_P:lambda:self.mark_photos("flag","keep"),
                 K.Key_X:lambda:self.mark_photos("flag","reject"),
                 K.Key_U:lambda:self.mark_photos("flag","none"),
                 K.Key_G:lambda:self.set_workspace(0),K.Key_E:lambda:self.set_workspace(1),
                 K.Key_C:lambda:self.set_workspace(2),K.Key_F:lambda:self.canvas.set_native(False),
                 K.Key_Z:lambda:self.canvas.set_native(not self.canvas.zoom_native),
                 K.Key_D:self.inspect_person,
                 K.Key_H:lambda:self.activate_tool(0),K.Key_L:lambda:self.activate_tool(9),
                 K.Key_J:lambda:self.activate_tool(3),K.Key_S:lambda:self.activate_tool(4),
                 K.Key_R:self.edit_frame,K.Key_I:self.pick_white,K.Key_M:self.edit_masks,
                 K.Key_Y:self.compare_button.click,K.Key_V:self.toggle_clip,K.Key_Left:lambda:self.step_photo(-1),
                 K.Key_Right:lambda:self.step_photo(1),K.Key_Backslash:lambda:self._show_before(True)}
        if key in actions:
            actions[key]()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self,event):
        if event.key()==Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self._show_before(False)
            return
        super().keyReleaseEvent(event)

    def changeEvent(self,event):
        from PySide6.QtCore import QEvent
        if event.type()==QEvent.Type.ActivationChange and hasattr(self,"canvas") and not self.isActiveWindow():
            self._show_before(False)
        super().changeEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,"search_button"):
            return
        width=event.size().width()
        height=event.size().height()
        self.brand_en.setVisible(width>=1040)
        self.topbar.setFixedHeight(44 if height<670 else 52)
        for b in self.mode_buttons:
            b.setFixedHeight(self.topbar.height()-1)
        self.canvas_toolbar.setFixedHeight(38 if height<670 else 42)
        compact=width<1050
        for key in ("grid","heal","clone","mask","push","picker"):
            self.toolbar_tools[key].setVisible(not compact)
        self.tools_more.setVisible(compact)
        self._fit_short_window(height<650)
        self.focus_button.setText("专注" if width>=1160 else "")
        self.search_button.setText("搜索工具    Ctrl F" if width>=1280 else "")
        self.search_button.setObjectName("search" if width>=1280 else "icon")
        self.project_button.setMaximumWidth(176 if width>=1280 else 116)
        self.photo_info.setMaximumWidth(max(0,min(width-1100,330)))
        self.sidebar.setFixedWidth(324 if width<1340 else 340 if width<1720 else 354)
        self._sync_strip()
        hidden=self.tiles_area.isHidden()
        self._fit_preset_tiles()
        if self.tiles_area.isHidden()!=hidden:
            self._queue_directions()
        if self.card_lists["film"].isVisible():
            self.card_lists["film"].reflow()

    def _fit_short_window(self,short):
        if getattr(self,"_short_window",False)==short:
            return
        self._short_window=short
        self.start_layout.setSpacing(4 if short else 10)
        for spacer,amount in self.start_gaps:
            spacer.changeSize(0,3 if short else amount)
        margin=8 if short else 24
        self.welcome.layout().setContentsMargins(32,margin,32,margin)
        self.start_layout.invalidate()
        self.mode_hint.setVisible(not short)
        self.inspector_line.setVisible(not short)
        self.preset_button.setText("" if short else "预设")
        self._sync_caption()
        if short:
            self.inspector_heading.insertWidget(2,self.inspector_foot)
        else:
            self.sidebar.layout().addWidget(self.inspector_foot)
        self.inspector_foot.show()
        self.film_note.setVisible(not short)
        self.smart_film_strength.set_compact(short)
        self._short_directions(short)

    def _fit_preset_tiles(self):
        if not getattr(self,"tiles",None):
            return
        scoped=self._fit_scope()
        tall=self.height()>=1000
        tiny=self.height()<452
        columns=2 if tall and not scoped else 3
        height=min(176,(self.height()-590)//3) if columns==2 else min(120,max(74,(self.height()-548)//2))
        if self.height()<650:
            # The controls below the presets share the scrolling panel at
            # this height. Reserve the two selector rows and both tile rows.
            height=max(40,min(69,(self.height()-362)//2))
        grid=self.tiles_area.layout()
        if columns!=self._tile_columns:
            # Reposition existing controls. Keep focus, checked state and
            # already rendered thumbnails when moving between monitors.
            for i,tile in enumerate(self.tiles):
                grid.removeWidget(tile)
                grid.addWidget(tile,i//columns,i%columns)
            grid.removeWidget(self.contour_help)
            grid.addWidget(self.contour_help,0,0,6//columns,columns)
            grid.setColumnStretch(2,int(columns==3))
            self._tile_columns=columns
        if getattr(self,"_inspector_size",None)!=(tiny,tall):
            self._inspector_size=tiny,tall
            # A 420 px client area needs the space between sections for
            # the second row of portraits. Keep slider and text sizes intact.
            side=self.sidebar.layout()
            side.setContentsMargins(12,2 if tiny else 6,9,3 if tiny else 7)
            side.setSpacing(2 if tiny else 4)
            gap=8 if tall else 2 if tiny else 4
            grid.setVerticalSpacing(gap)
            grid.setHorizontalSpacing(9 if tall else 5)
            self.direction_area.layout().setSpacing(gap)
            self.direction_footer_layout.setSpacing(gap if tall or tiny else 5)
            self.film_presets_layout.setSpacing(3 if tiny else 6)
        for tile in self.tiles:
            if tile.tile_height!=height:
                tile.tile_height=height
                tile.updateGeometry()

    def control_title(self,key):
        if key in EXTRA_LABELS:
            return EXTRA_LABELS[key]
        if key in NON_SLIDERS:
            return NON_SLIDERS[key]
        if key in self.controls:
            prefix=""
            if key.startswith("grade_"):
                prefix={"shadows":"阴影","midtones":"中间调","highlights":"高光"}.get(key.split("_")[1],"")
            return prefix+self.controls[key].label.text().strip()
        return {"skin_algorithm_version":"肤质算法","portrait_mode":"人像风格设置","subject_treatment":"人物处理方式","film_paper":"相纸",
                "film_auto_paper":"匹配相纸","film_date":"日期戳","film_border":"胶片边框","film_auto_exposure":"自动测光",
                "body_skin_sync":"身体肤色跟随","film_format_mm":"颗粒大小","film_leak_seed":"漏光形态"}.get(key,key)

    def focus_control(self,key):
        c=self.controls[key]
        tab=self.control_pages[key]
        self.set_workspace(1)
        self.tabs.setCurrentIndex(tab)
        if key in self.trim_buttons:
            self.trim_buttons[key].setChecked(True)
        for band in ("midtones","highlights","shadows"):
            if key.startswith(f"grade_{band}_"):
                self.wheel_band.setCurrentIndex(self.wheel_band.findData(band))
        parent=c
        while parent is not None and parent!=self.tabs:
            if hasattr(parent,"page_button"):
                parent.page_button.click()
            if hasattr(parent,"section_header"):
                parent.section_header.setChecked(True)
            parent=parent.parentWidget()
        def ready():
            self.tabs.currentWidget().ensureWidgetVisible(c,10,48)
            if c.isEnabled():
                c.number.setFocus()
                c.number.selectAll()
            else:
                self.statusBar().showMessage("此参数需要相应的定位、蒙版或前置操作",4500)
        QTimer.singleShot(0,ready)

    def search_tools(self):
        if self.locked():
            return
        entries=[("项目    导入照片","照片 打开",self.open_dialog),("项目    导入文件夹","目录",self.open_folder),
                 ("项目    打开项目","工作区",self.open_studio_dialog),("项目    打开配方","记录",self.open_recipe_dialog),
                 ("预设    个人预设库","预设 导入 导出 管理 分组",self.preset_menu)]
        if self.paths:
            entries.extend([("图库    智能选片","相似 连拍 闭眼 优选 去重",self.culling_dialog),
                            ("图库    制作离线选片册","客户 校样 网页 水印",self.create_proofs),
                            ("图库    读取客户选择","导入 回传 选片 客户 备注",self.read_picks)])
        if self.doc:
            entries.extend([("构图    裁剪与旋转","校平 镜像",self.edit_frame),
                ("智能    一键精修","自动 AI",self.apply_auto),("局部    添加蒙版","蒙板 画笔",self.edit_masks),
                ("局部    修复瑕疵","污点",lambda:self.activate_tool(3)),("局部    仿制图章","克隆",lambda:self.activate_tool(4)),
                ("液化    推拉","变形",lambda:self.activate_tool(9)),("色彩    白平衡取样","吸管",self.pick_white),
                ("色彩    白平衡","RAW 指定色温 机身 K值 冷暖 raw_kelvin",self.focus_white_balance),
                ("编辑    历史记录","撤销",self.edit_history),("项目    导出","批量",self.export_dialog),
                ("预设    保存预设","预设",self.save_preset),("项目    同步到选中","批量",self.sync_dialog)])
            if self.portrait.get("face"):
                entries.append(("查看    人物细节","放大 聚焦 眼睛 头像 D",self.inspect_person))
            for key in self.controls:
                group=self.tabs.tabText(self.control_pages[key])
                text=self.control_title(key)
                entries.append((f"{group}    {text}",key+" "+ALIASES.get(key,""),lambda k=key:self.focus_control(k)))
        ToolSearch(self,entries).run()

    def edit_history(self):
        if not self.doc or self.locked():
            return
        self.commit()
        from .history_panel import History
        panel=History(self)
        accepted=panel.exec()
        row=panel.steps.currentRow()
        panel.stop()
        panel.deleteLater()
        if accepted and row>=0 and row!=self.history_index:
            self._restore_edit(row)

    def _history_labels(self):
        # Render requests can arrive for every slider move. Only compute the
        # neighbouring step names when the undo position actually changes.
        i=self.history_index
        nearby=tuple(self.history[n] if 0<=n<len(self.history) else None for n in (i-1,i,i+1))
        previous=getattr(self,"_labelled_history",None)
        if previous and all(a is b for a,b in zip(previous,nearby)):
            return
        self._labelled_history=nearby
        from .history_panel import describe
        for index,widget,action,key in ((0,self.undo_button,"撤销","Ctrl+Z"),
                                        (1,self.redo_button,"重做","Ctrl+Shift+Z")):
            left,right=nearby[index:index+2]
            name=action
            if left and right:
                name+=" · "+describe(self,left,right)[0]
            widget.setAccessibleName(name)
            widget.setToolTip(name+"  "+key)

    def after_history(self):
        from .catalog import has_edits
        self._state_changed()
        if has_edits((self.params,self.portrait)):
            self.edited.add(self.current_path)
        else:
            self.edited.discard(self.current_path)
        self._restore_direction_step()
        self._sync_controls()
        if self.active_filter=="edited":self.filter_photos()

    def about_dialog(self):
        from . import __version__,film,gpu
        from .portrait import MODEL_PATH
        from .body_skin import MODEL_PATH as SEG
        from .pose import MODEL_PATH as POSE
        names=["人脸定位","语义分割","身体姿态"]
        modules="    ".join(f"{n} {'已安装' if p.is_file() else '缺少模型'}" for n,p in zip(names,(MODEL_PATH,SEG,POSE)))
        try:
            material=film.list_profiles()
            module=f"{len(material['films'])} 款胶卷 · {len(material['papers'])} 款相纸"
        except Exception as e:
            module=str(e)
        QMessageBox.information(self,"关于Silverlay",
            f"Silverlay   {__version__}\n{modules}\n{module}\n本地目录  {self.work_folder}\n\n"
            "G 图库    E 精修    C 对照    F 适合窗口    Z 原尺寸\n"
            "P 留用    X 排除    U 清除旗标    0–5 星级    6–9 色标\n"
            "R 裁剪    M 蒙版    J 修复    S 图章    L 液化    H 抓手\n"
            "F11 专注查看    D 人物细节    [ ] 移动分割线\n"
            "I 白平衡取样    Y 分屏    按住反斜杠对比    Esc 退出工具\n"
            "Ctrl+F 搜索工具    Ctrl+S 存项目    Ctrl+Alt+S 存单张配方\n"
            "Ctrl+Shift+K 智能选片    Ctrl+Shift+S 同步    Ctrl+Shift+E 导出\n\n"
            "Silverlay在本机处理照片。MCP 使用独立会话。\n"
            "程序许可和第三方说明随源码提供。")
