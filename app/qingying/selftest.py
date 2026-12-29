"""Explicit local release verification; not called during normal app use."""
import copy
import json
import time
import traceback
from pathlib import Path


def run(app, window, source, destination):
    from PIL import Image
    from .engine import hash_file, export_document
    from .recipe import default_params, save_recipe, load_recipe
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    target=Path(destination).resolve(); target.mkdir(parents=True,exist_ok=True)
    report={"source":Path(source).name,"checks":[],"errors":[]}
    window.error=lambda message:report["errors"].append(message)
    before_hash=hash_file(source)

    def check(name,condition):
        if not condition:raise AssertionError(name)
        report["checks"].append(name)

    def settle():
        start=time.monotonic()
        while window.active_job is not None or window.jobs or window.needs_render or window.timer.isActive() or window.refine_timer.isActive():
            app.processEvents();time.sleep(.01)
            if time.monotonic()-start>90:raise TimeoutError("UI worker did not settle")
        app.processEvents()
        if report["errors"]:raise AssertionError(report["errors"])

    try:
        window.show(); window.open_paths([source]); settle()
        check("real_photo_open",window.doc is not None)
        check("new_photo_clean",not window.dirty())
        check("categories_always_visible",len(window.nav_buttons)==9 and all(button.isVisible() for button in window.nav_buttons.values()) and not hasattr(window,"more_check"))
        check("one_click_first",window.tabs.currentIndex()==2 and list(window.nav_buttons)[0]==2)
        check("portrait_categories",set(window.subnav_buttons)=={"肤质肤色","眼周与纹理","脸型","眼鼻唇","妆容","填充发缝","去碎发","发际线","体型","身体","发色","手动","发型","细丝修复","发质"})
        check("auto_face_enables_portrait",window.controls["skin_smooth"].isEnabled() and window.portrait.get("face") is not None and not hasattr(window,"detect_button"))
        check("unfinished_head_tool_removed","head_size" not in window.controls and not hasattr(window,"detect_head"))
        window._param("exposure",.35); window.commit(); settle()
        check("edit_marks_dirty",window.dirty())
        window.undo();settle();check("undo",window.params["exposure"]==0)
        window.redo();settle();check("redo",window.params["exposure"]==.35)
        check("offline_face_model",window.portrait.get("face") is not None)
        check("quick_detect_shows_photo",not window.canvas.show_mask)
        window._param("skin_smooth",30.);window._param("skin_brighten",10.);window.commit();settle()
        check("single_control_per_feature",window.controls["skin_smooth"].number.value()==30 and not window.quick_controls)
        window.mask_check.setChecked(True);settle()
        check("portrait_render",window.canvas.overlay is not None and window.canvas.show_mask)
        window.mask_check.setChecked(False)
        window._choice_param("portrait_mode","female");window._select_style("portrait","sweet_energy");settle()
        check("one_click_portrait_preserves_hand_exposure",window.params["exposure"]==.35 and window.params["portrait_style"]=="sweet_energy")
        from .styles import resolve_style_params
        effective=resolve_style_params(window.params)
        check("style_sliders_show_actual_values",abs(window.controls["eye_size"].number.value()-effective["eye_size"])<=.5 and abs(window.controls["skin_smooth"].number.value()-effective["skin_smooth"])<=.5)
        window._param("eye_size",0.);window.commit();settle()
        check("style_slider_can_zero_without_hidden_effect",window.params["portrait_style"]=="none" and resolve_style_params(window.params)["eye_size"]==0.)
        window.undo();settle()
        check("manual_style_edit_undo_restores_preset",window.params["portrait_style"]=="sweet_energy")
        check("style_geometry_maps_brush_coordinates",window.canvas.source_map is not None)
        window._choice_param("lip_color","original");settle()
        check("preserve_original_lip_choice",resolve_style_params(window.params)["lip_tint"]==0)
        window._select_style("filter","bw_classic");window._param("filter_amount",100);window.commit();settle()
        import numpy as np
        check("filter_stacks_above_makeup",np.array_equal(window.histogram.data[0],window.histogram.data[1]) and np.array_equal(window.histogram.data[1],window.histogram.data[2]))
        window._select_style("filter","none");settle()
        window._manual_record("local_strokes",{"mode":"dodge","points":[[.64,.42],[.65,.42]],"radius":.012,"strength":.4});settle()
        window._manual_record("liquify",{"mode":"push","start":[.72,.42],"end":[.724,.42],"radius":.04,"strength":.5});settle()
        check("manual_tools_recorded",len(window.portrait["local_strokes"])==1 and len(window.portrait["liquify"])==1)
        window.nav_buttons[8].click();window.liquify_buttons[9].click();app.processEvents()
        rect=window.canvas.image_rect()
        start=QPointF(rect.x()+rect.width()*.61,rect.y()+rect.height()*.42)
        end=start+QPointF(8,2)
        count=len(window.portrait["liquify"])
        def mouse(kind,point,button,buttons):
            event=QMouseEvent(kind,point,QPointF(window.canvas.mapToGlobal(point.toPoint())),button,buttons,Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(window.canvas,event);app.processEvents()
        mouse(QEvent.Type.MouseButtonPress,start,Qt.MouseButton.LeftButton,Qt.MouseButton.LeftButton)
        mouse(QEvent.Type.MouseMove,end,Qt.MouseButton.NoButton,Qt.MouseButton.LeftButton)
        window.grab().save(str(target/"interface_liquify.png"))
        mouse(QEvent.Type.MouseButtonRelease,end,Qt.MouseButton.LeftButton,Qt.MouseButton.NoButton);settle()
        check("liquify_real_drag_records_push",len(window.portrait["liquify"])==count+1 and window.portrait["liquify"][-1]["mode"]=="push_path")
        check("liquify_real_drag_changes_position",window.portrait["liquify"][-1]["points"][0]!=window.portrait["liquify"][-1]["points"][-1])
        window.nav_buttons[0].click();app.processEvents()
        check("leaving_liquify_exits_tool",window.canvas.tool=="pan" and not window.tool_status.isVisible())
        window.undo();settle();check("liquify_real_drag_undo",len(window.portrait["liquify"])==count)
        window._choice_param("film_enabled",True);settle()
        check("local_film_preview",window.canvas.after is not None and sum(bool(window.film_stock.itemData(i)) for i in range(window.film_stock.count()))==20 and window.film_paper.count()==8)
        window._choice_param("film_enabled",False);settle()
        window.tabs.setCurrentIndex(1);window.subnav_buttons["手动"].click();window.subnav_buttons["填充发缝"].click();window.fill_button.click()
        check("hair_fill_tool",window.canvas.tool=="hair_fill")
        window._stroke({"mode":"hair_fill","source":[.56,.29],"points":[[.58,.29],[.59,.30]],"radius":.003,"strength":.65});settle()
        check("hair_fill_recorded",len(window.portrait["hair_fill"])==1)
        window.undo();settle();check("hair_fill_undo",not window.portrait["hair_fill"])
        window.redo();settle();check("hair_fill_redo",len(window.portrait["hair_fill"])==1)
        window._clear_manual(("hair_fill",));settle()
        window.subnav_buttons["细丝修复"].click();window.cleanup_button.click()
        window._stroke({"mode":"hair_cleanup","points":[[.57,.28],[.58,.29]],"radius":.0005,"strength":1.});settle()
        check("hair_cleanup_recorded",len(window.portrait["hair_cleanup"])==1)
        window._clear_manual(("hair_cleanup",));settle()
        window.subnav_buttons["发际线"].click();window.hairline_button.click()
        window._stroke({"mode":"hairline","points":[[.55,.25],[.60,.25],[.65,.26]],"radius":.008,"strength":1.});settle()
        window._param("hairline_shift",25.);window.commit();settle()
        check("hairline_warp_and_guide",window.canvas.hair_guide is not None and window.canvas.source_map is not None)
        window._clear_hairline();settle();window._finish_hair_tool()
        check("finish_hair_returns_to_pan",window.canvas.tool=="pan" and not window.tool_status.isVisible())
        recipe_path=target/"test.qingying.json"
        saved_params=copy.deepcopy(window.params)
        QFileDialog.getSaveFileName=lambda *a,**k:(str(recipe_path),"Silverlay 编辑记录 (*.json)")
        check("save_action",window.save_current())
        check("save_clears_dirty",not window.dirty())
        window._param("exposure",.8);window.commit();settle()
        window.open_recipe(str(recipe_path));settle()
        check("recipe_restores_parameters",window.params==saved_params)
        window.undo();settle();check("opening_recipe_keeps_unsaved_undo",window.params["exposure"]==.8)
        window.redo();settle()
        # Queue a load behind a running render and verify both controls and shortcuts lock.
        window.request_render();window.timer.stop();window._start_next()
        old_exposure=window.params["exposure"]
        window._load_path(source)
        check("queued_load_locks_controls",not window.sidebar.isEnabled())
        check("queued_load_locks_shortcuts",all(not action.isEnabled() for action in window.actions))
        window._param("exposure",1.5);window.undo()
        check("locked_handlers_cannot_change_edits",window.params["exposure"]==old_exposure)
        settle()
        window._param("exposure",.1);window._param("exposure",.2);window._param("exposure",.3);window.commit();settle()
        check("coalesced_slider_latest_value",window.params["exposure"]==.3)
        window.canvas.set_native(True);settle()
        check("native_view_uses_full_pixels",window.canvas.after.width()==window.doc.width and window.canvas.after.height()==window.doc.height)
        window.canvas.set_native(False);window.mask_check.setChecked(False);settle()
        from .batch import Output
        window.start_batch("export",window.job_items([window.current_path]),output=Output(str(target),template="test_export"))
        settle()
        check("export_job",window.batch_log[0]["status"]=="done")
        export_path=Path(window.batch_log[0]["output"])
        window.batch_dialog.hide()
        with Image.open(export_path) as photo:
            check("export_original_size",photo.size==(window.doc.width,window.doc.height))
            check("export_srgb_profile",bool(photo.info.get("icc_profile")))
        check("original_unchanged",hash_file(source)==before_hash)
        face_before=copy.deepcopy(window.portrait["face"])
        window.tabs.setCurrentIndex(1);window.subnav_buttons["手动"].click();window.subnav_buttons["发际线"].click();window.hairline_button.click()
        window.reset();settle()
        check("reset_keeps_auto_face",window.portrait["face"]==face_before and window.controls["skin_smooth"].isEnabled())
        check("reset_exits_paint_tool",window.canvas.tool=="pan" and not window.tool_status.isVisible())
        window.undo();settle()
        window.tabs.setCurrentIndex(0);window._sync_controls();app.processEvents()
        for key, control in [*window.controls.items(),*window.quick_controls.items()]:
            if control.isVisible():
                edit=control.number.lineEdit()
                check("visible_numeric_field_"+key,edit.width()>15 and bool(edit.text()))
        window.grab().save(str(target/"interface.png"))
        # Card generation has its own final stage after interactive editing.
        window.nav_buttons[2].click();window.tabs.widget(2).verticalScrollBar().setValue(0)
        window.change_direction_tab("full")
        app.processEvents()
        started=time.monotonic()
        while not window.enlarge.isEnabled():
            app.processEvents();time.sleep(.01)
            if time.monotonic()-started>90:
                raise TimeoutError("Portrait direction previews did not finish. "+str(window._dir_errors))
        check("six_live_directions",len(window.tiles)==6 and all(t.thumbnail is not None for t in window.tiles))
        window.grab().save(str(target/"interface_oneclick.png"))
        window.change_direction_tab("classic")
        app.processEvents();window._refresh_style_thumbnails()
        started=time.monotonic()
        # Film cards have an independent queue. Match every portrait and
        # digital filter to its request before waiting for the actual images.
        classic=[window.card_lists[kind] for kind in ("portrait","filter")]
        expected={(kind, cards.item(i).data(Qt.ItemDataRole.UserRole))
                  for kind,cards in zip(("portrait","filter"),classic) for i in range(cards.count())}
        check("classic_thumbnail_requests",all(cards.count() for cards in classic)
              and len(expected)==sum(cards.count() for cards in classic)==len(window.thumbnail_requests)
              and expected=={r[:2] for r in window.thumbnail_requests})
        def cards_ready():
            return sum(cards.item(i).data(Qt.ItemDataRole.UserRole+1) is not None
                       for cards in classic for i in range(cards.count()))
        while cards_ready()!=len(expected):
            app.processEvents();time.sleep(.01)
            if time.monotonic()-started>60:raise TimeoutError("Automatic style card generation did not finish")
        check("automatic_full_frame_thumbnails",cards_ready()==len(expected) and not window.thumbnail_errors)
        check("thumbnail_render_does_not_lock_controls",not window.locked() and window.sidebar.isEnabled())
        check("thumbnail_images_fit_original_aspect",all(abs(image.width()/image.height()-window.doc.width/window.doc.height)<.01
              for key,image in window.thumbnail_cache.items() if key in {request[2] for request in window.thumbnail_requests}))
        window.grab().save(str(target/"interface_classic.png"))
        report["status"]="passed";report["dimensions"]=[window.doc.width,window.doc.height]
    except Exception:
        report["status"]="failed";report["failure"]=traceback.format_exc()
    finally:
        # Returning from source/frozen self-test must not tear down a running QThreadPool.
        window.thumbs.stop();window._clear_backup()
        window.thumbnail_closing=True;window.thumbnails_active=False;window.thumbnail_generation+=1
        window.thumbnail_timer.stop();window.timer.stop();window.refine_timer.stop()
        window._dir_timer.stop();window._auto_timer.stop()
        window.revision+=1;window.needs_render=False;window.jobs.clear()
        if window.active_job is not None:
            window.active_job=(window.active_job[0],lambda result:None)
        started=time.monotonic()
        while window.active_job is not None or window.thumbnail_job is not None or window._dir_job is not None:
            app.processEvents();time.sleep(.01)
            if time.monotonic()-started>60:
                report["status"]="failed";report["failure"]="Background workers did not finish during self-test cleanup";break
        workers_done=window.pool.waitForDone(5000) and window.thumbnail_pool.waitForDone(5000)
        if workers_done:report["checks"].append("background_workers_finished")
        else:report["status"]="failed";report["failure"]="QThreadPool remained active at self-test exit"
        (target/"selftest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    if report["status"]!="passed":raise RuntimeError(report.get("failure",str(report)))
    return 0
