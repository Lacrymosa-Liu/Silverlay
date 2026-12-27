"""Real stdio JSON-RPC tests, not a direct-call substitute for MCP transport."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

import numpy as np
from PIL import Image
import pytest

from qingying.engine import SRGB_ICC, load_document
from qingying.mcp_server import EditorSession
from qingying.recipe import default_params, validate_portrait_state, save_recipe

APP = Path(__file__).resolve().parents[1]


class StdioRPC:
    def __init__(self):
        self.sequence = 0
        self.lines = queue.Queue()
        self.stderr = []
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        command = [os.environ["QINGYING_MCP_EXE"]] if os.environ.get("QINGYING_MCP_EXE") else [sys.executable, str(APP / "mcp_main.py")]
        self.process = subprocess.Popen(
            command, cwd=str(APP),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        self.error_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self.reader.start()
        self.error_reader.start()

    def _read_stdout(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _read_stderr(self):
        for line in self.process.stderr:
            self.stderr.append(line)
            if len(self.stderr) > 200:
                del self.stderr[:100]

    def write(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
        self.process.stdin.flush()

    def request(self, method, params=None):
        self.sequence += 1
        request_id = self.sequence
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.write(message)
        while True:
            try:
                line = self.lines.get(timeout=60)
            except queue.Empty as error:
                raise AssertionError("MCP response timeout; stderr=" + "".join(self.stderr)) from error
            if line is None:
                raise AssertionError("MCP exited; stderr=" + "".join(self.stderr))
            try:
                response = json.loads(line)
            except json.JSONDecodeError as error:
                raise AssertionError("Non-protocol data polluted stdout: " + repr(line)) from error
            assert response["jsonrpc"] == "2.0"
            if response.get("id") == request_id:
                return response

    def initialize(self):
        result = self.request("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "Qingying protocol test", "version": "1.0"},
        })
        assert "error" not in result, result
        assert result["result"]["protocolVersion"] == "2025-06-18"
        assert "tools" in result["result"]["capabilities"]
        self.write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result["result"]

    def call(self, name, arguments=None, expect_error=False):
        response = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        assert "error" not in response, response
        result = response["result"]
        assert bool(result.get("isError", False)) == expect_error, result
        return result

    def structured(self, name, arguments=None):
        result = self.call(name, arguments)
        assert "structuredContent" in result, result
        return result["structuredContent"]

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        self.error_reader.join(timeout=2)


@pytest.fixture
def rpc():
    process = StdioRPC()
    try:
        process.initialize()
        yield process
    finally:
        process.close()


def make_source(path):
    pixels = np.zeros((200, 320, 4), dtype=np.uint8)
    pixels[..., 0] = np.linspace(20, 180, 320, dtype=np.uint8)[None, :]
    pixels[..., 1] = 110
    pixels[..., 2] = 70
    pixels[..., 3] = np.linspace(100, 255, 320, dtype=np.uint8)[None, :]
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(pixels).save(path, icc_profile=SRGB_ICC, exif=exif)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stdio_initialize_tools_schema_and_headless_scope(rpc):
    listed = rpc.request("tools/list", {})["result"]["tools"]
    names = {tool["name"] for tool in listed}
    assert names == {"get_capabilities", "get_parameter_schema", "list_styles", "list_film_profiles",
                     "get_parameters", "open_photo", "detect_faces", "select_face", "set_parameters",
                     "get_retouch_state", "set_retouch_state", "undo", "redo", "render_preview",
                     "save_recipe", "load_recipe", "export_photo", "get_face_plan_context", "validate_face_plan", "preview_face_plan",
                     "analyze_photo","apply_auto","render_mask","save_preset","apply_preset",
                     "list_project","open_project_photo","export_project",
                     "create_project","cull_project","develop_project","save_project_photo",
                     "create_proof_book","review_client_picks","accept_client_picks",
                     "review_xmp_marks","apply_xmp_marks"}
    assert not any("shell" in name or "exec" in name for name in names)
    cap = rpc.structured("get_capabilities")
    assert cap["transport"] == "stdio" and cap["offline"]
    assert cap["controls_current_gui"] is False
    assert cap["max_input_pixels"] == 60_000_000
    state = rpc.structured("get_parameters")
    assert state["revision"] == 0 and state["source"] is None
    schema = rpc.structured("get_parameter_schema")
    assert "exposure" in schema["defaults"]
    assert "mouth_close" not in schema["defaults"]
    assert "liquify" in schema["retouch_patch"]["properties"]
    assert schema["defaults"]["hairline_shift"] == 0
    assert schema["defaults"]["hair_cleanup_amount"] == 100
    assert schema["defaults"]["hair_fill_amount"] == 100
    assert schema["retouch_patch"]["properties"]["hairline"]["anyOf"][0] == {"type": "null"}
    assert schema["retouch_patch"]["properties"]["hair_cleanup"]["maxItems"] == 200
    fill = schema["retouch_patch"]["properties"]["hair_fill"]
    assert fill["maxItems"] == 200
    assert "source" in fill["items"]["required"]
    assert fill["items"]["properties"]["radius"]["maximum"] == .02
    assert "head" not in schema["retouch_patch"]["properties"]
    assert "head_size" not in schema["params"]["properties"]
    assert "head_size" not in schema["defaults"]
    assert "has_head" not in state and "head_contour_points" not in state["retouch_counts"]
    assert "head_size" not in state["params"]
    styles = rpc.structured("list_styles")
    assert styles["portrait"] and styles["filters"]
    film = rpc.structured("list_film_profiles")
    assert len(film["films"]) == 20 and len(film["papers"]) == 8
    assert all(profile["id"] and profile["name"] for profile in film["films"] + film["papers"])
    set_tool = next(tool for tool in listed if tool["name"] == "set_parameters")
    assert "expected_revision" in set_tool["inputSchema"]["required"]
    # A missing revision is rejected by the protocol schema, not silently defaulted.
    rpc.call("set_parameters", {"patch": {"exposure": .5}}, expect_error=True)


def test_stdio_real_edit_revision_undo_preview_recipe_export(rpc, tmp_path):
    source = tmp_path / "源照片.png"
    source_hash = make_source(source)
    opened = rpc.structured("open_photo", {"path": str(source), "expected_revision": 0})
    assert opened["revision"] == 1
    assert (opened["source"]["width"], opened["source"]["height"]) == (200, 320)
    changed = rpc.structured("set_parameters", {"patch": {"exposure": .5, "hsl": {"red": {"h": 4}}}, "expected_revision": 1})
    assert changed["revision"] == 2 and changed["params"]["exposure"] == .5
    conflict = rpc.call("set_parameters", {"patch": {"contrast": 5}, "expected_revision": 1}, expect_error=True)
    assert "revision_conflict" in json.dumps(conflict)
    assert rpc.structured("get_parameters")["revision"] == 2
    changed = rpc.structured("set_parameters", {"patch": {"hsl": {"red": {"s": 5}}}, "expected_revision": 2})
    assert changed["revision"] == 3
    assert changed["params"]["hsl"]["red"] == {"h": 4, "s": 5, "l": 0}
    rpc.call("set_parameters", {"patch": {"exposure": 99}, "expected_revision": 3}, expect_error=True)
    assert rpc.structured("get_parameters")["revision"] == 3
    operation = {"mode": "push", "start": [.45, .5], "end": [.5, .5], "radius": .15, "strength": .5}
    retouched = rpc.structured("set_retouch_state", {"patch": {"liquify": [operation]}, "expected_revision": 3})
    assert retouched["revision"] == 4 and retouched["retouch_counts"]["liquify"] == 1
    preview = rpc.call("render_preview", {"expected_revision": 4, "max_edge": 256})
    block = next(item for item in preview["content"] if item["type"] == "image")
    assert block["mimeType"] == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(block["data"]))) as image:
        assert image.size == (160, 256) and image.mode == "RGBA"
    undone = rpc.structured("undo", {"expected_revision": 4})
    assert undone["revision"] == 5 and undone["retouch_counts"]["liquify"] == 0
    redone = rpc.structured("redo", {"expected_revision": 5})
    assert redone["revision"] == 6 and redone["retouch_counts"]["liquify"] == 1
    recipe_path = tmp_path / "编辑.qingying.json"
    exported = tmp_path / "导出.png"
    saved = rpc.structured("save_recipe", {"path": str(recipe_path), "expected_revision": 6})
    assert saved["revision"] == 6 and recipe_path.is_file()
    result = rpc.structured("export_photo", {"path": str(exported), "expected_revision": 6})
    assert result["width"] == 200 and result["height"] == 320
    with Image.open(exported) as image:
        assert image.size == (200, 320)
        assert image.mode == "RGBA"
        assert image.info["icc_profile"]
        assert image.getexif().get(274, 1) == 1
    rpc.call("export_photo", {"path": str(source), "expected_revision": 6, "overwrite": True}, expect_error=True)
    rpc.call("export_photo", {"path": str(exported), "expected_revision": 6}, expect_error=True)
    loaded = rpc.structured("load_recipe", {"path": str(recipe_path), "expected_revision": 6})
    assert loaded["revision"] == 7
    assert loaded["params"] == redone["params"]
    assert loaded["retouch_counts"] == redone["retouch_counts"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    broken = json.loads(recipe_path.read_text(encoding="utf-8"))
    broken["source"]["sha256"] = "0" * 64
    bad_recipe = tmp_path / "wrong-source.json"
    bad_recipe.write_text(json.dumps(broken), encoding="utf-8")
    rpc.call("load_recipe", {"path": str(bad_recipe), "expected_revision": 7}, expect_error=True)
    assert rpc.structured("get_parameters")["revision"] == 7


def test_stdio_no_face_is_explicit_and_source_changes_block_export(rpc, tmp_path):
    source = tmp_path / "无人物.png"
    make_source(source)
    rpc.structured("open_photo", {"path": str(source), "expected_revision": 0})
    detected = rpc.structured("detect_faces", {"expected_revision": 1})
    assert detected["faces"] == [] and detected["revision"] == 1
    rpc.call("select_face", {"face_id": 0, "expected_revision": 1}, expect_error=True)
    rpc.call("set_parameters", {"patch": {"head_size": -20}, "expected_revision": 1}, expect_error=True)
    rpc.call("set_retouch_state", {"patch": {"head": None}, "expected_revision": 1}, expect_error=True)
    rpc.call("set_parameters", {"patch": {"eye_size": 20}, "expected_revision": 1}, expect_error=True)
    assert rpc.structured("get_parameters")["revision"] == 1
    Image.new("RGB", (20, 20), "red").save(source)
    result = rpc.call("export_photo", {"path": str(tmp_path / "blocked.png"), "expected_revision": 1}, expect_error=True)
    assert "source_changed" in json.dumps(result)
    assert not (tmp_path / "blocked.png").exists()


def test_stdio_guided_hair_edits_preview_atomic_clear_undo_and_recipe(rpc, tmp_path):
    source = tmp_path / "局部头发测试.png"
    pixels = np.empty((240, 320, 3), dtype=np.uint8)
    pixels[:] = (170, 140, 115)
    pixels[:90, 65:255] = (35, 28, 23)
    pixels[132:157, 255:258] = (20, 15, 12)
    Image.fromarray(pixels).save(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    opened = rpc.structured("open_photo", {"path": str(source), "expected_revision": 0})
    revision = opened["revision"]

    def preview(rev):
        value = rpc.call("render_preview", {"expected_revision": rev, "max_edge": 320})
        block = next(item for item in value["content"] if item["type"] == "image")
        with Image.open(io.BytesIO(base64.b64decode(block["data"]))) as image:
            return np.asarray(image.convert("RGB")).copy()

    # A missing or malformed guide must not commit an unusable parameter state.
    rpc.call("set_parameters", {"patch": {"hairline_shift": 30}, "expected_revision": revision}, expect_error=True)
    rpc.call("set_retouch_state", {"patch": {"hairline": {"points": [[.5, .375]], "radius": .08}},
                                   "expected_revision": revision}, expect_error=True)
    assert rpc.structured("get_parameters")["revision"] == revision
    guide = {"points": [[.25, .375], [.5, .375], [.75, .375]], "radius": .08}
    cleanup = [{"points": [[.8, .55], [.8, .65]], "radius": .008, "strength": 1}]
    drawn = rpc.structured("set_retouch_state", {"patch": {"hairline": guide}, "expected_revision": revision})
    assert drawn["has_hairline"] and drawn["retouch_counts"]["hairline_points"] == 3
    shifted = rpc.structured("set_parameters", {"patch": {"hairline_shift": 30}, "expected_revision": drawn["revision"]})
    shifted_pixels = preview(shifted["revision"])
    assert np.any(shifted_pixels != pixels), "The guided shift must move actual image pixels"
    # No face detected: hair strokes are stored but explicitly not applied ...
    blocked = rpc.structured("set_retouch_state", {"patch": {"hair_cleanup": cleanup}, "expected_revision": shifted["revision"]})
    assert blocked["hair_protection"] == {"status": "no_face", "applied": False, "allow_unprotected": False}
    np.testing.assert_array_equal(preview(blocked["revision"]), shifted_pixels)
    # ... until the user explicitly accepts editing without automatic protection.
    cleaned = rpc.structured("set_retouch_state", {"patch": {"allow_unprotected_hair": True}, "expected_revision": blocked["revision"]})
    assert cleaned["hair_protection"]["applied"]
    muted = rpc.structured("set_parameters", {"patch": {"hair_cleanup_amount": 0}, "expected_revision": cleaned["revision"]})
    np.testing.assert_array_equal(preview(muted["revision"]), shifted_pixels)
    cleaned = rpc.structured("set_parameters", {"patch": {"hair_cleanup_amount": 100}, "expected_revision": muted["revision"]})
    saved_state = rpc.structured("get_retouch_state")["retouch_state"]
    assert saved_state["hairline"] == guide and saved_state["hair_cleanup"] == cleanup
    assert cleaned["retouch_counts"]["hair_cleanup"] == 1
    rendered = preview(cleaned["revision"])
    assert np.any(rendered != shifted_pixels), "A painted dark stray-hair mark must actually be repaired"
    recipe_path = tmp_path / "头发编辑.qingying.json"
    rpc.structured("save_recipe", {"path": str(recipe_path), "expected_revision": cleaned["revision"]})
    assert json.loads(recipe_path.read_text(encoding="utf-8"))["version"] == 4

    # Invalid combined updates leave both the guide and its parameter untouched.
    bad_cleanup = [{**cleanup[0], "radius": .2}]
    rpc.call("set_retouch_state", {"patch": {"hairline": None, "hair_cleanup": bad_cleanup},
                                   "expected_revision": cleaned["revision"]}, expect_error=True)
    unchanged = rpc.structured("get_parameters")
    assert unchanged["revision"] == cleaned["revision"]
    assert unchanged["params"]["hairline_shift"] == 30 and unchanged["has_hairline"]

    cleared = rpc.structured("set_retouch_state", {"patch": {"hairline": None}, "expected_revision": cleaned["revision"]})
    assert not cleared["has_hairline"] and cleared["params"]["hairline_shift"] == 0
    assert cleared["retouch_counts"]["hair_cleanup"] == 1
    restored = rpc.structured("undo", {"expected_revision": cleared["revision"]})
    assert restored["params"]["hairline_shift"] == 30 and restored["has_hairline"]
    np.testing.assert_array_equal(preview(restored["revision"]), rendered)
    replaced = rpc.structured("set_retouch_state", {"patch": {}, "replace": True, "expected_revision": restored["revision"]})
    assert replaced["params"]["hairline_shift"] == 0 and not replaced["has_hairline"]
    assert replaced["retouch_counts"]["hair_cleanup"] == 0
    assert rpc.structured("get_retouch_state")["retouch_state"]["face"] == saved_state["face"]
    loaded = rpc.structured("load_recipe", {"path": str(recipe_path), "expected_revision": replaced["revision"]})
    assert loaded["params"]["hairline_shift"] == 30
    assert rpc.structured("get_retouch_state")["retouch_state"] == saved_state
    np.testing.assert_array_equal(preview(loaded["revision"]), rendered)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_session_undo_history_is_bounded_and_new_edit_clears_redo(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (16, 12), (90, 130, 180)).save(source)
    session = EditorSession()
    session.history_limit = 4
    session.replace_document(load_document(source), default_params(), validate_portrait_state(None))
    for exposure in (.1, .2, .3, .4, .5):
        params = copy_params = dict(session.params)
        params["exposure"] = exposure
        session.commit(copy_params, session.retouch)
    assert len(session.history) == 4
    assert session.history_index == 3
    assert session.revision == 6
    session.history_index -= 1
    session.params, session.retouch = session.history[session.history_index]
    params = dict(session.params)
    params["exposure"] = .7
    session.commit(params, session.retouch)
    assert session.history_index == len(session.history)-1
    assert not session.state()["can_redo"]


def test_stdio_hair_fill_real_texture_undo_and_recipe(rpc, tmp_path):
    source = tmp_path / "发缝纹理.png"
    y, x = np.mgrid[:180, :400].astype(np.float32)
    tone = 35+14*np.sin(y*.67+x*.055)+6*np.cos(y*1.21-x*.08)
    pixels = np.stack([tone*1.12, tone, tone*.85], -1).astype(np.uint8)
    pixels[:, 195:206] = [175, 140, 110]
    Image.fromarray(pixels).save(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    opened = rpc.structured("open_photo", {"path": str(source), "expected_revision": 0})
    revision = opened["revision"]
    stroke = {"points": [[200/399, 30/179], [200/399, 150/179]],
              "source": [120/399, 30/179], "radius": .0125, "strength": 1}
    edited = rpc.structured("set_retouch_state", {"patch": {"hair_fill": [stroke], "allow_unprotected_hair": True},
                                                  "expected_revision": revision})
    assert edited["retouch_counts"]["hair_fill"] == 1
    def preview(rev):
        value = rpc.call("render_preview", {"expected_revision": rev, "max_edge": 400})
        block = next(item for item in value["content"] if item["type"] == "image")
        with Image.open(io.BytesIO(base64.b64decode(block["data"]))) as image:
            return np.asarray(image.convert("RGB")).copy()
    filled = preview(edited["revision"])
    assert filled[40:140, 200, 0].std() > 5
    assert filled[40:140, 200].mean() < 60
    np.testing.assert_array_equal(filled[:, :190], pixels[:, :190])
    rpc.call("set_retouch_state", {"patch": {"hair_fill": [{**stroke, "radius": .03}]},
                                  "expected_revision": edited["revision"]}, expect_error=True)
    assert rpc.structured("get_parameters")["revision"] == edited["revision"]
    path = tmp_path / "发缝.qingying.json"
    rpc.structured("save_recipe", {"path": str(path), "expected_revision": edited["revision"]})
    muted = rpc.structured("set_parameters", {"patch": {"hair_fill_amount": 0}, "expected_revision": edited["revision"]})
    np.testing.assert_array_equal(preview(muted["revision"]), pixels)
    restored = rpc.structured("undo", {"expected_revision": muted["revision"]})
    np.testing.assert_array_equal(preview(restored["revision"]), filled)
    cleared = rpc.structured("set_retouch_state", {"patch": {"hair_fill": []}, "expected_revision": restored["revision"]})
    assert cleared["retouch_counts"]["hair_fill"] == 0
    loaded = rpc.structured("load_recipe", {"path": str(path), "expected_revision": cleared["revision"]})
    assert rpc.structured("get_retouch_state")["retouch_state"]["hair_fill"] == [stroke]
    np.testing.assert_array_equal(preview(loaded["revision"]), filled)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_stdio_unsupported_head_size_preserves_all_state(rpc, tmp_path):
    """Compatibility metadata must not accidentally re-enable the withdrawn feature."""
    source = tmp_path / "兼容数据.png"
    Image.new("RGB", (160, 120), (65, 115, 160)).save(source)
    legacy = validate_portrait_state(None)
    legacy["head"] = {"contour": [[.2, .1], [.8, .1], [.8, .6], [.2, .6]],
                      "anchor": [.5, .6], "neck_end": [.5, .8]}
    path = tmp_path / "兼容配方.qingying.json"
    save_recipe(path, load_document(source), default_params(), legacy)
    current = rpc.structured("load_recipe", {"path": str(path), "expected_revision": 0})
    before_retouch = rpc.structured("get_retouch_state")
    assert before_retouch["retouch_state"]["head"] == legacy["head"]
    assert before_retouch["head_adjustment_supported"] is False
    for amount in (-20, 20):
        rejected = rpc.call("set_parameters", {"patch": {"exposure": .5, "head_size": amount},
                                              "expected_revision": current["revision"]}, expect_error=True)
        assert "不支持" in json.dumps(rejected, ensure_ascii=False)
        assert rpc.structured("get_parameters") == current
        assert rpc.structured("get_retouch_state") == before_retouch
    # A valid manual edit and undo still work after rejected combined updates.
    changed = rpc.structured("set_parameters", {"patch": {"exposure": .25}, "expected_revision": current["revision"]})
    restored = rpc.structured("undo", {"expected_revision": changed["revision"]})
    assert restored["params"] == current["params"]
    assert rpc.structured("get_retouch_state")["retouch_state"] == legacy


def test_stdio_project_workflow_no_clobber_and_retained_local_edits(rpc,tmp_path):
    """A retoucher can finish a set and reopen it in the desktop app."""
    from qingying import local_masks,catalog,recipe
    photos=[tmp_path/f"客户 0{i}.png" for i in (1,2,3)]
    for p in photos:
        make_source(p)
    first=tmp_path/"初选.qystudio"
    second=tmp_path/"二校.qystudio"
    third=tmp_path/"三校.qystudio"
    create=dict(path=str(first),photos=[str(p) for p in photos],expected_revision=0)
    assert rpc.structured("create_project",create)["count"]==3
    original=first.read_bytes()
    rpc.call("create_project",create,expect_error=True)
    listed=rpc.structured("list_project",dict(path=str(first),offset=1,limit=1))
    assert [r["index"] for r in listed["photos"]]==[1] and listed["count"]==3
    assessed=rpc.structured("cull_project",dict(path=str(first),indices=[2,0],detect_people=False))
    assert [r["index"] for r in assessed["rows"]]==[2,0]
    assert first.read_bytes()==original
    rpc.call("open_project_photo",dict(path=str(first),index=4,expected_revision=0),expect_error=True)
    open_result=rpc.structured("open_project_photo",dict(path=str(first),index=0,expected_revision=0))
    assert open_result["source"]["path"]==str(photos[0])
    options=dict(expected_revision=1,intent="balance")
    suggested=rpc.structured("analyze_photo",options)
    assert suggested["revision"]==1 and not suggested["applied"]
    applied=rpc.structured("apply_auto",options)
    assert applied["revision"]==2 and applied["analysis"]["patch"]==suggested["patch"]
    rpc.call("apply_auto",options,expect_error=True)
    radial=local_masks.new_mask("radial")
    radial["adjust"]["exposure"]=.44
    new=rpc.structured("set_retouch_state",dict(patch={"masks":[radial],"frame":{"bounds":[.1,.1,.9,.9]}},
                                                 expected_revision=2))
    assert new["revision"]==3 and new["source"]["output_size"]==[160,256]
    mask=rpc.call("render_mask",dict(layer_index=0,expected_revision=3,max_edge=256))
    data=next(k["data"] for k in mask["content"] if k["type"]=="image")
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        assert im.mode=="L" and im.getextrema()==(0,255)
    preset=tmp_path/"布光.qypreset"
    save=dict(path=str(preset),name="布光",groups=["light","color"],expected_revision=3)
    rpc.structured("save_preset",save)
    rpc.call("save_preset",save,expect_error=True)
    assert "masks" not in json.loads(preset.read_text("utf8"))["values"]
    commit=dict(path=str(first),output_project=str(second),index=1,expected_revision=3)
    rpc.call("save_project_photo",commit,expect_error=True)
    assert not second.exists()
    rpc.structured("save_project_photo",{**commit,"index":0})
    assert catalog.open_project(second).states[str(photos[0])]["snapshot"][1]["masks"]==[radial]
    assert first.read_bytes()==original
    params=dict(path=str(second),output_project=str(third),indices=[1,2],preset_path=str(preset),
                expected_revision=3)
    out=rpc.structured("develop_project",params)
    assert out["published"] and len(out["results"])==2
    rpc.call("develop_project",params,expect_error=True)
    updated=catalog.open_project(third)
    assert updated.selection==[str(p) for p in photos[1:]]
    assert updated.states[str(photos[0])]["snapshot"][1]["masks"]==[radial]
    assert updated.states[str(photos[1])]["snapshot"][1].get("masks",[])==[]
    exported=rpc.structured("export_project",dict(path=str(third),indices=[0,1],output_dir=str(tmp_path/"成片"),
        expected_revision=3,options=dict(ext=".png",depth=16,profile="displayp3",sidecar=True)))
    assert [r["size"] for r in exported["results"]]==[[160,256],[200,320]]
    for row in exported["results"]:
        assert Path(row["output"]).read_bytes()[24]==16
        assert recipe.load_recipe(row["recipe"])["source"]["sha256"]==row["sha256"]
    result=rpc.structured("export_photo",dict(path=str(tmp_path/"单张.tif"),depth=16,
                                                 profile="adobergb",expected_revision=3))
    assert result["bits_per_channel"]==16 and result["width"]==160
    assert rpc.structured("get_parameters")["revision"]==3
    rpc.structured("open_photo",dict(path=str(photos[1]),expected_revision=3))
    p=rpc.structured("apply_preset",dict(path=str(preset),expected_revision=4))
    assert p["params"]["exposure"]==applied["params"]["exposure"]
    photos[2].write_bytes(b"replaced")
    failed=tmp_path/"原片被替换.qystudio"
    report=rpc.structured("develop_project",{**params,"output_project":str(failed),"expected_revision":p["revision"]})
    assert not report["published"] and not failed.exists()
    assert report["results"][1]["status"]=="failed"


def test_stdio_direction_on_real_photo(rpc,tmp_path):
    src=APP.parent/"samples/photos/external-face.jpg"
    if not src.is_file():
        pytest.skip("Optional studio fixture")
    cap=rpc.structured("get_capabilities")
    assert len(cap["portrait_directions"]["looks"])==12
    for kind in ("looks","makeup"):
        rows=cap["portrait_directions"][kind]
        assert {r["family"] for r in rows}=={"women","men"}
        assert len({r["id"] for r in rows if r["family"]=="men"})==6
    current=rpc.structured("open_photo",dict(path=str(src),expected_revision=0))
    opts=dict(intent="cover",look="hero",shape=72,makeup="cocoa",include_light=False,
              include_scene=False,include_detail=False,include_hair=False,expected_revision=current["revision"])
    report=rpc.structured("analyze_photo",opts)
    assert report["direction"]["look"]=="hero" and "exposure" not in report["patch"]
    active=rpc.structured("apply_auto",opts)
    assert active["analysis"]["patch"]==report["patch"]
    assert active["params"]["lip_color"]=="milktea"
    for k in ("selected_skin","hair","background"):
        result=rpc.call("render_mask",dict(expected_revision=active["revision"],kind=k,max_edge=360))
        data=next(k["data"] for k in result["content"] if k["type"]=="image")
        with Image.open(io.BytesIO(base64.b64decode(data))) as im:
            assert im.mode=="L" and max(im.size)==360
    changed=rpc.structured("apply_auto",{**opts,"scope":"makeup","makeup":"rouge",
                                                 "expected_revision":active["revision"]})
    assert changed["params"]["lip_color"]=="classic_red"
    assert changed["params"]["eye_height"]==active["params"]["eye_height"]
    assert changed["params"]["skin_smooth"]==active["params"]["skin_smooth"]
    undo=rpc.structured("undo",dict(expected_revision=changed["revision"]))
    assert undo["params"]==active["params"]
