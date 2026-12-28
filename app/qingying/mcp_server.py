"""Official-SDK stdio MCP adapter for a separate, offline editing session.

This server does not attach to or automate the graphical application. The shared
artifact is a Qingying recipe. There are no model/API-key, shell, or code tools.
"""
from __future__ import annotations

import copy
from functools import wraps
import importlib
import importlib.metadata
import io
import logging
import os
from pathlib import Path
import threading
from typing import Annotated, Any, Callable

import numpy as np
from PIL import Image as PILImage
from mcp.server import MCPServer
from mcp.server.mcpserver import Image as MCPImage
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import hair_pipeline,hair_specs
from . import engine, recipe, framing, local_masks, people, batch, sync, catalog, __version__,analysis,beauty,treatments

Revision = Annotated[int, Field(strict=True, ge=0, description="Latest session revision from get_parameters; stale edits are rejected.")]
AbsolutePath = Annotated[str, Field(strict=True, min_length=1, max_length=32768, description="Absolute local filesystem path; no URLs.")]
PreviewEdge = Annotated[int, Field(strict=True, ge=64, le=2048)]
READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
EDIT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


def _absolute_path(path: str) -> Path:
    if not isinstance(path, str) or not path or "\x00" in path or len(path) > 32768:
        raise ValueError("请提供有效的本地绝对路径")
    value = Path(path).expanduser()
    if not value.is_absolute():
        raise ValueError("路径必须是本地绝对路径，不能使用相对路径或 URL")
    return value.resolve()


def _merge(base: dict, patch: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parameter_schema() -> dict:
    if callable(getattr(recipe, "parameter_schema", None)):
        schema = copy.deepcopy(recipe.parameter_schema())
        schema.get("properties", {}).pop("head_size", None)
        if "required" in schema:
            schema["required"] = [name for name in schema["required"] if name != "head_size"]
        return schema
    # Transitional fallback while older application packages are upgraded.
    properties = {}
    defaults = recipe.default_params()
    ranges = getattr(recipe, "_RANGES", {})
    point = {"type": "array", "minItems": 2, "maxItems": 2,
             "items": {"type": "number", "minimum": 0, "maximum": 1}}
    for key, value in defaults.items():
        if key == "head_size":
            continue
        if key in ranges:
            lo, hi = ranges[key]
            properties[key] = {"type": "number", "minimum": lo, "maximum": hi, "default": value}
        elif key == "curve":
            properties[key] = {"type": "array", "minItems": 2, "maxItems": 32, "items": point,
                               "default": value, "description": "x starts at 0, ends at 1, and must strictly increase."}
        elif key == "hsl":
            group = {"type": "object", "additionalProperties": False,
                     "properties": {component: {"type": "number", "minimum": -100, "maximum": 100}
                                    for component in ("h", "s", "l")}}
            properties[key] = {"type": "object", "additionalProperties": False,
                               "properties": {name: copy.deepcopy(group) for name in recipe.HSL_NAMES}, "default": value}
        elif isinstance(value, str):
            properties[key] = {"type": "string", "default": value}
        elif isinstance(value, (float, int)):
            properties[key] = {"type": "number", "default": value}
    return {"type": "object", "additionalProperties": False, "properties": properties}


def _retouch_schema() -> dict:
    point = {"type": "array", "minItems": 2, "maxItems": 2,
             "items": {"type": "number", "minimum": 0, "maximum": 1}}
    points = {"type": "array", "minItems": 1, "maxItems": 10000, "items": point}

    def object_schema(properties: dict) -> dict:
        return {"type": "object", "additionalProperties": False,
                "required": list(properties), "properties": properties}

    strength = {"type": "number", "minimum": 0, "maximum": 1}
    radius = {"type":"number","minimum":0,"maximum":.3}
    line = {"type":"array","items":point,"minItems":1,"maxItems":5000}
    def path_schema(modes,minimum,maximum,**options):
        return {"type":"object","additionalProperties":False,
                "required":["mode","points","strength","radius"],
                "properties":{"mode":{"enum":modes},"radius":radius,"strength":strength,
                    "points":{**line,"minItems":minimum,"maxItems":maximum},**options}}

    return {"type": "object", "additionalProperties": False, "properties": {
        "strokes": {"type": "array", "maxItems": 2000, "items": object_schema({
            "mode": {"enum": ["add", "erase"]}, "points": points,
            "radius": {"type": "number", "exclusiveMinimum": 0, "maximum": .5}})},
        "spots": {"type": "array", "maxItems": 2000, "items": object_schema({
            "mode": {"enum": ["heal", "clone", "smart"]}, "source": point, "target": point,
            "radius": {"type": "number", "minimum": 0, "maximum": .2}, "strength": strength})},
        "local_strokes": {"type": "array", "maxItems": 2000, "items": object_schema({
            "mode": {"enum": ["dodge", "burn", "saturation", "soften"]}, "points": points,
            "radius": {"type": "number", "minimum": 0, "maximum": .3}, "strength": strength})},
        "frame": framing.schema(),
        "masks": local_masks.schema(),
        "liquify_protect":{"type":"array","maxItems":2000,"items":object_schema({
            "mode":{"enum":["add","erase"]},"radius":radius,"points":line})},
        "liquify":{"type":"array","maxItems":500,"items":{"oneOf":[
            object_schema({"mode":{"enum":["push","grow","shrink"]},"start":point,"end":point,
                           "radius":radius,"strength":strength}),
            path_schema(["push_path"],2,5000,hardness=strength),
            path_schema(["grow","shrink"],1,1,duration={"type":"number","minimum":0,"maximum":10}),
            path_schema(["restore"],1,5000)]}},
        "hairline": {"anyOf": [{"type": "null"}, object_schema({
            "points": {"type": "array", "minItems": 2, "maxItems": 2000, "items": point},
            "radius": {"type": "number", "minimum": .005, "maximum": .2}})],
            "description": "Open guide drawn along the actual hairline; hairline_shift moves existing pixels locally, not hair generation. Null removes the guide and atomically resets hairline_shift to zero."},
        "hair_cleanup": {"type": "array", "maxItems": 200, "items": object_schema({
            "points": {"type": "array", "minItems": 1, "maxItems": 2000, "items": point},
            "radius": {"type": "number", "minimum": .0001, "maximum": .02},
            "strength": strength}),
            "description": "Fine user-directed local repair strokes over stray hair; not automatic whole-head hair detection."},
        "hair_restore": {"type":"array","maxItems":200,"items":object_schema({
            "points":{"type":"array","minItems":1,"maxItems":2000,"items":point},
            "radius":{"type":"number","minimum":.0001,"maximum":.1},
            "strength":strength,"target":{"type":"string","enum":["all","stray","part","color"]}}),
            "description":"Paint back the pre-effect pixels of automatic hair cleanup, colour or fill only."},
        "hair_fill": {"type": "array", "maxItems": 200, "items": object_schema({
            "points": {"type": "array", "minItems": 1, "maxItems": 2000, "items": point},
            "source": point, "radius": {"type": "number", "minimum": .0001, "maximum": .02},
            "strength": strength}),
            "description": "Copy nearby real hair texture into a painted part. Source aligns to the first destination point; the offset stays fixed for the whole stroke. Choose similarly directed/lit donor hair, not scalp. No generative hair synthesis."},
        "allow_unprotected_hair": {"type": "boolean",
            "description": "Hair strokes never write or sample the eyes, lashes, brows, lips or nostrils of the detected faces, also after another face is selected. When no face gives trustworthy protection, hair strokes are NOT applied (state hair_protection.applied=false) unless this is true, which records the user's explicit consent to edit without automatic protection."},
    }, "description": "Coordinates refer to the EXIF-oriented source before geometry; brush radii are fractions of image width. Face is selected using select_face, not injected. Arrays and hairline are replaced as whole values. At most 100000 points total."}


class EditorSession:
    """One image, one monotonic revision counter, and bounded undo history."""

    def __init__(self):
        self.lock = threading.RLock()
        self.doc: engine.Document | None = None
        self.params = recipe.default_params()
        self.retouch = recipe.validate_portrait_state(None)
        self.revision = 0
        self.faces: list[dict] = []
        self.previews: dict[int, engine.Document] = {}
        self.history: list[tuple[dict, dict]] = []
        self.history_index = -1
        self.history_limit = 100

    def check_revision(self, expected: int) -> None:
        if type(expected) is not int or expected < 0:
            raise ValueError("expected_revision 必须是非负整数")
        if expected != self.revision:
            raise ValueError(f"revision_conflict: expected_revision={expected}, current_revision={self.revision}; call get_parameters and retry with the latest state")

    def require_photo(self) -> engine.Document:
        if self.doc is None:
            raise ValueError("no_photo: 请先使用 open_photo 打开照片")
        return self.doc

    def preview(self, max_edge: int) -> engine.Document:
        document = self.require_photo()
        if max_edge not in self.previews:
            if len(self.previews) >= 3:
                self.previews.pop(next(iter(self.previews)))
            self.previews[max_edge] = engine.prepare_preview(document, max_edge)
        return self.previews[max_edge]

    def snapshot(self) -> tuple[dict, dict]:
        return copy.deepcopy(self.params), copy.deepcopy(self.retouch)

    def state(self) -> dict:
        source = None
        if self.doc is not None:
            from .optics import profile_info
            source = {"path": self.doc.path, "sha256": self.doc.source_hash,
                      "output_size": list(framing.final_size(self.doc.width,self.doc.height,self.retouch.get("frame"))),
                      "width": self.doc.width, "height": self.doc.height,
                      "has_alpha": self.doc.alpha is not None, "color_note": self.doc.icc_note,
                      "metadata": copy.deepcopy(self.doc.metadata), "optics": profile_info(self.doc)}
        face = self.retouch.get("face")
        return {"revision": self.revision, "source": source,
                "params": {key: copy.deepcopy(value) for key, value in self.params.items() if key != "head_size"},
                "selected_face_bbox": None if face is None else copy.deepcopy(face["bbox"]),
                "detected_face_count": len(self.faces),
                "retained_people":len(self.retouch.get("people",[])) + int(bool(face)),
                "retouch_counts": {**{key: len(self.retouch.get(key, [])) for key in ("strokes", "spots", "local_strokes", "liquify", "liquify_protect","hair_cleanup", "hair_fill","hair_restore","masks")},
                                   "hairline_points": len((self.retouch.get("hairline") or {}).get("points", []))},
                "has_hairline": self.retouch.get("hairline") is not None,
                "hair_protection": self.hair_protection(),
                "can_undo": self.history_index > 0,
                "can_redo": self.history_index + 1 < len(self.history),
                "session_scope": "independent_headless_session_not_current_GUI"}

    def hair_protection(self) -> dict | None:
        if self.doc is None or not (self.retouch.get("hair_cleanup") or self.retouch.get("hair_fill")):
            return None
        from .hair_masks import hair_edit_guard
        _, status, allowed = hair_edit_guard((self.doc.height, self.doc.width), self.retouch)
        return {"status": status, "applied": allowed,
                "allow_unprotected": bool((self.retouch.get("hair_protect") or {}).get("allow_unprotected"))}

    def pin_hair_faces(self, candidate: dict, allow: bool | None = None) -> None:
        """Remember every detected face (and the selected one) with the hair strokes."""
        if not (candidate.get("hair_cleanup") or candidate.get("hair_fill")):
            candidate.pop("hair_protect", None)
            return
        from .hair_masks import remember_faces
        candidate["hair_protect"] = remember_faces(candidate, [*self.faces, candidate.get("face")], allow)

    @staticmethod
    def check_hand_selection(document,state):
        if any("hands" in (m["kind"],m.get("qualifier")) for m in state.get("masks",())):
            from . import hand_masks
            preview=engine.prepare_preview(document,640)
            if not hand_masks.detect(preview) or not hand_masks.mask(preview).any():
                raise ValueError("没有定位到手部，请使用画笔选区")

    def commit(self, params: dict, retouch: dict) -> dict:
        normalized = recipe.validate_params(params)
        state = recipe.validate_portrait_state(retouch)
        state=hair_pipeline.with_context(normalized,state,self.faces)
        if normalized == self.params and state == self.retouch:
            return self.state()
        if normalized.get("lut_path"):
            normalized["lut_path"] = str(_absolute_path(normalized["lut_path"]))
        # A small real render rejects unusable face/mask/LUT/film combinations
        # before committing, leaving the previous valid state and undo intact.
        if state.get("masks")!=self.retouch.get("masks"):
            self.check_hand_selection(self.require_photo(),state)
        engine.render_with_alpha(self.preview(384), normalized, portrait_state=state)
        self.params, self.retouch = normalized, state
        del self.history[self.history_index + 1:]
        self.history.append(self.snapshot())
        if len(self.history) > self.history_limit:
            self.history.pop(0)
        self.history_index = len(self.history) - 1
        self.revision += 1
        return self.state()

    def replace_document(self, document: engine.Document, params: dict, retouch: dict) -> dict:
        normalized = recipe.validate_params(params)
        state = recipe.validate_portrait_state(retouch)
        if normalized.get("lut_path"):
            normalized["lut_path"] = str(_absolute_path(normalized["lut_path"]))
        self.check_hand_selection(document,state)
        engine.render_with_alpha(engine.prepare_preview(document, 384), normalized, portrait_state=state)
        self.doc = document
        self.params, self.retouch = normalized, state
        self.faces = []
        self.previews.clear()
        self.history = [self.snapshot()]
        self.history_index = 0
        self.revision += 1
        return self.state()

    def verify_source(self) -> None:
        document = self.require_photo()
        if engine.hash_file(document.path) != document.source_hash:
            raise ValueError("source_changed: 原始照片在导入后已被外部修改，请重新打开再保存或导出")

    def output_path(self, path: str, overwrite: bool, extensions: set[str]) -> Path:
        target = _absolute_path(path)
        document = self.require_photo()
        source = Path(document.path).resolve()
        if target == source or (target.exists() and os.path.samefile(target, source)):
            raise ValueError("不能覆盖原始照片")
        if target.suffix.lower() not in extensions:
            raise ValueError(f"输出扩展名必须为 {', '.join(sorted(extensions))}")
        if target.exists() and not overwrite:
            raise ValueError("output_exists: 目标文件已存在；选择新路径，或明确设置 overwrite=true")
        if target.exists() and not target.is_file():
            raise ValueError("输出路径必须是文件")
        return target


def _tool_errors(function: Callable) -> Callable:
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            raise ToolError(str(error)) from error
    return wrapped


def create_server(session: EditorSession | None = None) -> MCPServer:
    state = session if session is not None else EditorSession()
    server = MCPServer(
        "Silverlay Local Photo Editor", version=__version__, log_level="WARNING",
        instructions=("Offline local photo editing in an independent headless session, not the current GUI. "
                      "First read get_capabilities/get_parameter_schema/get_parameters. All edits need the latest expected_revision. "
                      "Photos and recipes use absolute local paths. Preview before exporting. Save a recipe for GUI handoff. "
                      "Automatic men's and women's style suggestions are editable, not identity facts. "
                      "Use subject=neutral for non-classifying commercial treatment. "
                      "Use get_parameters(include_hair_analysis=true) after select_face to check local slider support. Manual brushes remain independent. "
                      "No shell/code execution, model inference API, or network upload tools are exposed."),
    )

    @server.tool(annotations=READ)
    @_tool_errors
    def get_capabilities() -> dict[str, Any]:
        """Describe actual local capabilities, file formats, limits, and headless session scope."""
        return {"server": "Silverlay Local Photo Editor", "sdk_version": importlib.metadata.version("mcp"),
                "transport": "stdio", "offline": True, "controls_current_gui": False,
                "input_extensions": sorted(engine.SUPPORTED_EXTENSIONS),
                "output_extensions": sorted(engine.RASTER_EXTENSIONS),
                "output_bits_per_channel":{"jpg":[8],"png":[8,16],"tif":[8,16]},
                "profiles":sorted(engine.PROFILES),"version":__version__,
                "preset_groups":{k:v[0] for k,v in sync.GROUPS.items()},
                "auto_intents":analysis.INTENTS,"portrait_directions":beauty.catalog(),
                "subject_treatments":treatments.catalog(),
                "working_color": "float32 linear sRGB; display/creative LUTs use sRGB",
                "max_input_pixels": getattr(engine, "MAX_IMAGE_PIXELS", None),
                "preview_long_edge": {"minimum": 64, "maximum": 2048, "default": 1200},
                "coordinates": "normalized EXIF-oriented source, before geometry; radii as fractions of image width",
                "hair_controls":{"per_face":list(hair_specs.PERSON),
                    "shape_plus":"raise or expand","hairline_auto":"positive up",
                    "dye_colours":{k:v[0] for k,v in hair_specs.SWATCHES.items()},
                    "root_balance":"negative towards ends, positive towards roots",
                    "legacy":"hairline_shift requires a guide and uses positive down"},
                "portrait_router":{"family":["women","men","neutral"],"automatic":"subject=auto, look=per_photo",
                    "override":["f_auto","m_auto","neutral"],"adult_only":True,"offline":True},
                "xmp_marks":{"ratings":[-1,0,1,2,3,4,5],"labels":list(catalog.LABELS),
                    "max_items":100,"embedded":False,"review_required":True},
                "revision_guard": True, "undo_history_limit": state.history_limit,
                "face_scope": "Up to five independent faces. Left/right trims refer to the image. No identity recognition.",
                "hand_off": "save_recipe then open that recipe in the desktop GUI",
                "limitations": ["RAW support depends on the model and encoding. Linear sRGB working space.", "No generative retouching", "No hosted model/API calls"]}

    @server.tool(annotations=READ)
    @_tool_errors
    def get_parameter_schema() -> dict[str, Any]:
        """Get authoritative adjustment defaults/ranges/enums and retouch record JSON schemas."""
        defaults = {key: value for key, value in recipe.default_params().items() if key != "head_size"}
        return {"params": _parameter_schema(), "defaults": defaults, "retouch_patch": _retouch_schema()}

    @server.tool(annotations=READ)
    @_tool_errors
    def list_styles() -> dict[str, Any]:
        """List installed portrait treatments and filter styles by stable ID, with descriptions."""
        module = importlib.import_module("qingying.styles")
        return {**module.get_style_catalog(),**beauty.catalog()}

    @server.tool(annotations=READ)
    @_tool_errors
    def list_film_profiles() -> dict[str, Any]:
        """List installed film/paper profiles from the local film module."""
        module = importlib.import_module("qingying.film")
        from .film_presets import catalog
        return {**module.list_profiles(), "presets":catalog()}

    @server.tool(annotations=READ)
    @_tool_errors
    def get_parameters(include_hair_analysis:bool=False) -> dict[str, Any]:
        """Read the current revision and parameters. Optionally measure the selected person's hair
        and report usable sliders with reasons for skipped areas. Does not change the revision."""
        with state.lock:
            result=state.state()
            if include_hair_analysis:
                result["hair_analysis"]=hair_pipeline.inspect(state.require_photo(),state.retouch,state.faces)
            return result

    @server.tool(annotations=EDIT)
    @_tool_errors
    def open_photo(path: AbsolutePath, expected_revision: Revision) -> dict[str, Any]:
        """Open a real local photo, reset edits/undo history, and increment revision. Source is read-only."""
        with state.lock:
            state.check_revision(expected_revision)
            document = engine.load_document(_absolute_path(path))
            return state.replace_document(document, recipe.default_params(), recipe.validate_portrait_state(None))

    @server.tool(annotations=READ)
    @_tool_errors
    def detect_faces(expected_revision: Revision) -> dict[str, Any]:
        """Detect face landmarks on an unedited local proxy; return selectable IDs/bounds, without selecting one."""
        with state.lock:
            state.check_revision(expected_revision)
            found = batch._detect(state.require_photo())
            found = people.photo_faces(state.retouch,found)
            state.faces = copy.deepcopy(found)
            return {"revision": state.revision, "faces": [{"face_id": index, "bbox": face["bbox"],
                    "landmark_count": len(face["landmarks"])} for index, face in enumerate(found)],
                    "selection_changed": False, "identity_recognition": False}

    @server.tool(annotations=EDIT)
    @_tool_errors
    def select_face(face_id: Annotated[int, Field(strict=True, ge=0)], expected_revision: Revision) -> dict[str, Any]:
        """Select a detected face; existing image-coordinate brush records remain editable."""
        with state.lock:
            state.check_revision(expected_revision)
            state.require_photo()
            if face_id >= len(state.faces):
                raise ValueError("face_id 无效；请先调用 detect_faces 获取当前照片的人脸列表")
            candidate = copy.deepcopy(state.retouch)
            # Pin the faces protected so far before the selection moves.
            state.pin_hair_faces(candidate)
            params,candidate=people.select_person(state.params,candidate,state.faces[face_id])
            return state.commit(params,candidate)

    @server.tool(annotations=EDIT)
    @_tool_errors
    def set_parameters(patch: dict[str, Any], expected_revision: Revision, reset: bool = False) -> dict[str, Any]:
        """Atomically merge validated parameters (including nested HSL); optionally reset parameters first. Brush records are preserved."""
        with state.lock:
            state.check_revision(expected_revision)
            state.require_photo()
            if "head_size" in patch and patch["head_size"] != 0:
                raise ValueError("当前发布版不支持整体头部大小调整")
            base = recipe.default_params() if reset else state.params
            return state.commit(_merge(base, patch), state.retouch)

    def _face_plan_context() -> dict:
        from .face_planner import context
        doc = state.require_photo()
        return context(state.retouch.get("face"), doc.width, doc.height,
                       doc.source_hash, state.revision)

    @server.tool(annotations=READ)
    @_tool_errors
    def get_face_plan_context(expected_revision: Revision) -> dict[str, Any]:
        """Read geometry evidence/allowed operations for a selected face. No beauty score or VLM inference. Inspect original preview before proposing."""
        with state.lock:
            state.check_revision(expected_revision)
            return _face_plan_context()

    @server.tool(annotations=READ)
    @_tool_errors
    def validate_face_plan(plan: dict[str, Any], expected_revision: Revision) -> dict[str, Any]:
        """Validate an external visual-model or human proposal; return bounded original/light/proposed patches, without changing editor state."""
        from .face_planner import candidates
        with state.lock:
            state.check_revision(expected_revision)
            return candidates(plan, _face_plan_context(), state.params)

    @server.tool(annotations=READ)
    @_tool_errors
    def preview_face_plan(plan: dict[str, Any], candidate_id: str, expected_revision: Revision,
                          max_edge: PreviewEdge = 1200) -> MCPImage:
        """Render a validated targeted candidate without committing it. Apply a chosen patch using set_parameters after review; undo remains available."""
        from .face_planner import candidates
        with state.lock:
            state.check_revision(expected_revision)
            result = candidates(plan, _face_plan_context(), state.params)
            found = [c for c in result['candidates'] if c['id'] == candidate_id]
            if not found:
                raise ValueError('unknown candidate_id')
            params = recipe.validate_params(_merge(state.params, found[0]['patch']))
            rgb, alpha = engine.render_with_alpha(state.preview(max_edge), params, portrait_state=state.retouch)
            pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            if alpha is not None:
                pixels = np.dstack([pixels, np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
            buffer = io.BytesIO()
            PILImage.fromarray(pixels).save(buffer, format='PNG', icc_profile=engine.SRGB_ICC)
            return MCPImage(data=buffer.getvalue(), format='png')

    @server.tool(annotations=READ)
    @_tool_errors
    def get_retouch_state(include_landmarks: bool = False) -> dict[str, Any]:
        """Read reversible brushes, repairs and hair_fill. Face is read-only here; use select_face to change it. Legacy head data is compatibility metadata only, with no supported adjustment."""
        with state.lock:
            value = copy.deepcopy(state.retouch)
            if value.get("face") is not None and not include_landmarks:
                value["face"].pop("landmarks", None)
            if not include_landmarks:
                for record in value.get("people",[]):
                    record["face"].pop("landmarks",None)
            if value.get("hair_protect") is not None and not include_landmarks:
                value["hair_protect"]["faces"] = len(value["hair_protect"]["faces"])
            return {"revision": state.revision, "retouch_state": value,
                    "face_edit_method": "select_face", "head_adjustment_supported": False, "radius_basis": "image_width"}

    @server.tool(annotations=EDIT)
    @_tool_errors
    def set_retouch_state(patch: dict[str, Any], expected_revision: Revision, replace: bool = False) -> dict[str, Any]:
        """Atomically replace supplied arrays or hairline guide; replace=true clears omitted records while preserving face and compatibility metadata. Removing the guide resets hairline_shift in the same undo step. Hair fill uses real donor texture; hair cleanup repairs local strokes."""
        with state.lock:
            state.check_revision(expected_revision)
            state.require_photo()
            allowed = set(_retouch_schema()["properties"])
            if set(patch)-allowed:
                raise ValueError("不支持的修饰字段，人脸请用 select_face")
            patch = copy.deepcopy(patch)
            allow = patch.pop("allow_unprotected_hair", None)
            if allow is not None and not isinstance(allow, bool):
                raise ValueError("allow_unprotected_hair 必须是 true 或 false")
            candidate = recipe.validate_portrait_state(None) if replace else copy.deepcopy(state.retouch)
            if replace and state.retouch.get("hair_protect"):
                # A recipe may be reloaded without re-running detection. Replacing
                # stroke arrays cannot silently discard the previous faces; don't
                # carry over an incomplete-protection override on replace.
                candidate["hair_protect"] = copy.deepcopy(state.retouch["hair_protect"])
                candidate["hair_protect"]["allow_unprotected"] = False
            candidate["face"] = copy.deepcopy(state.retouch["face"])
            candidate["head"] = copy.deepcopy(state.retouch.get("head"))
            if state.retouch.get("people"):
                candidate["people"]=copy.deepcopy(state.retouch["people"])
            candidate.update(patch)
            state.pin_hair_faces(candidate, allow)
            params = copy.deepcopy(state.params)
            if candidate.get("hairline") is None and params.get("hairline_shift", 0) != 0:
                params["hairline_shift"] = 0
            return state.commit(params, candidate)

    @server.tool(annotations=EDIT)
    @_tool_errors
    def undo(expected_revision: Revision) -> dict[str, Any]:
        """Undo one successful parameter/face/retouch change; revision remains monotonic."""
        with state.lock:
            state.check_revision(expected_revision)
            state.require_photo()
            if state.history_index <= 0:
                raise ValueError("没有可撤销的编辑")
            state.history_index -= 1
            state.params, state.retouch = copy.deepcopy(state.history[state.history_index])
            state.revision += 1
            return state.state()

    @server.tool(annotations=EDIT)
    @_tool_errors
    def redo(expected_revision: Revision) -> dict[str, Any]:
        """Redo an undone edit; a new edit after undo clears the redo branch."""
        with state.lock:
            state.check_revision(expected_revision)
            state.require_photo()
            if state.history_index + 1 >= len(state.history):
                raise ValueError("没有可重做的编辑")
            state.history_index += 1
            state.params, state.retouch = copy.deepcopy(state.history[state.history_index])
            state.revision += 1
            return state.state()

    @server.tool(annotations=READ)
    @_tool_errors
    def render_preview(expected_revision: Revision, max_edge: PreviewEdge = 1200, before: bool = False) -> MCPImage:
        """Return a real PNG MCP image for the specified revision; before=true shows the unedited source. No file is written."""
        with state.lock:
            state.check_revision(expected_revision)
            proxy = state.preview(max_edge)
            params = recipe.default_params() if before else state.params
            retouch = recipe.validate_portrait_state(None) if before else state.retouch
            rgb, alpha = engine.render_with_alpha(proxy, params, portrait_state=retouch)
            pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            if alpha is not None:
                pixels = np.dstack([pixels, np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
            buffer = io.BytesIO()
            PILImage.fromarray(pixels).save(buffer, format="PNG", icc_profile=engine.SRGB_ICC)
            return MCPImage(data=buffer.getvalue(), format="png")

    @server.tool(annotations=WRITE)
    @_tool_errors
    def save_recipe(path: AbsolutePath, expected_revision: Revision, overwrite: bool = False) -> dict[str, Any]:
        """Save the full reversible recipe for reopening in the GUI; never overwrite the source photo. Existing outputs require overwrite=true."""
        with state.lock:
            state.check_revision(expected_revision)
            state.verify_source()
            target = state.output_path(path, overwrite, {".json"})
            recipe.save_recipe(target, state.require_photo(), state.params, state.retouch,overwrite=overwrite)
            return {"revision": state.revision, "path": str(target), "sha256": engine.hash_file(target),
                    "gui_handoff": "Open this recipe in the desktop application; this MCP session does not control its current window."}

    @server.tool(annotations=EDIT)
    @_tool_errors
    def load_recipe(path: AbsolutePath, expected_revision: Revision, source_path_override: AbsolutePath | None = None) -> dict[str, Any]:
        """Open a saved recipe and its source in this headless session. Optional relocated source must match the saved SHA-256."""
        with state.lock:
            state.check_revision(expected_revision)
            saved = recipe.load_recipe(_absolute_path(path))
            source = _absolute_path(source_path_override if source_path_override is not None else saved["source"]["path"])
            document = engine.load_document(source)
            if document.source_hash != saved["source"]["sha256"]:
                raise ValueError("source_hash_mismatch: 配方和原照片内容不匹配，未应用编辑")
            return state.replace_document(document, saved["params"], saved["portrait_state"])

    @server.tool(annotations=WRITE)
    @_tool_errors
    def export_photo(path: AbsolutePath, expected_revision: Revision,
                     quality: Annotated[int, Field(strict=True, ge=1, le=100)] = 95,
                     overwrite: bool = False, depth: int | None = None, max_edge: int | None = None,
                     profile: str = "srgb") -> dict[str, Any]:
        """Recompute from the source. JPEG 8 bit, PNG/TIFF 8 or 16 bit. Embedded ICC. Optional long edge never upscales."""
        with state.lock:
            state.check_revision(expected_revision)
            state.verify_source()
            target = state.output_path(path, overwrite, engine.RASTER_EXTENSIONS)
            document = state.require_photo()
            engine.export_document(document,state.params,target,quality=quality,portrait_state=state.retouch,
                                   profile=profile,depth=depth,max_edge=max_edge,overwrite=overwrite)
            with PILImage.open(target) as saved:
                width,height=saved.size
            return {"revision":state.revision,"path":str(target),"width":width,"height":height,
                    "sha256":engine.hash_file(target),"bits_per_channel":depth or (16 if target.suffix.lower() in engine.TIFF_EXTENSIONS else 8),
                    "color_space":{"srgb":"sRGB","displayp3":"Display P3","adobergb":"Adobe RGB (1998)"}[profile]}

    from .mcp_studio import register
    register(server,state,_tool_errors,READ,EDIT,WRITE)
    from .mcp_xmp import register as register_xmp
    register_xmp(server,state,_tool_errors,READ,WRITE)

    return server


def main() -> None:
    # stdout belongs only to MCP JSON-RPC. No browser, socket listener or GUI.
    logging.basicConfig(stream=__import__("sys").stderr, level=logging.WARNING)
    from .portrait import close_models
    from .film import close_engine
    try:
        create_server().run(transport="stdio")
    finally:
        close_models()
        close_engine()


if __name__ == "__main__":
    main()
