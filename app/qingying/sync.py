"""Parameter-only presets and group transfer for GUI and local automation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import uuid

from . import recipe,hair_specs
from .catalog import atomic_json,read_json
from .portrait_specs import EXTRA_GEOMETRY,EXTRA_GROUPS,POSE_KEYS,SIDE_PAIRS,JAW_FLOW
from .people import PERSON_KEYS, select_person, match_face
from .styles import materialize_portrait_style

FEATURES = {"lip_color","lip_hue","lip_chroma","portrait_mode","blush","brow_define",
            "lip_brighten","lip_tint","lip_saturation","eye_brighten","eye_detail","teeth_whiten",
            *EXTRA_GROUPS["眼睛增强"]}
FEATURES |= {key for base in tuple(FEATURES) for key in SIDE_PAIRS.get(base,())}
SHAPE = set((*recipe.GEOMETRY_PARAMS,*EXTRA_GEOMETRY))-set(POSE_KEYS)
BODY = {"body_skin_sync",*EXTRA_GROUPS["身体肤质"]}
SKIN = set(PERSON_KEYS)-FEATURES-SHAPE-BODY-set(POSE_KEYS)-set(hair_specs.PERSON)-{"subject_treatment"}
GROUPS = {
    "light": ("光线与白平衡微调", ("exposure","contrast","shadows","highlights","whites","blacks","temperature","tint","highlight_rolloff")),
    "color": ("色彩、曲线与分级", ("vibrance","saturation","curve",*recipe.CHANNELS,"hsl",*recipe.GRADE_RANGES)),
    "detail": ("画质与氛围", ("texture","clarity","dehaze","sharpness","sharp_mask","denoise_luma","denoise_chroma","vignette")),
    "optics": ("镜头校正", tuple(recipe.OPTICS_RANGES)),
    "raw_balance": ("RAW 指定色温", ("raw_kelvin",)),
    "look": ("滤镜与 LUT", ("filter_style","filter_amount","lut_path","lut_amount")),
    "film": ("胶片与冲印", tuple(k for k in recipe.default_params() if k.startswith("film_"))),
    "scope": ("调色范围与背景", ("grade_scope","skin_protect",*recipe.BACKGROUND_PARAMS)),
    "scene": ("人物、背景与衣物",tuple(recipe.SCENE_RANGES)),
    "skin": ("肤质、肤色与布光", tuple(sorted(SKIN))),
    "features": ("眉眼、妆容与牙齿", tuple(sorted(FEATURES))),
    "body": ("身体肤质",tuple(sorted(BODY))),
    "hair": ("全图发质与发色",tuple(recipe.HAIR_RANGES)),
    "hair_shape": ("发际线、颅顶与发量",hair_specs.SHAPE),
    "hair_cleanup": ("发缝与碎发",hair_specs.REPAIR),
    "hair_colour": ("逐人发质与染发",(*hair_specs.FINISH,"hair_dye")),
    "shape": ("面部比例与轮廓",tuple(sorted(SHAPE))),
}
FACE_GROUPS = frozenset(("skin","features","body","shape"))
HAIR_GROUPS = frozenset(("hair_shape","hair_cleanup","hair_colour"))
PERSON_GROUPS = FACE_GROUPS | HAIR_GROUPS
DEFAULT_GROUPS = ("light","color","detail","look","film")

# The on-disk version remained 1 while two complete field sets were added.
# Freeze the actual historical additions, not an arbitrary subset of fields.
# Side-specific trims are part of each addition and may never arrive alone.
_MAKEUP_ADDITION = frozenset(k+side for k in (
    "eye_shadow","eye_liner","lower_lid_light","brow_tone","brow_tail"
) for side in ("","_left","_right"))
_CONTOUR_ADDITION = frozenset(k+side for k in ("v_face","facial_lift")
                              for side in ("","_left","_right"))


def _known_layout(groups, expected, present):
    # A historical full shape group omitted both jaw transition settings.
    # Accept it as a unit. One missing side is still an invalid preset.
    if not present.intersection(JAW_FLOW):
        expected=expected.difference(JAW_FLOW)
    if present == expected:
        return True
    # Pre-mark-protection presets cannot switch off the target's guard.
    expected=expected-{"mark_guard"}
    if present==expected:
        return True
    if "raw_balance" in groups:
        return False
    from .face_modeling import KEYS
    expected=expected-set(KEYS)
    if present==expected:
        return True
    # The independent clothing exposure was added after the makeup controls.
    prior=expected-{"fabric_exposure"}
    if present == prior or present == prior-_MAKEUP_ADDITION:
        return True
    # 0.6 predates the separate scene and optical groups. A mixture of
    # those groups and the earlier contour keys was never a valid preset.
    return (not {"scene","optics"}.intersection(groups)
            and present == expected-_MAKEUP_ADDITION-_CONTOUR_ADDITION)


def groups_for(keys):
    return [g for g,(_,fields) in GROUPS.items() if set(keys).intersection(fields)]


def group_keys(groups):
    if (not isinstance(groups,(list,tuple)) or not groups or
            any(not isinstance(g,str) or g not in GROUPS for g in groups)):
        raise ValueError("请选择至少一个有效的同步分组")
    return tuple(dict.fromkeys(k for g in groups for k in GROUPS[g][1]))


def make_preset(name,params,groups,*,strategy=None,baseline=None,adjustments=None,mix=None):
    if not isinstance(name,str) or not 1<=len(name.strip())<=60:
        raise ValueError("预设名称需要 1 至 60 个字符")
    keys=group_keys(groups)
    if strategy is not None:
        from .adaptive_preset import make
        return make(name,params,groups,strategy,baseline,adjustments,mix)
    if baseline is not None or adjustments is not None or mix is not None:
        raise ValueError("仅智能适配可保存相对微调")
    # Materializing also partitions a legacy portrait style into independent
    # local and global operations. Applying the preset repeatedly is idempotent.
    p = materialize_portrait_style(params)
    return {"format":"qingying-preset","version":1,"name":name.strip(),"groups":list(dict.fromkeys(groups)),
            "values":{k:deepcopy(p[k]) for k in keys}}


def validate_preset(obj):
    version=obj.get("version") if isinstance(obj,dict) else None
    if type(version) is not int or version not in (1,2) or obj.get("format")!="qingying-preset":
        raise ValueError("不支持的预设格式")
    allowed={"format","version","name","groups","values"}
    recipe._keys(obj,allowed | ({"strategy","adjustments","mix"} if version==2 else set()),"preset")
    keys=group_keys(obj.get("groups"))
    if version==2:
        from .adaptive_preset import validate
        obj=validate(obj)
        # Adaptive presets never carry source facial proportions, even as a
        # fallback. Only non-person groups contain fixed values.
        keys=tuple(k for k in keys if k not in PERSON_KEYS or k in hair_specs.PERSON)
    patch=obj.get("values")
    if not isinstance(patch,dict) or not (set(keys)==set(patch) if version==2
                                         else _known_layout(obj["groups"],set(keys),set(patch))):
        raise ValueError("预设中含有坐标、无关字段或缺少所选分组的参数")
    p = recipe.validate_params(patch)
    if p["lut_path"] and not Path(p["lut_path"]).is_absolute():
        raise ValueError("预设 LUT 需要本地绝对路径")
    name = obj.get("name")
    if not isinstance(name,str) or not 1<=len(name.strip())<=60:
        raise ValueError("预设名称无效")
    # Validation expands default values. Retain only fields actually stored
    # so a historical preset cannot reset newer edits on the receiving photo.
    return {**obj,"name":name.strip(),"values":{k:p[k] for k in keys if k in patch}}


def save_preset(directory,preset):
    obj = validate_preset(preset)
    path = Path(directory)/(uuid.uuid4().hex+".qypreset")
    atomic_json(path,obj,max_size=256*1024,replace=False)
    return path


def load_preset(path):
    return validate_preset(read_json(path,256*1024))


def apply_preset(params,state,preset,faces=(),*,all_people=False,doc=None,cancel=None,
                 skip_active=False,baseline_out=None):
    """Transfer strengths, never the source lens identity or calibration.

    Unknown target metadata skips active optical corrections with a warning.
    """
    preset = validate_preset(preset)
    if preset["version"]==2:
        from .adaptive_preset import apply
        return apply(params,state,preset,faces,all_people=all_people,doc=doc,
                     cancel=cancel,skip_active=skip_active,baseline_out=baseline_out)
    return _apply_fixed(params,state,preset,faces,all_people=all_people,doc=doc)


def _apply_fixed(params,state,preset,faces,*,all_people,doc,exclude=()):
    """Apply validated fixed values, leaving adaptive keys to the target meter."""
    p = recipe.validate_params(params)
    s = recipe.validate_portrait_state(state)
    groups = set(preset["groups"])
    keys = set(preset["values"]).difference(exclude)
    warnings = []
    if groups & PERSON_GROUPS:
        if not s.get("face") and faces:
            s["face"] = deepcopy(faces[0])
        if not s.get("face"):
            keys.difference_update(PERSON_KEYS)
            warnings.append("未定位到可靠人脸，跳过人像分组")
    if not keys:
        return p,s,warnings
    # Preflight external dependencies before flattening a user's current style.
    lut = preset["values"].get("lut_path")
    if lut and preset["values"].get("lut_amount"):
        if not Path(lut).is_file():
            raise ValueError("找不到预设引用的 LUT，请重新关联文件")
    if p["portrait_style"]!="none" and groups.intersection(("light","color","skin","shape","body","features","detail")):
        p = materialize_portrait_style(p)
    patch = deepcopy({k:preset["values"][k] for k in keys})
    if "optics" in groups:
        from .optics import available_params
        patch, notes = available_params(doc, patch)
        warnings.extend(notes)
    if "raw_balance" in groups:
        from .raw_balance import available
        if not available(doc):
            if patch.get("raw_kelvin"):
                meta=getattr(doc,"metadata",doc) or {}
                reason="缺少机身校准" if meta.get("raw") else "目标不是 RAW"
                warnings.append("已跳过 RAW 指定色温。"+reason+"。")
            patch.pop("raw_kelvin",None)
    p.update(patch)
    if all_people and groups & PERSON_GROUPS and s.get("face"):
        from .people import photo_faces
        active = s["face"]
        for face in photo_faces(s,list(faces)):
            if not match_face(face,active):
                p,s = select_person(p,s,face)
                p.update({k:v for k,v in patch.items() if k in PERSON_KEYS})
        p,s = select_person(p,s,active)
    if groups & HAIR_GROUPS:
        from .hair_pipeline import with_context
        s=with_context(p,s,faces)
    return recipe.validate_params(p), recipe.validate_portrait_state(s),warnings
