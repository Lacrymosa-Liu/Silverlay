"""Resolve automatic and manual style choices separately from colour grading."""
from __future__ import annotations

from . import beauty,style_router,treatments

MEN={
    "men_clear":"m_fresh","men_warm":"m_pop","men_business":"m_business",
    "men_slate":"m_defined","men_fashion":"m_pop","men_soft":"m_classic",
}


def direction(source,face,requested):
    """Return a presentation for the selector, never an identity label."""
    if requested.startswith("m_"):
        return style_router.Suggestion("men","手动指定男士方向")
    if requested.startswith("f_"):
        return style_router.Suggestion("women","手动指定女士方向")
    if requested!="auto":
        return style_router.Suggestion("neutral","已关闭自动分型")
    return style_router.suggest(source,face)


def recommend_mens(intent,m):
    def pick(key,reason):
        return {"id":key,"name":beauty.LOOKS[key].name,"reason":reason}
    if m.get("occluded_features") or m.get("cut_face"):
        return pick("men_clear","五官可见度有限，优先处理肤色和临时瑕疵。")
    if intent=="campaign" or m.get("colour_lighting",0.)>.52:
        return pick("men_fashion","保留现场光色，突出眉眼与侧颊层次。")
    if intent=="bridal":
        return pick("men_soft","柔化眼下明暗，保留面颊体积和笑纹。")
    if m.get("eye_frame_risk",0.)>.41:
        return pick("men_business","镜框附近保留比例，重点控制反光和眼袋。")
    if m.get("hard_side_light",0.)>.5 or (abs(m.get("key_difference",0.))>17.
                                                and m.get("skin_detail_span",0.)>17):
        if intent=="natural":
            return pick("men_clear","侧光下以清爽肤色与阴影整理为主，保留原骨相。")
        return pick("men_slate","侧光明确，保留主光、肤面颗粒与下颌角。")
    if m.get("red_points",0.)>.018 or m.get("uneven",0.)>.046:
        return pick("men_clear","处理泛红和临时瑕疵，保留原唇与眉毛。")
    if m.get("smile_gap",0.)>.095 or m.get("tear_trough",0.)>9.5:
        return pick("men_soft","保留笑容，重点整理眼下和面中阴影。")
    if m.get("skin_peak",0.)>.84 or m.get("brow_density",0.)>.73:
        return pick("men_business","减轻局部反光，保留自然眉形和轮廓。")
    if m.get("shape_ok") and abs(m.get("key_difference",0.))<12. and m.get("skin_detail_span",0.)<27.:
        return pick("men_warm","柔和布光，适合整理颌线与眉眼开合。")
    return pick("men_clear","均匀肤质与色泽，保留原唇和面部特征。")


def choose(source,face,stats,intent,subject,median):
    base=beauty.recommend(intent,stats,median=median)
    if not stats:
        return base,{}
    selection=direction(source,face,subject)
    automatic=subject=="auto"
    family=selection.family
    if automatic and (stats.get("cut_eyes") or stats.get("cut_face") or stats.get("cut_mouth")
                      or stats.get("occluded_features") or stats.get("hand_eyes",0.)>.79):
        family="neutral"
        selection=style_router.Suggestion(family,"脸部可见度不足，保留原妆")
    if family=="men":
        base=recommend_mens(intent,stats)
    result=treatments.suggest(subject,base)
    if automatic and family=="neutral":
        result={**result,"reason":selection.reason}
    # Return only a human-readable recommendation. No model logits, face
    # crops or inferred attribute fields are written to the photo recipe.
    return result,dict(family=family,automatic=automatic,reason=selection.reason)


def treatment(subject,look,route,per_photo):
    """The user's stored choice always wins. A named look remains repeatable."""
    if subject in ("auto","m_auto","f_auto"):
        if per_photo and route.get("family")=="neutral" and subject=="auto":
            return "neutral"
        if look in MEN:
            return MEN[look]
        if subject=="m_auto":
            return "m_fresh"
        return "auto"
    return subject
