"""Studio treatments driven by shared, source-only measurements.

One decision per photograph, not an identity classifier. Values are written to
the same editable controls as manual edits. No reference photograph is loaded.
"""
from __future__ import annotations

from .vision import scene_stats

INTENTS={"cover":"商业精修","natural":"自然上镜","bridal":"高调柔光","campaign":"时尚大片"}


from .beauty import personalize,MAKEUP_CHOICES


def sat(x):
    return max(0.,min(1.,float(x)))


def plan(doc,stats,frame,*,intent,strength,shape,include_light,include_face,include_detail,include_hair,
         include_scene,makeup,look="auto",face_preset="follow",makeup_strength=100.):
    s=strength*.01
    natural=intent=="natural"
    wedding=intent=="bridal"
    editorial=intent=="campaign"
    measurements=scene_stats(doc) if (include_scene and not natural) or include_hair else {}
    scene=measurements if include_scene and not natural else {}
    p={}
    low_key=frame["median"]<.23
    face_y=stats["skin"] if stats else scene.get("skin_median",.52)
    hot=stats["skin_high"] if stats else frame["p90"]
    wide=sat(((stats["skin_high"]-stats["skin_low"] if stats else .34)-.30)/.33)
    room=sat((.80-face_y)/.27)*(.44+.56*sat((.95-hot)/.25))
    focused=1.-.42*wide
    # Cool dominant amber light, but don't remove all golden undertones or
    # exaggerate a magenta cast. WB, the person pass and facial finishing
    # share a budget so each area's three corrections don't stack blindly.
    yellow=stats.get("yellow",14.) if stats else 14.
    red=stats.get("red",13.) if stats else 13.
    amber=sat((yellow-.45*red-6.)/15.)
    rose=sat((red-.6*yellow-3.)/9.)
    light_cast=sat(1.+frame.get("temperature",0.)*.018)
    cool_skin=(.48+.48*amber)*light_cast*(1.-.42*rose)
    density=1.-.55*sat((.36-face_y)/.22)*wide
    if include_light and not natural:
        # Lift medium tones for white-studio work. A campaign edit deepens the
        # shadows with a cool split, reserving density for the skintones.
        cool=editorial or not wedding
        bias=1. if not low_key else .5
        p.update(contrast=(16. if editorial else -5. if wedding else 6.)*s*bias,
                 blacks=(-6. if editorial else 5. if wedding else -1.8)*s*bias,
                 shadows=(5. if editorial else 22. if wedding else 15.)*s*focused,
                 whites=(4. if editorial else 7. if wedding else 3.)*s*(1.-frame["clip"]),
                 saturation=(-14 if editorial else -6 if wedding else -5)*s,
                 vibrance=(3. if editorial else 10.)*s,
                 grade_shadows_hue=218. if cool else 245.,grade_shadows_sat=(24 if editorial else 9)*s,
                 grade_midtones_hue=22. if wedding else 16.,grade_midtones_sat=(5. if wedding else 3.)*s,
                 grade_highlights_hue=40.,grade_highlights_sat=(9. if wedding else 4.)*s,
                 grade_balance=(-8 if wedding else 8)*s,grade_mix=60.,
                 vignette=(24. if editorial else 5. if wedding else 13.)*s)
        if wedding:
            p["exposure"]=min(.50,frame["exposure"]+.13*room)*s
        if face_y>.70:
            p["highlights"]=-s*(8.+12.*sat((hot-.77)*6.))
    if include_detail and not natural:
        p.update(clarity=(12. if editorial else -9. if wedding else 3.)*s,
                 sharpness=(27. if editorial else 19.)*s,
                 sharp_mask=(64. if editorial else 72.))
    if include_scene and not natural:
        # The photographer opts into a distinct per-area look. Use neutral
        # defaults when light or dark clothing is absent.
        bg=scene.get("bg_median",frame["median"])
        bg_rgb=scene.get("bg_chroma",0.)
        clothing=scene.get("white_fabric",0.)
        p.update(subject_exposure=(.38 if wedding else .18 if editorial else .29)*s*room*focused*density,
                 complexion=(55. if wedding else 28. if editorial else 49.)*s*room*(.8+.20*focused)*density,
                 skin_clarity_tone=(-25. if wedding else -17. if editorial else -21.)*s*cool_skin,
                 skin_chroma=(-14. if editorial else -11. if wedding else -6.)*s,
                 bloom=(43. if wedding else 3. if editorial else 13.)*s,
                 backdrop_even=(36. if wedding else 22. if editorial else 30.)*s,
                 backdrop_focus=(31. if editorial else -7. if wedding else 19.)*s*sat((bg-.06)*7.),
                 bg_exposure=(.40 if wedding else -.45 if editorial else -.24)*s*sat((bg-.065)*9.),
                 bg_saturation=-(38. if editorial else 22. if wedding else 21.)*s*sat(bg_rgb*9.+.4),
                 bg_temperature=(-13. if editorial else 3. if wedding else -8.)*s,
                 bg_contrast=(9. if editorial else -8. if wedding else 2.)*s,
                 fabric_white=(82. if wedding else 55.)*s*sat(clothing*4.),
                 fabric_color=(-20. if editorial else -5.)*s,
                 fabric_wrinkles=(29. if wedding else 17.)*s)
        if bg>.75:
            p["bg_exposure"]=(.12 if not editorial else -.14)*s
            p["backdrop_focus"]*=.25
        if not stats and scene.get("skin_area",0)<.009:
            for k in ("subject_exposure","complexion","skin_chroma","skin_clarity_tone"):
                p.pop(k,None)
    if include_face and stats:
        rough=sat(stats["uneven"]/.045)
        warm=sat((stats["yellow"]-10.)/17.)
        occlusion=sat(stats["occlusion_hint"]*13.)
        small=sat(stats["width_proxy"]/156.)
        emphasis=s*small*(1.-.43*occlusion)
        freckle_load=sat((stats["occlusion_hint"]-.006)*22.)
        p.update(skin_detail=(85. if editorial else 74. if wedding else 78.)+occlusion*9.,
                 skin_smooth=(55.+24.*rough+(12 if wedding else 4 if not editorial else 0))*emphasis,
                 skin_even=(56+24.*rough)*emphasis,
                 skin_uniform=(60.+17*rough)*emphasis,
                 skin_redness=(19.+25.*sat((stats["red"]-11.)/16.))*emphasis,
                 skin_yellow=(10.+31.*warm)*emphasis*light_cast,skin_tone=-(12.+9.*warm)*emphasis*cool_skin,
                 skin_gloss=(8. if editorial else 17.)*emphasis,
                 skin_texture=(21. if editorial else 14.)*emphasis,
                 skin_sculpt=(45. if editorial else 24. if wedding else 34.)*emphasis,
                 skin_brighten=(8. if editorial else 16. if wedding else 13.)*emphasis*room*focused,
                 skin_shine=(38.+30*sat((stats["skin_peak"]-face_y-.12)*5.))*emphasis,
                 skin_guard=97.,freckle_guard=62.+occlusion*32.,
                 skin_blemish=(62.+16*rough)*emphasis*(1.-.48*freckle_load),
                 skin_dark_spots=(42.+17*rough)*emphasis*(1.-.66*freckle_load),skin_red_spots=68.*emphasis,
                 face_fill=(12.+22.*room)*focused*emphasis,
                 face_highlight=(53 if editorial else 41)*emphasis*focused,
                 face_shadow=(55. if editorial else 28. if wedding else 42.)*emphasis*focused,
                 jaw_define=(43 if editorial else 35)*emphasis*focused,
                 under_eye=(45.+12.*wide)*emphasis,eye_bags=43.*emphasis,nasolabial=29.*emphasis,
                 forehead_lines=23.*emphasis,eye_lines=27.*emphasis,
                 mouth_lines=16.*emphasis,lip_lines=25.*emphasis,
                 eye_brighten=30.*emphasis,eye_white=37.*emphasis,
                 eye_detail=(40. if editorial else 34.)*emphasis,eye_catchlight=54.*emphasis,
                 eye_iris=56.*emphasis,eye_redness=25.*emphasis,brow_define=30.*emphasis,
                 teeth_whiten=61.*emphasis,body_match=42.*emphasis,body_uniform=24.*emphasis,
                 body_tone=-13.*emphasis*cool_skin,body_brighten=10.*emphasis*room)
        personalize(p,stats,intent=intent,look=look,face_preset=face_preset,
                    makeup=makeup,shape=shape,emphasis=emphasis,focused=focused,room=room,
                    rose=rose,makeup_strength=makeup_strength)
    return p,measurements
