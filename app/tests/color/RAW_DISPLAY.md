# RAW display and exposure controls

All tests use the local files and CPU setup from [the colour checks](README.md).
The named development splits include single, unmerged camera exposures.
They must not be compared to a tone-mapped burst composite as ground truth.
Use fresh output directories outside the checkout. Test photos and exports
do not belong in Git.

## Fill between deep shade and midtones

The pair in front of the sky in dp007 exposed a problem at the edge of
the extra fill range. At c6c5dba a 0.1 EV brighter input could reduce the
combined skin sample's mean CIE L* in Balance. The detail estimate was
fading before the ordinary fill was strong enough to replace it.
Use a gap relative to ambient brightness for the detail estimate and let
it fade at a higher subject brightness. It still requires visible texture
above the noise floor. The resulting control remains global and editable.

    for ev in -.5 -.25 -.1 -.05 0 .05 .1 .25 .5
    do
        python app/tests/color/matrix.py ../input "../after/$ev" --split midday --ids dp007 --input-ev "$ev" --edge 720 --sets balance adaptive
    done

Repeat with `--app ../previous/app` and an independent output parent.
Run `python app/tests/color/audit.py ../before ../after --series`. This
changes the decoded input in linear light. It is distinct from a slider
edit after metering. Measurement regions stay fixed to the original.

After changing only the fill estimate, 56 of 56 adjacent steps were
positive on dp007 across the nine input levels, Balance 85 and six
separate grades at 80. The minimum step was +0.20 L*. Inspected sky,
clothing and faces at −0.25, 0 and +0.25 EV. The subject in black is
still in shade. The four dedicated suites passed 231 tests including
four new transition cases.

At the nine exact input levels the prior run had two reversals out
of 56, down to −0.17 L*. With d9953ed the shadows slider moved across
9.5 points instead of 22.2. The largest step was +3.35 L* in both.

## Manual exposure after a grade

An early display curve lost light near +1.1 EV in a small study of
dp124. Changing exposure also raised the estimate of noise in the
working layer. A 1 EV ceiling would have missed the failure. Extend
the standard bracket and drive an independent set of Qt slider stops.

    python app/tests/color/matrix.py ../input ../controls --split midday --ids dp007 dp124 --sets bracket --bracket-end 1.5 --amount 100 --edge 480
    python app/tests/color/interop.py ../input ../slider --id dp124 --sweep auto_air --sweep-ev .9 1 1.1 1.2 1.3 --depth 16 --edge 1320 --canvas preview

The first command meters the same region of each preview at 18 stops
from −0.2 to +1.5 EV, in 0.1 EV steps. The second selects the card at
its normal strength and exports from the full decode. Compare the
desktop export to MCP stdio with the same source and numerical settings.
At c6c5dba the two 109-frame preview runs each had 102 positive steps.
The smallest was +0.52 L* on dp007 and +0.64 L* on dp124.

## Display lift for linear camera input

A dark RAW with room in its diffuse tones gets a direction-dependent
bend in Oklab lightness after the usual contrast and fill. The percentiles
come from the as-shot decode. The budget falls for flat, empty or noisy
frames. Comparing a shaded subject to this frame's bright tones can
add lift only if the separate detail estimate supports it. A single
smooth curve acts on the whole image. No target skin colour or brightness
is stored. The original exposure, manual Kelvin and scene controls,
saved look fields, film recipes and rendered JPEG path are unchanged.
The private fourth argument of `auto_meter._shade` now accepts the shared
display reference array in place of a document. Its only production
caller using that argument is `auto_grade._measure`.

Repeat the midday command with `--sets balance adaptive stack`.
Against 130df3d, on the same 20 inputs at 720 px, the six independent
grades and Balance added zero peaks or blacks (140 full-pixel checks).
The 15 mean pairwise differences across images ranged from 7.45 to
29.67 levels. The Studio/Silver pair on dp158 moved from 1.96 to
6.93. In Studio the mean L* of the shared skin sample moved from
16.3 to 24.2 on dp086, 13.7 to 22.7 on dp087 and 15.6 to 26.4 on
dp124. The dp107 silhouette stayed dark. Checked the stacked result
as well as the original, Balance and the six directions. The restaurant
crop showed stronger fine colour variation after the lift.

All 204 manual exposure steps on dp007 and dp124 stayed positive at
100% style strength, minimum +0.40 L*. In the 16-bit Air sweep, seven
desktop and MCP pairs matched exactly. Over the same 39,108 confident
face pixels, the change from +1.1 to +1.2 EV was 40.75 to 41.69 L*.
The preview edit drift increased from 1.03 to 1.50 RGB levels between
the graded 0 and +1.3 EV exports. Inspect the crop before assuming
that the visible texture is all useful detail. 241 tests passed.

Reran `native_balance.py --split raw scene sensor mobile daylight cube
formats shade open_shade series midday` after d9953ed. The 86 originals
contain 1,178,221,752 pixels. Eight patches changed relative to 130df3d
(dp007, dp008, dp085, dp101, dp146, mp013, mp045 and mp087). No new
peaks or blacks at either depth in Balance alone. This does not include
later sharpening or a digital grade.
