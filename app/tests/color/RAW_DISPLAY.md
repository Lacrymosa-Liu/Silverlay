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

## Repeat a native window without cropping the input

Run from the repository root. The same locations can be used with
`--app ../previous/app` and a separate output directory. Coordinates
are fractions of the oriented camera image. These are fixed review
positions, never inputs to the renderer.

    python app/tests/color/native_crop.py ../input ../detail --only auto_studio \
        --site dp124 .472 .27 --site dp087 .51 .38 --site hp109 .626 .43 \
        --site hp102 .55 .366 --site mp026 .55 .426 --site 6645 .56 .47 \
        --site 6647 .64 .50 --site hp059 .50 .45 --site 3068 .47 .50 \
        --site mp096 .235 .43 --site dp158 .62 .35 --site dp147 .65 .49 \
        --site hp008 .55 .50 --site hp049 .593 .65 --site dp007 .60 .32 \
        --site mp014 .40 .36 --site dp086 .135 .45 --site dp061 .49 .51 \
        --site mp043 .48 .51 --site hp095 .55 .48

The full document goes through `engine.render` with the original camera
settings, no sharpening, and Studio at 80. Omit `--only auto_studio`
for all six directions. For a stock comparison use `--sets film film_meter`
with no `--only`. Only the 440 × 320 windows are saved as tagged 8-bit
PNGs. Window statistics use floating display RGB before encoding. Report
full-frame endpoints at both 8 and 16 bits using the same peak statistic
as `native_balance.py`. Verify the original peak hash, native dimensions,
window and original crop hash before comparing runs.

Inside the window, compare CIE L* and the length of the a*b* vector
against a Gaussian average (sigma 1.05 px). Take separate medians of
the absolute L* residual and the length of the chromatic residual.
Use only pixels selected on the unedited original, with L* between
4 and 89 and absolute Laplacian of smoothed L* below 1.5. Fine texture,
colour patterns and noise can all contribute. A smaller residual alone
is insufficient evidence of better detail. Inspect the matching images.

On dp087 the 440 × 320 window at (1926, 1025) covered 140,800 pixels.
Checked it against the same rectangle from a full 4208 × 3120 Qt export,
both original and Studio, on the candidate build. The 8-bit RGB values
matched exactly. Invalid coordinates, duplicate or missing source IDs
and output inside the checkout were rejected.

The exposure series on ecd119b also remained monotone. For six midday
inputs (dp007, dp086, dp087, dp124, dp147, dp158) there were 336 adjacent
steps at the nine levels above, minimum +0.071 L*. The prior run on
c6c5dba had two reversals. The seven-frame series from the main colour
checks had 294 positive steps, minimum +0.146 L*. Use the same shared
input mask in each before/after pair.

## Restrict extra RAW chroma to coherent surfaces

The positive colour gain from display lift now uses nearby colour where
neighbours agree. Compute the mean squared Oklab distance from a pixel
to its 5 × 5 neighbourhood with a lower weight on lightness. This retains
the centre's contribution, discounts transitions and fades mixing on
near-neutrals. The original colour and ordinary style gain stay pointwise.
Use opacity for both moments. Read two extra rows at each strip boundary.

Compared the 20 windows above to ecd119b. Same camera hashes, original
peak hashes, base windows and masks, 275,279,868 full-resolution pixels.
Studio 80 added zero peaks and blacks at either depth on both runs.
The median of the 20 chromatic residuals moved from 2.23 to 1.86.
Maximum absolute change in mean window L* was 0.006, maximum change
in L* residual below 0.004. Inspected all twenty 1:1 windows.

| Window | Original a*b* residual | ecd119b | Local colour |
|---|---:|---:|---:|
| dp124, restaurant | 2.83 | 4.62 | 3.85 |
| dp087, cap and brow | 1.59 | 3.00 | 2.29 |
| mp026, deep shade | 1.74 | 3.19 | 2.48 |
| hp102, side light | 1.47 | 2.50 | 1.93 |
| hp109, mixed light | 8.67 | 8.79 | 8.79 |
| 6645, ISO 32000 | 10.25 | 10.38 | 10.38 |

The last two windows remain visibly noisy. The adjustment has little
gain left to moderate here. This step does not denoise the capture.

249 dedicated tests passed. The 7 dp124 Air slider exports matched
MCP at 16 bits, as did 3 dp087 native desktop exports at 8 bits
(original, Studio and the Balance/Detail/Studio stack). For a separate
strength check use `matrix.py --split midday --sets adaptive --input-ev 0
--edge 720 --ids dp007 dp061 dp086 dp087 dp107 dp124 dp147 dp158` and
`--amount` 50, 80 and 100. Mean pairwise differences at 80 ranged from
7.51 to 28.83 RGB levels. Both 50 and 80 added no endpoint pixels.
At 100, Air and Studio still drove blue lights and red signs to a channel
limit, 3 new peak pixels on dp087 and 718 on dp124. This needs a separate
test of the gamut boundary with stronger lifts.

## Drive the strength slider from Qt

    python app/tests/color/interop.py ../input ../signs --id dp124 --only base auto_air auto_studio --amount 100 --canvas full --depth 8
    python app/tests/color/interop.py ../input ../exterior --id mp026 --only base auto_studio balance_auto_studio --amount 50 --canvas preview --edge 1250 --depth 16

The test selects a real filter card and changes its visible slider when
needed. It reads the resulting strength back and asks the MCP process
for the same public recipe. With no override the test still checks that
the card itself supplied 80. This option applies only to digital styles.

At 349d4e7 the first run produced three exact pairs. The 640 × 480
sample of the native canvas also matched the desktop PNG in all three.
In the same exports, Air gained 2,185 fully bright peak pixels and
Studio gained 18,077 versus the original. Exact parity between entry
points can coexist with an undesirable rendering.
