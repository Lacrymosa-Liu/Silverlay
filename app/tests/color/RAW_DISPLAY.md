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

## Strong coloured lights

An input-only gate was starting too late on saturated lights and then
removing too much gain as the source grew brighter. This could reverse
a gradient. The six new ramp tests use five colours above a low-key
scene. Check increasing display maximum *and* Oklab lightness through
the centre of each stripe. Also check whole-image rounding at both
depths. The new shoulder permits 60% of the space to 0.99 as ordinary
gain, then compresses the remainder smoothly. A source already above
that point can darken or stay unchanged.

In the two desktop checks above, all six exports matched MCP. On dp124
the original and two images at 100% were 4048 × 3036. Both edits had
zero new peaks and blacks. In the 370 × 224 rectangle at (2749, 428),
6,466 Studio pixels had reached 255 at 349d4e7. Their new maxima spanned
240 through 245. The 50% mp026 fitted preview still differed from its
16-bit export. Mean edit drift was 0.51 RGB levels in Studio and 0.47
with Balance and Detail added.

    python app/tests/color/native_crop.py ../input ../lights --amount 100 \
        --site dp124 .464 .177 --site dp087 .46 .41 --site dp158 .634 .41 \
        --site dp061 .61 .14 --site hp109 .515 .32 --site 6645 .56 .47 \
        --site dp107 .53 .43 --site hp008 .5 .44 --site hp049 .59 .65 \
        --site w2 .573 .398 --site c4 .51 .45 --site f2 .64 .46

The native test spanned 156,053,760 input pixels in 12 photos. Across
72 full-strength grades, new 8-bit peaks went from 20,315 to zero.
No additional 16-bit peaks or new black pixels at either depth in either
version. The window on dp124 is on the subject. Inspect the separate
desktop rectangle for the sign.

For the broader 8-bit comparison, repeat the following per split on
349d4e7 and the new revision. Use `dev raw scene sensor mobile daylight
cube formats shade open_shade series midday` and separate output trees.

    python app/tests/color/matrix.py ../input ../new/midday --split midday --sets adaptive --amount 100 --input-ev 0 --edge 720
    python app/tests/color/audit.py ../old/midday ../new/midday --endpoints auto_air auto_documentary auto_retro auto_cinema auto_studio auto_silver

At the same proxy sizes, the development scan covered 108 images and
648 edits. Added peaks dropped from 2,855 to zero. No new black pixels.
Checked every fourth row and column for overall movement, averaging
0.047 RGB levels across edits. The largest mean change was 1.88 levels
on dp087 in Studio. Local shifts reached 25 on mp014. Inspected sky
gradients, foliage, signs, white fabric, skin and specular lights on
dp087, mp026, b1, w1, j1, mp014, mp028 and dp124. The open-shade cast
on mp014 remains visible.

255 dedicated tests passed. A further five desktop/stdio pairs on
dp087 matched at 16 bits (`--sweep auto_studio --sweep-ev .2 .3 .4
--canvas preview --edge 1200 --depth 16`). At the normal 80% strength,
the fixed 30,640-pixel face sample changed from 24.93 L* at zero EV to
26.11, 26.66 and 27.23 L* as exposure increased.

## Native review at 8d3678a

The second private review used the following development photos. For
each row run the command below, changing GROUP and ID. The positions
are centres in oriented image coordinates. Take a 438 × 192 window
with its top left at (round(width × u) − 219, round(height × v) − 96).

    python app/tests/color/matrix.py ../input ../graded --native --edge 16000 --sets film adaptive --split GROUP --ids ID
    python app/tests/color/matrix.py ../input ../baseline --app ../base/app --native --edge 16000 --sets film --split GROUP --ids ID
    python app/tests/color/audit.py ../baseline ../graded --same film

Use new output paths for each run, or group IDs by split. The baseline
app is b899d9a. Leave the exported frame intact until its RGB hash and
the native window have been checked. A reduced preview can miss fine
colour variation and change the grain scale.

| Split | ID | u | v | Detail to inspect |
| --- | --- | ---: | ---: | --- |
| dev | d2 | .323 | .434 | Daylight and white dress, rendered JPEG |
| midday | dp087 | .536 | .462 | Face under a cap against open sky |
| mobile | hp059 | .455 | .476 | Night portrait against point lights |
| scene | 3115 | .332 | .386 | Dune and sea |
| midday | dp124 | .475 | .274 | Face and warm indoor reflections |
| raw | 6645 | .544 | .354 | ISO 32000 sky and hedge |
| series | mp014 | .310 | .417 | Side light at a shaded table |
| midday | dp061 | .467 | .523 | Window light beside a green shirt |
| midday | dp147 | .683 | .478 | Two people under a sunshade |
| mobile | hp109 | .550 | .287 | Window and room light, flowers |
| raw | 3068 | .385 | .563 | Distant buildings and masts |
| mobile | hp008 | .723 | .559 | Glare on blue lenses |

The 12 unedited inputs and 72 default stock exports matched b899d9a
in recipe and decoded RGB, covering 1,121,494,248 film pixels. Inspected
all 72 separate adaptive edits at 80%, with no exposure bias,
Balance, film auto exposure, retouching, detail pass or extra LUT. At
dp087, dp124 and mp014, also compared d38d276 at 80% and 8d3678a at
50% and 100% using the same input. Lifting deep shade reveals colour
noise on dp087 and dp124. White dishes and faces on mp014 still look
cool. Warm interior hp109, the night portrait and ISO 32000 foliage
remain visibly noisy. No claim of colour accuracy from these photos.

The private plates include the native windows, a separate 370 × 224
sign comparison and six 440 × 320 detail comparisons. All 189 window
placements matched the corresponding exported pixels in both PDF and
PNG. At 8d3678a an additional two desktop and stdio exports on dp087
matched at 4208 × 3120, including the fixed window with Studio at 80%.
Replaying the 20 native detail cases above at this strength across
275,279,868 pixels added no new black or peak pixels at 8 or 16 bits.

## Additional cameras and coloured lights

    python app/tests/color/matrix.py ../input ../variety --split variety --input-ev 0 --edge 720 --sets balance adaptive
    python app/tests/color/native_balance.py ../input ../variety-full --split variety

The variety development split adds 24 first-frame DNGs from 15 burst
prefixes in the same licensed HDR+ dataset. They do not share a prefix
with mobile_check or shade_check, or a burst with an earlier sample.
DNG model tags include Nexus 5, Nexus 6, Nexus 6P, Pixel XL and device
codenames. No device identifier is used for tuning. The set includes
car, window, stage and outdoor portraits, a fruit display, neon lights,
a snowfield, foam, white crockery and an aircraft against the sky.

On 8d3678a, inspected 192 preview images. Balance 85 and the six separate
grades at 80% had no added black or peak pixels in these previews. Check
vp003 and vp065 for low contrast after fill, vp103 for silhouettes, and
vp125 for noise and the effect of coloured backlight.

At native size the Balance patch from the editor preview produced 11
new peak pixels at **each** depth across 281,323,328 pixels, zero new
black pixels. The first affected positions were (2243, 2247) on a pale
rock in vp121, (2207, 1370) on sea spray in vp148 and (3466, 1417) on
a reflective backpack strap in vp152. These are 5, 3 and 3 pixels
respectively. Check the native frames even when the preview looks fine.

The reduced RAW meter now probes measured colours with up to two
thirds of a stop of additional **test** gain. Above a linear maximum
of 0.794 it keeps the earlier one-third-stop reserve. Between the two
limits, the brightest sample is projected to unity. This only selects
a shoulder for the user's editable stack. It cannot recover detail
already lost at the sensor. It does not change exposure or lift a scene.

On the 24 variety photos at the same strength, native Balance had zero
new peaks and zero new blacks at either depth. Relative to 8d3678a,
the 8-bit outputs changed in only 66 pixel positions across the three
failures. The rolloff control changed for five photos, including two
with identical 8-bit output. A constant one-third stop changed 65
positions but failed the dimmer simulated reflections. A constant two
thirds changed 678,437 positions across 12 photos. Both alternatives
prevented the 11 new peaks. The bounded version passed 273 tests across
the four colour suites including 24 combinations of light, strength
and preview loss. For each of vp121, vp148, vp152 also run

    python app/tests/color/interop.py ../input ../desktop --id vp121 --canvas preview --only base balance --depth 8

Six original and Balance exports matched between Qt and stdio, the
patches matched the independent meter, and all three actual exports
had zero added endpoint pixels. Fitted-preview mean edit differences
were 0.21, 0.16 and 0.15 levels respectively on a 255 scale.

## Native shoulder replay and camera RAW extensions

At 9d4b832, reproduced the 1,800-pixel Balance readings for the 110
development RAWs through variety (1,459,545,080 native pixels).
For 40 repeats reused the native comparison only when the entire
recipe, input SHA-256 and unedited peak hash matched another candidate.
Zero added black or peak pixels at 8 and 16 bits across all 110.

| Reserve trial | Rolloff values changed | Frames changed at 8 bits | Pixel positions changed vs 8d3678a |
| --- | ---: | ---: | ---: |
| Fixed one third stop | 8 | 5 | 138 |
| Fixed two thirds | 54 | 52 | 5,282,918 |
| Bounded | 10 | 8 | 352 |

All three stopped the native peaks on this set. The largest single
channel change with the bounded version was 25/255 on 1680 (11 pixels
changed), even though the largest frame mean absolute change was under
0.000012/255. A small average can hide an appreciable local change.

The community split adds five more RAWs. Use the original attachment
from each linked photographer post in sources.csv, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Retain author, source link, licence and a description of any edits on
redistributed adaptations. Three different posts and authors are reserved
as community_check. No photographs are stored with the tests.

    python app/tests/color/matrix.py ../input ../community --split community --input-ev 0 --edge 850 --sets balance film adaptive film_meter
    python app/tests/color/native_balance.py ../input ../community-native --split community

Inspected 100 previews at 9d4b832, with no newly clipped peaks or
blacks. The six stocks were also compared with their optional meter
at identical input exposure. Watch dim ISO 18000 fur on pr57266, blue
hour artwork on pr60117, the embroidered costume against a coloured
background on pr61227, and white fur on pr63940. The two people in
pr62836 remain silhouettes against the sun in all six digital grades
and both film runs. There is insufficient subject evidence for extra
automatic fill. At native resolution the five Balance edits added no
peak or black pixels at either depth across 120,616,224 pixels.

## Varying the light and the crop

    python app/tests/color/light_fields.py ../input ../lit-a --app ../reference/app --ids hp049 mp014 mp096 mp058 vp140 dp007 dp086 dp087 mp057 mp043 vp003 --images
    python app/tests/color/light_fields.py ../input ../lit-b --ids hp049 mp014 mp096 mp058 vp140 dp007 dp086 dp087 mp057 mp043 vp003 --images

Use the same checks without --images and replace --ids and its arguments
with --split raw scene sensor mobile daylight cube formats shade open_shade
series midday variety community for the full development RAW run. Choose a
different --style to test another of the six directions. An empty case set
means fewer than 100 protected or surrounding pixels, not a zero error.

After an editor-sized decode, the test applies a known linear RGB gain
field, normalized on neutral grey, on a 512-pixel preview. Cool and warm
fields vary with luminance. Side light is spatially independent of the
meter. Object changes only low-confidence background pixels below the
top 36%. The four 2% crops keep the compared pixels at their original
scale. All use the actual renderer, re-evaluating its confidence maps,
at 80% with no manual edits. The unperturbed confidence map only selects
measurement positions and the background-only stimulus. Check input
digests and counts match for each variant before comparing mean Lab a*b*
distance and absolute L* change from the unperturbed **graded** image.

The 11 selected cases produced 88 measurements on 4549be2. In the order
cool, warm, side and object the mean a*b* distances were 5.25, 3.15,
2.16 and 0.13. A candidate using only the high-confidence area
helped six cold scenes substantially but made the cool variant on mp096
worse by 0.69 and the right crop worse by 0.66. Inspect that frame even
if aggregate error decreases. These are consistency checks with a known
perturbation. They do not establish the correct appearance of the photo.

### Local colour of open shade

On RAW frames with a credible lighting gap, compare locally bright
low-chroma surfaces in shade against lit surfaces. Overlapping cells
and averages across broad quantile bands reduce abrupt changes with
the crop. Warm or achromatic protected samples can veto a change.
Only the surrounding surfaces can request a shift. A lightness band
fades it away from sunlit and saturated colours. No new recipe data,
face geometry, camera identifier or per-pixel exposure mask is used.

Compared with ff5f5b0, 71 of 115 RAWs had enough protected and ambient
samples at 512 pixels. The other 44 were excluded. Matched all 568
input digests and counts. Mean a*b* distances were as follows.

| Variation | Previous | With shade correction | Improved by >0.05 | Worse by >0.05 |
| --- | ---: | ---: | ---: | ---: |
| Cool shade | 3.143 | 2.964 | 13 | 0 |
| Warm shade | 1.886 | 1.838 | 5 | 0 |
| Side light | 2.877 | 2.820 | 5 | 0 |
| Background only | 0.143 | 0.145 | 0 | 1 |
| Crop left | 0.173 | 0.175 | 0 | 1 |
| Crop right | 0.167 | 0.169 | 0 | 1 |
| Crop top | 0.160 | 0.160 | 0 | 0 |
| Crop bottom | 0.166 | 0.173 | 0 | 3 |

The 13 affected cool cases averaged 5.137 → 4.157. Effects were small
on most pictures. The largest added background-only error was 0.10 on
mp096. The bottom crop added 0.17 on hp049. A simulated colour change
on the lower 46% of the background of 6168 also added 0.064 in an
isolated 320-pixel test with the mask fixed.

Compared the six grades at an unaltered input exposure and 1100 px
across 19 selected scenes. Only hp049, mp014, mp058, mp096 and vp140
changed. Inspected these 30 outputs and corresponding Studio crops.
Shade remained cool, especially at the table in mp014. The median b*
change in the protected region between versions ranged from +0.12 to
+1.84, with a median L* change within 0.03 on each photo. No new black
or peak pixels in the affected previews. All five affected captures
are from one phone model. Broader efficacy needs independent checks.

    python app/tests/color/interop.py ../input ../city --id hp049 --only base auto_studio auto_documentary --canvas preview --depth 8
    python app/tests/color/interop.py ../input ../group --id mp096 --only base auto_studio --canvas preview --depth 8
    python app/tests/color/interop.py ../input ../costume --id pr61227 --only auto_studio auto_documentary --kelvin 5000 --edge 1100 --depth 16

All seven Qt and stdio pairs matched. At native size, mean preview edit
errors on a 255 scale were 0.22 and 0.29 for Documentary and Studio
on hp049 and 1.13 for Studio on mp096. The Nikon accepted 5000 K.
On mp014 the desktop had no absolute temperature control at this
revision, as LibRaw returned a zero XYZ matrix. The four colour test
modules passed all 288 checks.

## Verified DNG white balance

The existing camera table can be empty or disagree with the transform
LibRaw uses. For a DNG with no accepted calibration, the RAW reader now
checks the first TIFF directory for a D65 profile. Follow the DNG 1.x
colour calibration mapping (AnalogBalance × CameraCalibration ×
ColorMatrix). Require a single D65 label in the first two slots, guarded
three-colour gains and a compatible signature. The stored AsShotNeutral
must agree with LibRaw to 0.2% and its active 3 × 3 camera transform
must invert the normalized response within 0.001 in every element.
The previous D65 check and 2000–12000 K gain bounds also apply.

Only the metadata available to the existing white balance controls
changes. There are no new parameters or preset fields. Absolute Kelvin
still requests a sensor re-decode. No change to as-shot development,
Auto WB, the relative warmth controls or the default film stocks is
intended. A calibrated DNG can now receive a nonzero raw_kelvin from
an explicitly selected RAW white balance sync group. Look-only presets
do not carry camera data. The source is still checked on re-decode.

    python app/tests/color/dng_balance.py ../input ../dng-before --app ../reference/app --split chart scene sensor mobile daylight formats shade open_shade series midday variety
    python app/tests/color/dng_balance.py ../input ../dng-after --split chart scene sensor mobile daylight formats shade open_shade series midday variety --develop
    python app/tests/color/neutral.py ../input ../pentax --split chart --ids 1376 --stress
    python app/tests/color/interop.py ../input ../kelvin-phone --id mp014 --kelvin 5000 --edge 1100 --depth 16 --only auto_studio auto_documentary

Compared to b3c18f6, the 95 DNGs had identical source digests, preview
dimensions and float32 hashes both before and after display encoding
(228,861,000 pixels at each stage). 93 now expose Kelvin, up from zero
on this set. The Pixel 7 Pro in 6168 exceeds the supported gain range
at 2000 K. File 3823 has no D65 reference. Neither was enabled.

Checked 201 settings per supported file, every 50 K. The smallest log
red/blue gain increment was 0.00158. Re-developed all 93 at 3200, 5000
and 7000 K. Image medians of log R/B rose at both steps in every frame,
using 11,271,755 common samples. Inspected the original and three
temperatures on mp014, hp049, dp124, vp121 and 1376. The 5000 K desktop
entry on mp014 now produced two exactly matching Qt and stdio exports in
16 bits. A single temperature still cannot correct mixed light. These
measurements establish direction and compatibility, not absolute CCT
accuracy. This version uses the verified daylight matrix throughout.

The Pentax grey picker on 1376 used 5730 K with relative trims -0.5
and +22.5 instead of relative-only +20.2 and +20.9. Grey spread was
1.16 vs 1.18 previously. As-shot and Auto WB were unchanged at 6.83
and 2.42. Sixteen tests cover both matrix orders, signatures, damaged
tags, checks on primaries even with the correct white, as-shot settings
and a manual decode.

The focused RAW balance, RAW colour and DNG suites passed 89 tests.

### Sync across calibration boundaries

    python app/tests/color/sync_photos.py ../input ../look --ids mp014 hp049 pr61227 6168 w1 --style auto_studio --edge 980 --kelvin 5000
    python app/tests/color/sync_photos.py ../input ../with-wb --ids mp014 hp049 pr61227 6168 w1 --style auto_studio --edge 980 --kelvin 5000 --include-kelvin

At e55cc4b, the master used manual 5000 K, +0.24 EV and Studio 80.
Desktop sync and a preset saved through stdio and applied by the batch
CLI gave exact 16-bit exports in all eight pairs. No exposure was
transferred. The look-only targets all retained as-shot WB. Adding the
RAW balance group changed hp049 and pr61227 by 3.51 and 3.97 mean
RGB levels on a 255 scale. Both used their own camera for 5000 K.
6168 and w1 reported the expected skip warning, received the grade
and matched the look-only output exactly. The preset contained only
the four look fields plus raw_kelvin when explicitly requested.

### Raised RAW shadows in Studio and Documentary

Against c9611d5, with the editor proxy, 1100 px output, as-shot WB, zero
input EV, 80% strength and no other edit, the additional curve is limited
to RAW Studio and Documentary. It reads the bottom 8% of the capture to
preserve separation above black and reduces the adjustment when the
measured noise is high. No saved parameter or sync group changes.

Reproduce with matrix.py using --input-ev 0 --edge 1100 --sets adaptive
balance and the following --split and --ids combinations.

    series       mp014 mp096 mp043 mp057
    open_shade   mp058 mp026 mp028
    daylight     hp049 hp009
    midday       dp087 dp061
    variety      vp140 vp125 vp003 vp014 vp065
    community    pr61227 pr62836 pr57266

The 19 original, Balance and four unaffected direction hashes agreed
for each input. Reopening all 38 Studio and Documentary PNGs showed no
new black or white endpoints versus their unedited source. Median change
in the 5th to 95th percentile L* span was +0.879 for Studio and +0.659
for Documentary. In the 16 measurable face areas, median change in mean
L* was +0.999 and +0.020 respectively, minimum −0.278 and −0.412.
The sunset silhouettes in pr62836 remain dark. The image contains no
reliable support for additional fill.

The grade suite passed 107 tests. Desktop and MCP produced identical
16-bit RGB in eight exports of mp043 (875 px, Studio 80 with slider
settings −0.5, 0, +0.3, +0.7, +1.0 and +1.3 EV plus original and
initial style) and two of dp087 (950 px, both directions at 50).
When the run was stopped, four of 22 planned native pairs had finished
(dp124, dp087, hp109, hp102). All 46,629,568 input pixels matched
before grading. Neither direction introduced a new black or white peak
at 8 or 16 bits at strength 80. Do not extrapolate to the other 18.
