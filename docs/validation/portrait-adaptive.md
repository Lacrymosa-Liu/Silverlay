# Portrait validation on private local files

The comparison runner uses batch detection on an 1800 px proxy and
`batch.auto_pair`. It calls the regular preview renderer or exports a full
size sRGB PNG, checks its dimensions and ICC tag, and reads it back. There
are no network requests or required new packages. Run it from `app/` in
the environment described in the build guide.

```sh
python -m pytest -q tests/test_portrait_benchmark.py
python -m tests.portrait_benchmark /private/manifest.json /private/development --split dev --directions moderate auto surface strong
python -m tests.portrait_benchmark /private/manifest.json /private/native --split dev --edge 0 --directions auto
```

The manifest is a UTF-8 JSON array with one record per original. Each record
needs `id` (ASCII letters, digits, dash or underscore), `split` (`dev` or
`blind`), `file` relative to the manifest directory, lowercase `sha256` of
the original file, `source`, `author` and `license`. Check that the credits
and rights cover the intended use. Keep the manifest, source files, all
renderings and their credit records outside the repository. Separate shoots
and people across splits wherever possible. The runner rejects duplicate
digests even across splits. Lock the candidate before running `--split blind`.

Use an empty output directory, or supply `--ids` with the remaining IDs to
continue without overwriting any case. Each folder contains a full-frame
comparison, a face crop and unscaled eye and cheek samples per detection,
with the source at left followed by directions in command order. Use
`--keep` to retain each rendered image. The JSON records dimensions, RGB
hashes, the applied options, the analysis report and any geometry prediction.
An undetected face remains in the record.

The first matrix isolates the portrait from global lighting, background,
detail and hair options. It uses `natural` with `look=per_photo`, all people,
and the following settings. Named looks and individual subject treatments
are also accepted. In groups the application's per-person assignments apply.

|Direction|Strength|Shape|Makeup|Makeup strength|
|---|---:|---:|---|---:|
|moderate|75|48|soft|40|
|auto|96|82|soft|78|
|surface|96|0|none|0|
|strong|100|94|defined|82|

Zone diagnostics sample a common unedited semantic grid. They report mean
absolute 8-bit RGB difference and count pixels with any channel changing by
more than two. The skin region intersects the precise mesh with face confidence
of at least 200/255. Other regions require 210/255. Earlier runs used 240/255, which excluded
large smooth areas where the confidence saturates near 234/255. Compare only
runs made with matching thresholds. Missing zones have no
confident support. These are model-dependent diagnostics. Inspect real edges,
lighting, texture, expression and identity separately. The `surface` case may
still include local features and face-to-neck tone matching.

## Baseline and initial observations

- Source revision `b899d9abd5ae024f27b568a0deecf615eace9135`. Linux x64, CPython
  3.12.14, pinned check dependencies, MediaPipe 1.2.3, OpenCV 4.12, local CPU
  pixel library and Debian libgles2 1.7.0-1+b2 in a private library path.
  The initial focused regression set passed 487 tests and six subtests. The
  comparison runner passed four tests including a real tagged export.
- The local set contains 150 development photos and 40 held-out photos, from
  95 and 36 different author credits respectively. No exact digest or author
  credit crosses the split. Files come from Wikimedia Commons with public
  domain, CC0, CC BY or CC BY-SA credit records. No publicity clearance is
  assumed. The sample includes studio, event, street, side-lit, dyed hair,
  beard, glasses, makeup, hand occlusion and group photographs. Some sources
  show signs of previous editing. Four multi-picture JPEGs that the current
  loader identifies as MPO were excluded before benchmarking.
- In the first development examples, the automatic natural proposal predicted
  a 10.48% jaw reduction on one close-up but just 0.77% on another. A portrait
  with both eyes and mouth partly obscured by hands escaped detection. These
  examples motivate checking the actual rendered displacement separately from
  the proposed slider values and from the desktop defaults.

## Geometric controls and the desktop default

```sh
python -m tests.portrait_benchmark /private/manifest.json /private/shape --split dev --directions cover_low cover_normal cover_high --isolate-shape --measure
python -m tests.portrait_benchmark /private/manifest.json /private/print --split dev --edge 0 --directions cover_low cover_normal cover_high --measure
```

`cover_low`, `cover_normal` and `cover_high` hold overall strength at 92 and
defined makeup at 100. Only shape varies from 25 to 74 to 98. Replace
`cover_` with `natural_` for the same sweep under Natural. The original
always occupies the left column. The second command includes the full local
treatment. Both include nose, mouth, eye and cheek crops at the scale rendered.
The normal setting matches the desktop's portrait-only recommendation. On
groups the runner also enables all people. With `--isolate-shape`, the
analysis is unchanged but only the proposed face geometry goes to the renderer.

`--measure` runs the canvas projector at the output resolution, including
the displacement limiter and the actual resampler. Iterative inversion at
the 478 source landmarks yields an error in pixels, the 95th percentile
movement in pixels and changes in spans, measured along the original eye
line and its normal. This is distinct from both the slider values and the
solver prediction. Treat a large residual or an occluded span as inconclusive.

The baseline Linux Qt window selected Commercial, 92/74/100 by default. On
a smiling male studio photo the automatic treatment predicted eye width
+0.27%, jaw width −0.41% and nose width −0.38%. Eye size and lip thickness
both had values of 0.4 and displayed as zero. Direct slider probes on four
development photos also showed an independent field placement issue. At +85
the measured nose width gains were 1.697%, 0%, 0% and 0.523%. This requires
a localized correction to the shared `geometry._face_fields` nose operator
as well as the detailed `face_shape` operator. Preserve the parameter names,
ranges, neutral values, side trims, transform order and file schema. Existing
nonzero nose adjustments will render with the recalibrated footprint.

### Nasal controls

At 900 px output edge, eight real development photos were probed at −85,
−55, +45 and +85, with the source beside them. Centering width at landmarks
98 and 327, and using eye and upper lip clearance for size and length,
changed the +85 width response to +10.166% through +10.239%. The width
control's measured effect on eye width, eye spacing and lip height rounded
to 0.000% in all eight. Nose size at +85 changed alar width by +8.186% to
+8.905% and lip height by at most 0.054%. A turned head did show about 1%
mid-cheek movement where the nose nearly meets the visible profile.
The focused geometry, liquify, fitting and studio tests passed 331 cases.

The same probes found a second coupling. At +85 jaw width, mouth width
also changed +8.484% to +8.518%. The next change is limited to the
jaw-width operator and the existing per-side dispatch in `face_shape`.

### Jaw and lip isolation

In the same four baseline photos the +85 mouth-width edit changed nose
width by up to +11.584%. The support shared by mouth width, lip thickness,
size and placement now follows the photographed smile and the clearance
below the nostrils. Each jaw-angle control uses one local field. Its travel
decreases when the far angle projects over the lips or nose. Existing
nonzero mouth and jaw edits use these new footprints, with the same units.

On eight photos at 900 px with +85 jaw width, seven jaw spans grew by
8.491% to 8.513% and one turned face by 4.268%. The change in mouth and
nose width remained under 0.025% in all eight. At +85 mouth width the gain
was 8.729% to 12.753%, with under 0.025% nose change. On the turned head
the mouth edit still moved the projected jaw by 2.325% where the landmarks
overlap. The focused tests passed 345 cases.

On two unmodified baseline files we drove the Qt window offscreen through
open, portrait-only recommendation, shape 25 / 74 / 98, a manual nose edit,
undo/redo and full-size sRGB PNG export. Each canvas matched a separate
render. Repeating the normal setting via the actual MCP stdio process gave
identical decoded RGB pixels and PNG digests on both. At 25 / 74 / 98 the
first file showed only −0.145% / −0.385% / −0.525% nose width change.
This isolates a recommendation issue in addition to slider support.

### Shared projection integration

The current shared renderer and canvas projector both call
`geometry.geometry_extras` and `apply_geometry`. Automatic face and body
fields need a continuous source-derived boundary constraint in these two
paths. Keep the new argument optional, leave manual-only strokes alone,
compose hand-painted protection after all fields, retain the fold bound,
and keep the historical sampler for legacy recipes. Compare the same
sampler with and without the constraint. No UI, hair or recipe changes.

### Development baseline, measured in the canvas projector

At the source revision, 150 development images at a maximum edge of 1500 px
gave 162 detections on 145 images. Shape was measured in isolation. Count
a main face as moving when its 95th percentile displacement exceeds 0.025 px.
Only 82 met this test for Commercial at 74 and 98. There were 125 for
Natural at 74. Shape suppression can be appropriate for poor poses and
occlusions. These counts alone cannot measure quality.

|Commercial 74 route|Moving primary faces|Median eye width|Median nose width|Median jaw width|
|---|---:|---:|---:|---:|
|Masculine|31|+0.65%|−0.53%|−0.73%|
|Neutral|10|+0.33%|−0.08%|−0.02%|
|Feminine|41|+2.52%|−0.57%|−1.34%|

Routes are product settings, not demographic labels. Of the 82, 66 had
under 1% change in nose width and 38 under 1% change in eye width. Two
masculine looks reduced jaw width by more than 6%. The Natural setting
produced over 6% jaw change and over 4% mouth change on 36 main faces
each. This motivates recalibration of automatic geometry independently
from the surface settings.

### Automatic scene protection

`portrait_boundary` derives a soft travel budget from the original-image
segmentation proxy, measured face oval, scene structure, frame and known
neighboring faces. The scene test uses contrast-enhanced line segments with
background support on both sides, plus local variance measured from the
background side of broken edges. The idea of evaluating scene straightness
separately was informed by [Shih, Lai and Liang, SIGGRAPH 2019](https://research.google/pubs/distortion-free-wide-angle-portrait-on-camera-phone/).
Their application is perspective correction. This implementation uses
local inverse fields and distance constraints without their optimizer.

The taper grows with requested travel. It bounds the automatic displacement
by 40% of available clearance before the existing global fold check.
Independent face, body and manual strokes are added before the original
full-size painted protection mask and border taper. Paint also reserves
travel room for automatic edits to avoid a steep step next to a narrow
stroke. The optional argument does not select the sampler. Historical
face-only recipes still use the linear sampler and can change at a protected
boundary. The automatic guard requires a loaded source with its original
SHA-256. Direct array calls stay unguided by default. If the optional
segmentation model fails, the face mesh still restricts movement. Body
guidance requires the segmentation. Coarse segmentation near a silhouette
can reduce local contour travel. Transparent or very fine structures may
still require painted protection.

Run this opt-in test from `app/` on a separate set of annotated photographs.

```sh
python -m pytest -q tests/test_portrait_boundary.py
python -m tests.portrait_boundary_probe /private/manifest.json /private/segments.json /private/edges --split dev --edge 0
```

The segments file maps a case ID to a label, measured source line
endpoints in normalized oriented coordinates, and the verified body
controls available in that photo. For example, the record below is a
format example only. Draw the segments on the original before comparing.

```json
{"example": {"kind": "door", "lines": [[[0.21,0.24],[0.21,0.68]]], "body": ["shoulder_width"]}}
```

The columns are original, same controls without the automatic guard,
and protected output. Fixed stress settings are deliberately stronger
than ordinary automatic suggestions. Use `--modes modern legacy` for
only face controls. Neither arm uses hand-painted protection. The test
observes the real safety multiplier and inverse displacement in pixels
at the same source coordinates immediately before and after that cap.
It independently inverts the final canvas map to measure face spans,
shoulder travel, absolute displacement, normal drift, RMS and peak deviation
from a fitted straight line and inversion error. All edited people besides
the first are left inactive to measure spill. Sources and crops stay local.

Of 18 additional architectural and group photographs, two were unsupported
by the source loader and one had no detection. Additional checks included
an existing portrait in front of very fine striped wallpaper. The first
two full-resolution combined runs gave these maxima over the annotated
segments. The shoulder columns measure final, forward displacement.

|Scene and native size|Setting|Unconstrained peak|Protected peak|Shoulders, protected|Final scale|
|---|---|---:|---:|---:|---:|
|Boat rail, 951×1275|Normal|8.244 px|0.006 px|6.73 / 7.15 px|1.00|
|Boat rail, 951×1275|High|13.067 px|0.006 px|9.70 / 10.42 px|1.00|
|Door, 948×1275|Normal|7.181 px|<0.001 px|6.85 / 7.38 px|1.00|
|Door, 948×1275|High|11.624 px|<0.001 px|8.40 / 9.56 px|1.00|

At high settings the rail example retained the full 2.253 and 1.858 px
of inverse alar movement through the safety check. The corresponding
door values were 2.115 and 2.084 px. Both image sets were exported and
inspected at native size. The focused tests passed 364 cases.

### Remaining automatic and master-control coupling

At +85 the historical full-face horizontal scale also changed mouth width
by about 8.5% and nasal width by about 8.5%. Full-face vertical scale
changed lip height and nose length by about 12.75%. The next changes
target the existing width, length, cheek and per-side operators. The
shared parameter defaults and ranges stay the same. Live shape and
commercial proposals should fit the observed mesh once, preserving the
zero setting and region-specific occlusion stops. The Natural surface
pass must not replace that fit with a second stack of slimming controls.

### Independent head dimensions and cheekbones

Width and slimming now translate the two sides with clearance from the
outer canthus, nostril and smile. The cheekbone field retreats on a
foreshortened side. Length uses the brow-to-hairline and lip-to-chin
intervals. Its border feather scales with the maximum local shift. This
also fixes a cropped-mesh regression where 46 and 81 gave identical
results through the legacy fold limiter. The same feather is used by
the point estimator and both samplers.

For eight development portraits at 900 px long edge, +85 produced median
changes of +3.15% at the upper face, +3.80% in face height and +2.83% at
the cheekbones. The largest absolute change in eye width or aperture,
inner eye separation, nostril width, nose length, smile width or lip
thickness was 0.085% over the four nonzero positions of all three
controls. This uses the actual inverse map, including source guidance.
Inspection included a turned head and hair against both cheeks. The
initial comparison also found two minor reversals in head width near the
upper end, up to 0.31 percentage points. Investigate that interaction
separately from the location of these fields. The focused tests passed
386 cases.

### Fold limiter follow-up

The inexpensive bound combined maxima from different parts of the
image. When it would attenuate an automatic edit, refine the same 0.8
bound per bilinear cell in overlapping strips. This preserves the
mathematical bound, and the same scalar remains authoritative for the
whole map. Pure and mixed push/restore strokes retain their previous
response. A brush used only for protection supports the refined check.

On the same eight source documents at the 896 px guide size, all four
measured widths were correctly ordered on every photo. In the two
weakest progressions, going from +45 to +85 now increases measured upper
width from 2.159 to 2.517% and 3.314 to 3.929%. Previously the latter
ended at 3.321% at this size. All eight +85 width cases now have scale
1.0. A turned face still has much less room (0.844 to 0.915%). The
sampled 900 px intervals and 896 px intervals are separate experiments.
The 135 focused cases include both cell norms, brush consistency, a
strip seam, alpha, pose and zero displacement at the frame.

### Measure iris distortion, separate from eye size

For each usable iris, take the linear map between its two source
diameters and their equivalents on the rendered sampling grid.
Report the larger singular value divided by the smaller one minus
one, as a percentage. An isotropic enlargement or a rotation is zero.
Diameters below two pixels are unmeasurable. This is a shape check on
the photographed mesh, not a gaze classifier.

A first trial with stronger feature targets produced >5% change in this
ratio on 23 of 82 active primary faces at 98. The three-axis portrait
test (width, aperture and iris shape) catches issues not evident in
width alone. The measurement tests plus the jaw integration cases
passed 21 tests.

### Fit the measured features once

The shape solver now targets changes relative to the observed eye,
nasal and oral spans. Stronger directions have more room for taper.
Men’s, adaptive and original directions use smaller joint head and jaw
budgets. A style is a treatment choice. It does not supply an anatomical
target or determine who is in the photo. Fixed scene and per-photo
routing retain their separate contracts. The Natural lighting pass
can no longer overwrite a successful mesh solve or reactivate a rejected
one. Shape zero, per-side trims and explicit controls remain independent.

The solver also monitors both iris axes and shear, and can use eye
corners and the lower lid independently. Short brow-to-lid intervals
limit brow support. Before this last change one synthetic high-glam
case exceeded the iris test. The focused geometry, target and studio
tests passed all 260 cases after the change.

The following engineering comparison reuses the original 82 active
primary meshes, analysis measurements at 1100 px, and source guidance
at 896 px. It isolates geometry at 74 and keeps original eligibility
fixed. Values are medians measured on the actual sampling grid.

|Chosen direction|Photos|Eye width|Aperture|Alar width|Jaw width|Iris strain|
|---|---:|---:|---:|---:|---:|---:|
|Men|31|+3.84%|+3.80%|−3.24%|−0.43%|0.11%|
|Women|41|+5.33%|+5.50%|−3.61%|−1.23%|0.40%|
|Adaptive|10|+3.28%|+3.73%|−2.41%|−0.02%|0.24%|

No jaw moved by over 6%. Maximum iris strain at 98 was 1.68%. Two
eye changes and three nose changes were below 1% at 74. This leaves
out the 63 rejected primary faces and 5 missed photos.

During calibration a separate desktop run with all default Cover
groups on a 961×1440 seated portrait yielded +1.93/+5.64/+7.49% eye
width and −0.92/−3.31/−4.48% alar width at 25/74/98. The manual −70
nose adjustment after 98 produced −9.44%. The three automatic exports
matched actual MCP stdio exports exactly. This run preceded the iris
constraint, so it is not a final-build comparison.

## Occlusions and local eligibility

A plausible mesh can continue behind a fringe, frame, finger or mask.
Use source confidence patches around each feature and hand proximity to
veto automatic controls that cross a covering. If the whole face is
ineligible, independently check both eyes, alae and lips. An uncertain
map cannot authorize this fallback. No automatic change to head breadth,
brows or eye spacing is allowed in this mode. The full-face solver also
replaces the old fixed slim-face bundle in the four creative intents when
shaping is requested. No recipe keys were added.

The optional analysis fields `fit.partial` and
`measurements.partial_shape` report this restricted edit. The existing
`shape_ok` flag lets the desktop display a working tile. At zero strength
for shape, a shape-only pass resets just the enabled local keys, while a
full correction leaves existing geometry alone. Geometry stops inside the
oval use confident competing classes and the same gradient limits as the
outer boundary.

Linux Qt offscreen, desktop Cover with person controls only, unscaled sRGB
PNG, signed change in projected dimensions at 25 / 74 / 98. These three
development runs preceded the tile flag and zero-reset fix.

|Source condition|Both eyes, width|Alar width|Lip height|
|---|---:|---:|---:|
|Mask and microphone|+1.78 / +5.16 / +6.72%|0|0|
|Pink fringe across one eye|0|−1.35 / −3.90 / −5.17%|+1.26 / +3.88 / +5.08%|
|Glasses|0|−1.22 / −3.56 / −4.68%|+0.44 / +1.18 / +1.54%|

All three 74 exports matched the corresponding MCP stdio result exactly.
Desktop previews matched direct renders at preview size. In ten development
probes at a maximum edge of 896 px, peak sampling displacement on the
confident covering core was under 0.001 px at 98, with safety scale 1.
The probe uses class confidence above 185/255 and a margin of 4% of face
width inside the oval. This measures only detected obstructions. It cannot
certify thin, missed strands or the visible finish. The shape tile, reset,
hand and covering regressions in `tests/test_visible_portrait.py` passed
(21 cases). Keep private photos and measured grids out of Git.

## Surface isolation

```sh
python -m tests.portrait_benchmark /private/manifest.json /private/skin --split dev --directions surface cover_normal --isolate-surface
```

This keeps only the selected face's skin, local light, feature and cosmetic
parameters. Other detected people remain present with zero edits. Check the
`surface` record in each result. Core and join are separated at 3.5% of the
source face width inside the oval. The join ends 9% of face width outside
the oval. A changed pixel differs by over two 8-bit levels in any channel.
Class confidence thresholds are 182/255 in the core and 202/255 in the join.
The body class may include hands, neck or exposed skin. These are probes
based on a source segmentation, with no independent ground truth.

The two L* band ratios compare mean absolute contrast on the same flatter
78% of the observed skin pixels on the source guide (up to 896 px). A ratio
of one means unchanged energy in that band. They cannot diagnose real pores
versus noise or judge the result at print size. Inspect the eye, cheek, nose
and lip crops from a separate `--edge 0` export. Seven benchmark regressions
passed, including isolation and a deliberately changed covering.

### Iris near a fringe

The eye corners can be visible while a protected fringe crosses the iris.
Check for supported material around the iris ring, including clearance
for the local falloff. Six development cases switched to nose and lip
adjustments only. In a cached 145-primary-face reprojection at 896 px,
120 remained eligible for at least one local control. The highest measured
change in iris aspect at 98 fell from 4.73% to 1.89%. At 74 the maximum
fell from 4.15% to 1.27%. Safety scale stayed at 1. No measured eye width,
lid height or alar width regressed in absolute magnitude by more than
0.1 percentage point from 74 to 98. This isolates the geometric change
using the earlier analysis measurements. It omits the new hand-nose
check and is separate from end-to-end validation. The 22 occlusion
tests passed, including one with an exposed pupil and both canthi.

### Visible area and face ownership

On 24 deliberately difficult development images, the source-referenced
surface comparison at up to 1500 px gave the following counts of affected
guide pixels. This compares the initial reference against a candidate
including all changes through the new partition. Both runs disabled global
colour, hair, body and geometry. No thresholds were applied to zone area.

|Mode|Area|Reference|Candidate|
|---|---|---:|---:|
|Cover|Visible face|297063|317253|
|Cover|Hair inside oval|3611|0|
|Cover|Body inside oval|415|0|
|Cover|Outer join on hair / body|17 / 17|0 / 0|
|Surface|Visible face|459737|460318|
|Surface|Hair / body / clothes inside oval|1458 / 589 / 68|0 / 0 / 0|
|Surface|Body at the join|147|0|
|Both|Other detected faces|0|0|

On a pink-fringe case, the reference enhanced the projected eyelid through
the fringe. Its peak channel difference in the hair core was 15 levels and
1571 pixels exceeded two levels. Both values fell to zero. A blonde fringe
independently showed 1506 such pixels before and zero after. Across the 24,
the maximum difference in the hair and body cores was one level after
resizing. Median Cover skin MAE went from 1.750 to 1.759. This is a spill
check on measured regions, not a claim that the segmentation is perfect.

The partition uses the unedited source for the skin meter and for the
completed local face pass, including makeup. The neutral-reference exclusion
is unchanged. Broad lighting extensions must be connected to skin inside
the measured oval. Regions shared by two face meshes, hands and confidently
detected material are excluded. The extra render constraint uses v3 with
skin guard at least 95 and no manual skin strokes. Manual selections and
older versions retain their existing paths.

Twelve partition tests passed. The first integration run found two failures
on procedural charts with no semantic face signal. Preserve the user's
per-person direction by falling back to the mesh meter on an unlocated map.
Still check the mesh for contradictory evidence and keep the rendering
and feature guards. Both failures passed on repeat. The 24-image comparison
above predates that last fallback.

### Signed detail control

Version 3 of the native texture pass took a square root after clamping
negative slider values to zero. On seven development images at up to
1500 px, `skin_texture=-75` and zero gave identical RGB samples across
the frame before this correction. Negative amounts now attenuate only
current luminance detail aligned with source detail. The zero and positive
branches retain the prior response in this change.

With v3 and skin guard 97, the median fine-band ratio on these seven at
−75 / 0 / +35 / +75 was 0.758 / 1 / 1.119 / 1.257. The corresponding
middle-band ratios were 0.972 / 1 / 1.016 / 1.036. The bands use the
native correction radius (0.22% of face width, minimum 0.58 px) and
eight times that radius, with flat skin selected on the initial image.
The high setting also accentuated noise in a dark source. Tests in
`test_skin_frequency.py` cover both slider directions via the renderer,
zero, broad exposure and exact protection of erased pixels.

### Texture and grain

The first 470 integration tests passed on repeat, with six additional
subtests. The positive texture control previously treated uncorrelated
high-frequency noise as pore contrast. Estimate the robust deviation of
a mixed second difference relative to a wider high pass on native,
editable skin. Reduce the extra gain on both strong and poorly correlated
detail. No random texture, blur of the original or global denoise is added.

To isolate this response, take the original 280×152 cheek crops from
the development native run, convert to sRGB floats and call
`native_skin_texture` with unit mask, identical source and current RGB
and landmarks in the crop's coordinates. Measure mean absolute L* fine
contrast on that crop using the same face-width radius. This measures
the isolated operator. A native render uses actual permissions and
measures the whole visible face. The pressure bins are diagnostics,
not independently annotated noise labels.

|Pressure|Crops|+35 before / after|+75 before / after|
|---|---:|---:|---:|
|Below 0.1|120|1.134 / 1.134|1.292 / 1.292|
|Over 0.5|16|1.216 / 1.072|1.455 / 1.149|

Nine intermediate crops are omitted from the two medians. Inspected
examples included grain, mixed colour noise and clean pores. The five
focused tests passed on uniform, uncorrelated, structured, signed and
repaired examples. The smooth control still acts separately.

### Visible donors at the boundary

A final mask alone cannot prevent dark or brightly coloured areas from
contaminating a blur. In v3 the low pass, local variance, guided slope and
offset use only supported samples. Before reducing the native light plane,
accumulate the premultiplied plane and coverage separately. Leave the
independent lip-line estimate on the lip pathway.

On a constant editable patch (566 by 600 fixture, controls at 80, detail
88, guard 97), swap only the excluded surround between matching skin,
dark brown and pink. Compare the same two-pixel-wide strips at offsets 0,
3 and 9 px inside the patch. At the first strip the largest deviation in
8-bit units was 13.33 for shine, 7.24 for wrinkle relief and 4.22 for
smoothing. After weighting, all 11 tested controls were below 0.01 on
all three strips. The test file also covers a textured patch, negative
controls, a native downsample and exact identity outside the mask.

Repeated the 24 development photographs at up to 1500 px in surface
isolation. For the cover preset, guide-scale median fine/middle ratios
were 0.943/0.935 before weighting and 0.942/0.945 after. None of the
14 sufficiently large hair cores, 23 hair joins, 13 background joins or
three secondary sitters exceeded the two-level threshold in either version.
These high-confidence samples miss fine strands. In a separately traced
pale fringe (15,702 px) the upstream baseline changed 641 px above that
threshold, compared to zero before and after weighting. A different thin
strand (298 px) still had one pixel above threshold, down from a peak of
four levels to three. These small hand-marked regions describe examples,
not a general hair accuracy score.

The 14 frequency regressions passed. The combined portrait suite passed
484 tests and six subtests on CPU. Native checks continue separately.

### Repeatability under load

A 951 × 1275 long shot missed once during concurrent native exports and
succeeded on retry. Repeated five development photos with the real local
model and simulated the optional group deadline expiring after detector
call 1, 2, 5, 7 or 80. Substitute only the clock in the portrait module.
The last case acts as the unexpired reference. With the earlier schedule,
two small sitters returned no result in three and two trials respectively.
One single portrait, a pair and a group of four remained stable.

Run the initial frame and at most five fallback tiles unconditionally when
the full frame misses. Budget up to three verification crops per shortlisted
sitter (maximum five). Continue to reject unverified clipped meshes.
Additional group searches still use the original two-second deadline, so
the number of *additional* people found can still depend on runtime load.
At the same five expiry points all five examples returned their reference
counts and boxes (rounded to four decimal places). The two small portraits
needed seven calls each when already out of time. The 38 tests in
`test_portrait_detection_budget.py`, `test_portrait.py` and
`test_portrait_guardrails.py` passed. The change does not resolve extreme
occlusion or guarantee a fixed wall time on slow hardware.

### Desktop and full-size entry probe at 01b9776

Run each photograph in a fresh process with a fresh output directory. This
opens a copy in the actual Qt main window, indexes the settled preview by
revision and reads the tagged PNG saved by the export panel. Keep both
the test directory and the Qt profile under it private.

```sh
QT_QPA_PLATFORM=offscreen python -m tests.portrait_entry_probe /private/manifest.json /private/gui CASE --split dev --portrait-only --manual --rpc low normal high
```

The regular portrait-only cover recipe kept strength 92 and makeup 100.
Click auto once and vary *only* the shape slider, then undo, redo and set
manual nose width to −70. The probe records the visible whole-step
controls and actual recipe, screenshots, the preview image, native exports,
RGB hashes, landmark span estimates and aligned crops. Each strip runs
from original through 25, 74 and 98, then the optional manual setting.
The eye, nose, cheek and mouth crops have no scaling.

|Source|Preview|Eye width at 25 / 74 / 98 (%)|Nose width (%)|Jaw width (%)|Manual nose (%)|
|---|---|---|---|---|---:|
|961 × 1440|961 × 1440|1.83 / 5.47 / 7.29|−0.93 / −3.35 / −4.55|−0.58 / −1.03 / −1.16|−9.46|
|2560 × 2221|1800 × 1562|1.51 / 4.36 / 5.75|−0.85 / −3.34 / −4.56|−0.87 / −2.17 / −2.83|−9.25|

Across ten states, preview RGB was identical to a separate render of the
same snapshot. The displayed controls rounded by at most half a step.
Forward spans from the projector at preview and full size differed by
at most 0.001 percentage points. The recorded canvas map when present
was within 0.005 points of the full-size projector. These are estimates
from the renderer's maps. They do not re-detect the edited faces.
A separate stdio process repeated all three automatic settings on the
first photo and 74 on the second. Each decoded RGB export matched its Qt
counterpart exactly. Inspected the window, face, eye and mouth strips
including the pink fringe, shimmer and lipstick on the larger image.
This checks the Linux offscreen Qt path. It does not test native screen
colour management, a packaged build or GPU rendering.

The full-size surface-only repeat on 20 development sources also finished.
Relative to b899d9a the 11 usable hair cores went from 8 with changes above
two levels (4209 guide samples) to zero. Body cores went from 2 of 3
(369 samples) to zero. Fine/middle median ratios were 0.941/0.936 and
0.945/0.940 respectively. These counts use semantic cores, so isolated
strands and misclassified regions still require visual inspection.

### Checking an actual silhouette

A joint can move while a collar stays fixed. For body and combined probes
the local scene JSON may additionally carry `silhouettes`, an array of
polylines per photo. Mark each with at least three evenly spaced normalized
image points on the original, clothing on the right as one walks the
curve. Sample a sleeve from the lower left towards the neck, then the
opposite sleeve from the neck towards the lower right. Skip ambiguous
occlusions. Record segments and silhouettes independently from the edit.

The runner reports forward travel and the absolute component normal to
each outline. It also reports parallel samples 2.5% of shoulder span inward
and 1%, 2.5% and 6% outward. A band may cross hair or another part of the
subject, so inspect outliers before treating them as background damage.
The whole-frame background metric still measures inverse travel on a fixed
grid from the source segmentation. Continue to check the independently
marked straight lines using absolute travel and bend residuals.

On the 11 body cases at up to 896 px, high combined controls at e125412
gave median travel of 6.02 px at shoulder joints and 1.79 px in the inner
band. Median travel at the actual clothing edge was below 0.01 px. One
white shirt moved 11 px at the joints while a thin strip of wall outside
the stationary shoulder moved up to 2.18 px. This gap is a failure even
when hard lines are well protected. Twenty tests in
`test_portrait_boundary.py` passed, including a translated corner and
off-screen parallel samples.

### A second boundary at confident background

After 9dd54de, restrict the pose field by signed distance to confident
background as well as the existing low-confidence subject boundary.
Allow a narrow continuation across the outline only where there is
space after subtracting a source segmentation cell. Keep face fields,
paint strokes, the final fold check and historical sampler selection
unchanged. This does not change the body shape controls themselves.

Repeat the 11 combined high cases at guide size. The count of confident
background sites moving over 0.5 px fell from 5689 to 171. Worst travel
fell from 2.99 to 1.10 px. The largest peak on a marked straight line
remained 0.24 px. The global cap remained 1.0. Median joint travel was
6.02 px and median inward-band travel 1.79 px before and after. The white
shirt's exterior peak fell from 2.18 to 0.07 px and its actual shoulder
edge median rose from 0.01 to 0.61 px. Inspected the source, output and
motion map at shoulders in front of a plain wall, door, striped wall,
brickwork, timber braces and a window. Earlier trials allowing every
detected line to move on the subject side caused up to 2.37 px drift on
marked lines. That version was discarded.

The median across all clothing edges is still just 0.04 px. Distant
figures and very close scene structures can have nearly stationary
sleeves. A parallel band also crossed a region of ambiguous coat and
doorway in an archival photograph. The small frame is a development
check. Run the same test with `--modes combined --edge 0` for final
delivery sizes. The 23 boundary tests passed on CPU.

### One covered eye

Keep the paired makeup veto, but evaluate a single visible eye separately.
Require direct evidence for the opposite covering, a clear visible side,
hand and frame checks, an open lid and a plausible iris entirely measured
on that side. Reuse the existing viewer-left or viewer-right eye size trim.
This is a small isotropic change around the observed centre. It needs no
new recipe keys. A full auto pass preserves a pre-existing nonzero trim.
A dedicated shape pass can replace it or reset it at zero. A stored flat
recipe cannot distinguish a previous automatic trim from a manual one.

```sh
python -m tests.portrait_benchmark /private/occlusion.json /private/eye --split dev --edge 1280 --directions cover_low cover_normal cover_high --isolate-shape --measure --keep
```

Compare both viewer-side eye strips, even when the wider eye is covered.
The output adds per-side corner span, lid span, peak travel and centre
travel. Look for motion of fingers, fringe or frames as well as change in
the visible eye. For a close-up and a distant face the same percentage
can correspond to very different travel in pixels.

An exploratory set of 14 additional photographs and four earlier
development cases yielded 15 detections. Ten had a unilateral covering.
Eight passed this check. A sharply averted gaze and reflective glasses
were held. At 98 the exposed span increased 2.06–4.68% across the eight.
The covered eye corners and lids stayed stationary. Compared with the
unwarped source, a disc of radius 0.58 eye widths about the hidden centre
was byte-identical in those eight isolated trials. Inspected both eyes
at 25, 74 and 98 including pink hair, a hand and a draped textile.
The three missed faces (two dense hair covers and a hand) remain unresolved.
This selected series does not estimate detection rates.

The Qt offscreen entry probe on the 824 × 969 pink-fringe source showed
+1.20%, +3.54% and +4.68% on the exposed eye, zero hidden-eye travel and
zero estimated iris strain. Settled previews matched direct rendering,
the PNG replay matched at all four states and the normal stdio recipe
matched the editor. The larger portrait selection passed 230 tests, with
19 single-eye cases rerun after adjusting retained-trim reporting.

### Checking native skin relief

Two high-strength examples showed a flat patch beside the nose or
under the cheek highlight. Texture present across several pixels was
still in the base of the guided filter. Its local correction could
remove it even with the detail control set above 80. For precise v3
skin smoothing, separate the narrow component of the proposed tonal
correction using the visible post-repair skin support. A high detail
setting can now attenuate that component. Clamp the change between its
previous value and zero at every working pixel. Preserve outlier
corrections and the old response at low detail or unresolved scale.
The signed texture control remains independent.

The comparison tool now accepts a fixed subject and linked preset
strengths, for example from the app directory

```sh
python -m tests.portrait_benchmark /private/sources.json /private/skin-a --split dev --edge 0 --ids CASE --subject m_pop --directions linked_50 linked_100 --isolate-surface
```

Linked levels change portrait, makeup and shape together before isolating
the requested pass. Continue to use the cover levels for a shape-only
slider test. The surface run excludes geometric movement. It writes
both original-scale cheek windows (up to 390 × 266), then measures
a luminance band between 0.18% and 0.5% of face width on the same
source-selected skin. The ratio compares mean absolute contrast. The
cosine similarity checks that texture retains its location and sign.
Low signal or insufficient skin yields no ratio. A small face or a
covered cheek is not counted as a perfect match. Check the saved crops
as a guide can include moustache or exclude real skin.

Instrumented full-size renders of the two high-strength cases kept the
same analysis, masks and post-repair pixels. In an inner cheek region
with high texture support and moderate middle-band residuals, the
contrast ratio immediately after the portrait pass went from 0.763 to
0.844 on a 1394 × 1792 moustached portrait and from 0.868 to 0.929
on a 2560 × 2221 bright makeup portrait. Inspected the source, repair,
control and candidate eye, nose or cheek crops. These are local stage
diagnostics before geometric resampling. The separate PNG probe uses
a wider semantic region. For the first case at 100 it measured 0.864
and 0.868 on the left and right cheeks, with similarities of 0.961 and
0.965. At 50 the two ratios were 0.917 and 0.920. The portrait and
benchmark selection passed 284 CPU tests.

The independent full-resolution isolated-eye checks also reached
4790 × 3193 on a close-up. Four of the six additional high occlusion
cases enabled a single side. The largest exposed corner travel was
4.3031 px, with at most 0.0001 px at the hidden eye probes. The other
two held both eyes. Reviewed the individual eye strips including the
reflection in a green iris, dark fringe and theatrical makeup.

### Style-specific eye proportions

Revisited the common and high settings after reviewing original-size
portraits. Asking for a smaller lid opening did little while the error
tolerance was expressed in fractions of the whole face. Width dominated
the objective and uniform eye scaling still opened both lids. Give the
short span a relative error budget with a floor for small openings.
Interpolate width and lid goals independently near the high end for each
named treatment. Follow an already chosen form in the per-photo route.
Neutral, adaptive, original and unassigned directions retain their prior
targets. A photographer can still use the individual manual controls.
The treatment names describe editable preferences.

In a diagnostic sweep of 14 development cases, evaluate different
directions on the same meshes. Recompute the nonlinear result on the
source landmarks using the stored analysis footprint. These estimates
precede scene protection. For the 12 active paired comparisons for
`m_pop`, median change in width / lid opening at 74 moved from
4.95 / 5.21% to 3.72 / 3.42%. At 100 the change went from 6.82 / 7.21%
to 5.43 / 5.03%. For `m_business` at 100 the corresponding change
was 4.88 / 5.23% to 4.04 / 3.58%. For the ten overlapping
`f_polished` comparisons at 74 it was 5.29 / 5.82% to 4.47 / 4.81%,
with 6.69 / 7.23% still available at 100. This is a paired development
comparison, not a population preference. The 14 cases × seven directions
× three amounts had no measured decrease in width from 74 to 100 beyond
0.05 percentage points. Inspected both the face and eye including the
short-haired portrait, moustache, freckles, coloured fringe and strong
liner. High eye makeup still needs checking separately from the shape.

All eleven treatment paths were also exercised on a common controlled
mesh at ten amounts between 25 and 100. Width and opening grew at each
sampled amount. The focused geometry, one-eye, personal fit and visibility
selection passed 165 tests. For the fixed-treatment comparison, use the
benchmark with `--subject m_pop --directions linked_25 linked_50 linked_74 linked_100`
or `--directions cover_low cover_normal cover_high` for a shape-slider
change at constant portrait strength. Use `--measure` for the composed
coordinate map. Keep the blend of makeup and skin active for the end
result and compare with `--isolate-shape` on the identical originals.

### Selecting a treatment on the desktop at 7d49972

Start the application probe with the treatment in addition to portrait
scope. Select a different output directory for each repeat.

```sh
QT_QPA_PLATFORM=offscreen python -m tests.portrait_entry_probe /private/sources.json /private/ui-check CASE --split dev --portrait-only --subject m_pop --manual --rpc low normal high
```

The probe switches to the portrait panel, checks that the selector is
visible and enabled and sends its activation signal. No additional
automatic button click is used. Check both the persisted choices and
analysis report after each shape change. Portrait strength remains 92
and makeup 100. The actual Qt export dialog writes full-size PNGs.

* Short hair, 961 × 1440, `m_pop`. At 25, 74 and 98 the measured width
  gains were 1.50%, 3.96% and 5.60%. Lid opening grew by 1.38%, 3.72%
  and 5.23%. The jaw narrowed by 0.58%, 1.02% and 1.16%. Nose width
  moved from −4.55% at 98 to −9.46% with a manual setting of −70.
* Pink fringe, 824 × 969, `f_polished`. At the same amounts the exposed
  eye widened by 1.20%, 3.54% and 4.68%. Peak measured travel there was
  0.42, 1.24 and 1.64 px. Both corner and lid samples under the fringe
  had zero measured movement. The jaw stayed still. Nose width moved
  from −5.77% to −8.40% with the manual edit.

On these two photos all ten canvas captures matched their separate
preview renders exactly. Both manual edits preserved the eye readings.
All three automatic settings of the first and the middle setting of the
second matched independent stdio MCP replays, both the face controls and
the decoded export RGB. Inspected the panel screenshot and both eye
windows at source resolution. These two images fit the preview limit.

Repeated the same desktop probe on four more original files with the
treatment selector from e69910b. The following signed changes are from
the final export map. The last column is the maximum absolute difference
in percentage points across measured proportions and edited states
between the preview and export. The three values in each eye column
correspond to shape 25, 74 and 98.

| Treatment | Source size | Eye width change % | Jaw at 98 % | Nose at 98 → manual −70 % | Max difference |
| --- | --- | --- | --- | --- | --- |
| f_glam | 2560 × 2221 | 1.37 / 3.52 / 4.74 | −2.79 | −4.60 → −9.26 | 0.003 |
| adaptive | 1000 × 1500 | 0.80 / 2.94 / 3.97 | +0.34 | −3.53 → −9.33 | 0.000 |
| f_polished | 5760 × 3840 | 1.60 / 4.42 / 6.35 | −2.05 | −5.33 → −9.73 | 0.001 |
| f_soft | 5760 × 3840 | 0.96 / 2.86 / 3.80 | −0.09 | −3.48 → −8.40 | 0.044 |

The two largest images previewed at 1800 × 1200. The four additional
five-state canvas sequences matched separate preview renders exactly.
The displayed integer sliders differed by at most 0.5 from the floating
point controls. Each normal-strength stdio replay matched both the
controls and the decoded RGB of the desktop PNG. The first f_glam
client reached its 60 s timeout. The retry and the other three replays
used a 300 s client wait on this busy CPU host. The two 22 MP exports
took 66 and 116 s in those runs. No change to application timeouts.
These are Linux Qt offscreen checks with CPU rendering. Pixel agreement
does not establish interactive speed or cross-platform rendering parity.

The second private visual review pairs 7d49972 with 57223c6 and b899d9a
and separately ablates background protection at 723bebe. All 224
lossless crop objects in that review matched their local RGB bytes and
dimensions. It includes failed cases and uses development photos only.

### Matched full-size checks

For the surface-only PNG pair at 2d396da and 3aceb0e the high cheek
ratios on the moustached portrait were 0.804 / 0.817 before and
0.864 / 0.868 after. On the bright makeup portrait the corresponding
ratios were 0.872 / 0.893 and 0.925 / 0.950. Both cheeks across all six
paired photos at 50 and 100 had higher band contrast and positive change
in signed similarity. The source crops were byte-identical across the
runs. The two small face windows in a group photo largely overlap, so
these are paired image diagnostics, not independent skin observations.

Repeated the eleven combined controls on original-size images including
7044 × 5760 with 69 traced scene segments. The two arms at 9dd54de and
2ba67d8 used the same sources, shape settings and sampler. On the
confident-background grid, sites travelling over half an output pixel
fell from 8504 to 435 at normal and from 8829 to 444 at high. Maximum
travel went from 11.39 to 3.23 px and 12.21 to 3.45 px. The maximum
absolute marked-line displacement was unchanged at 1.01 and 1.12 px,
as was its worst bend RMS at 0.049 and 0.054 px. Primary eye width
readings were unchanged to the reported precision. Across the eleven
silhouettes the median of high edge medians was only 0.048 px. The
white shoulder had 3.39 px median travel and its exterior peak fell
from 12.21 to 0.40 px. Residuals on a striped wall behind an ear and
at a jaw against a bright window need separate investigation.

### Keeping a fixed strip fixed beyond the cheek

On a 2307 × 2668 portrait a fine striped wall moved in a sliver behind
a stationary jaw. The room available for a face field grew again on the
far side of a detected anchor. Subtract the exterior distance to the
subject from the distance to the anchor. Keep the mesh floor and the
original stop as an upper bound outside the floor. The combined distance
can change twice as fast as either input. The factor of two thirds
leaves headroom before the .4 travel taper. The final fold check remains
authoritative for any actual source and field.

The new probe keeps the overall background measure. It also reports
the subset at least one 256-grid cell inside confident background, with
no numeric peak if this subset is empty. For each arm save the worst
measured background site and worst marked segment point in source
coordinates. Each of these windows contains source, unconstrained
and protected pixels at identical locations. The earlier midpoint
windows remain available. An absolute displacement of a straight line
is still counted even if its fitted bend residual is zero.

Measured 8 slopes × 4 gaps × 3 parameter sets in a 345 × 345 controlled
field. Simply subtracting the exterior distance dropped the same-path
global scale from 1 to 0.878 on a 48 degree case, losing 0.80 points of
nose correction. A more gradual transition preserved each of the 96
previous cap values, eye widths and nose widths, to recorded precision.
The largest change in jaw width was 0.447 points. Travel more than three
pixels beyond the line fell from a maximum of 1.352 px to below 0.001 px.
The 32 boundary tests passed, including scene and brush interactions,
historical recipes and a subset of these diagonal cases.

The striped wall repeat used identical combined controls and the same
native export path as at 2ba67d8. At normal and high, counts over 0.5 px
fell from 338 and 346 to 5 each among 285119 samples. Peaks dropped from
3.049 and 3.180 to 0.825 and 0.854 px. Inspected the residuals near the
jaw. They lie in the transition band. Across 278470 interior samples
the maximum was 0.0001 px in each arm with protection. Full-scene
eye / nose / jaw width changes were unchanged at +6.54 / −4.66 / −2.38%
and +9.95 / −6.93 / −2.67%. High corner travel was 6.12 to 6.47 px both
before and after the final cap. The smaller observed movement at the
joint between stubble and a bright window can be part of the actual
jaw, so it remains included in the all-background measure.

### Native background ablation at 723bebe

Used the same source, landmarks, modern recipe, sampled field and PNG
exporter in each pair. Only the automatic boundary input was bypassed.
No brush or new slider was added to select another rendering path.
Numbers before and after the slash below denote bypass / protection.
The corner column reports the maximum of the four eye-corner travel
magnitudes after the final cap. All lengths are in export pixels.

| Scene and combined strength | Max line drift | Worst bend RMS | Global scale | Corner after cap | Eye width change (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stripes 1.0 | 10.699 / <0.001 | 1.152 / <0.001 | .493 / 1 | 2.16 / 4.39 | 3.12 / 6.54 |
| Stripes 1.5 | 10.606 / <0.001 | 1.119 / <0.001 | .329 / 1 | 2.13 / 6.47 | 3.07 / 9.95 |
| Window 1.0 | 6.377 / .007 | .575 / .001 | .303 / 1 | 1.42 / 4.70 | 1.89 / 6.53 |
| Window 1.5 | 6.295 / .007 | .561 / .001 | .202 / 1 | 1.40 / 6.93 | 1.86 / 9.46 |
| Brick 1.0 | 16.976 / 1.009 | .805 / .049 | 1 / 1 | 2.82 / 2.82 | 6.54 / 4.87 |
| Brick 1.5 | 25.681 / 1.116 | 1.223 / .054 | 1 / 1 | 4.16 / 4.16 | 9.95 / 7.40 |

Both arms had the same pre-cap maximum on these six runs, equal to
the protected post-cap column. This aggregate can hide a different
corner going to zero. On brick at 1.5 the fourth corner is stationary
with protection and the two widths change by +9.88 and +4.95%.
Inspect that edge before interpreting the reduced width as a global
scale issue. The worst protected segment crop contains an overlap with
hair. At the window, 93 of 362503 confident samples still move over
0.5 px at high strength, with 3.449 px peak by the jaw. None of the
356133 interior samples exceeds 0.5 px. Their peak is 0.333 px.

Retested face only at normal and high with both the modern and historical
control sets. At high on stripes the modern line peak fell from 34.44
to below 0.001 px with eye width +9.95% and scale 1 in both arms.
The historical pair kept its 0.87248 scale and +7.60% eye width, with
line peak 26.13 to below 0.001 px. At the window the modern line peak
fell from 34.70 to 0.007 px and eye width went from +9.95 to +9.46%.
The historical pair kept its 0.77483 scale and changed width from
+6.69 to +6.54%, with line peak 23.70 to below 0.001 px. All four
normal-strength pairs had scale 1 before and after. These are paired
measurements on three development scenes, not general guarantees.

### Rigid objects close to the eyes

For a single photographed object such as a pair of glasses, mark both
rims, the bridge and visible temples in the unedited, oriented image.
Use one JSON mapping from the source ID to a list of at least three
distinct [x, y] pairs, normalized by width minus one and height minus
one. Use the same annotations with both checkouts. Keep the file local.
Do not derive sites from the edited mesh or combine separate objects.

```sh
python -m tests.portrait_benchmark SOURCES.json OUTPUT --split dev \
  --ids sample --directions cover_normal cover_high --edge 0 \
  --rigid-sites POINTS.json
```

This option measures facial features on the same field and adds a
matched native crop centred on the mean of the marked points. For each
direction, `rigid.travel` includes all absolute movement. The separate
`rigid.deformation` metric subtracts the best translation and proper
rotation in pixel space. Magnification, shear and local bending count
as deformation. Both report RMS error and the peak with its source
coordinates. RMS weights the marks equally, so dense sampling in one
area changes its contribution. Check the inversion residual as well.
The crop shows context and can be smaller than a whole pair of glasses.
A detector miss can still yield zero movement. Review the face count
and the measured eye, nose and jaw response alongside both errors.

The 54 benchmark and boundary checks passed together, including
non-square rotation with translation, anisotropic stretch, invalid
marks and a native PNG with no detected face.

On an independently marked red frame, the CLI and a separate native
driver produced the same 1200 × 1800 RGB digest and four distance
summaries on 34 points. With 723bebe at cover_high, absolute motion
peaked at 3.92971 px with 1.81675 px RMS. Removing the rigid motion
left 3.43332 px peak and 1.76552 px RMS. The inversion residual was
0.00070 px. The fitted-frame error confirms a geometric change, even
though the eyes themselves only grew by 4.60%.

### Protecting high bridges, pale rims and blurred dark lenses

The additional automatic eye check uses the existing roll-aligned
332 × 210 plate. It looks for a crossing supported by both lower arcs
or both temples. A single lash, brow or glint is insufficient. A second
test looks for two broad shadow panels relative to the photographed
bridge and the cheek below each eye. Neither fallback is enabled below
32 px between the eye centres. They feed the existing eye safety signal.
Explicit eye controls, image serialization and the warp remain unchanged.

Each development comparison against 723bebe used the same pixels and
meshes in both arms.

* On 162 faces from 145 cached development photographs, the five
  additional detections all contained eyewear on inspection. All 24
  existing risks at or above 0.45 were unchanged.
* A separate check used 48 originals including 21 further eyewear
  photographs, 17 dark-lens scenes and ten previously seen cases.
  Detection on the standard 1800 px analysis proxy yielded 53 meshes.
  At the 1100 px measurement size the 32 prior risks at or above 0.45
  retained their scores. Nine more subjects were flagged, including
  three with dark lenses. One already had unusable eye angles. The
  second person in the two-person dark visor case retained open eyes.
  Two files had no detections. A third distant person in another group
  was missed in this run. These sets overlap. These counts measure
  changes to the safety signal, not end-to-end detection accuracy.

The first paired-frame prototype mistook periodic shading for glasses.
A horizontal ripple also triggered the older check in isolation.
Exclude non-specific arc evidence when most rows across both lower
windows support a line. Preserve independent broad-lens and rimless
checks. The focused regression passed 417 tests including the earlier
single-eye fixtures, seven ripple frequencies, tilted frames, missing
sides, lid-only shadows, iris changes and the normal portrait renderer.

The native rigid-site probe on the initial paired-frame prototype used
identical source RGB and landmarks in both arms. The final check gave
the same 1100 px eye decisions on these four photographs. Entries are
normal / high. The marked frame was stationary to 0.00001 px after
protection on all four. A separate semantic check had already protected
the fourth in the earlier renderer.

| Frame | Original peak px | Original residual RMS px | High eye width before → after % | High nose width before → after % |
| --- | --- | --- | --- | --- |
| Red high bridge | 2.949 / 3.930 | 1.311 / 1.766 | +4.60 → 0 | −3.70 → −3.69 |
| Thin wire | 0.552 / 0.727 | 0.283 / 0.377 | +4.71 → 0 | −4.34 → −4.96 |
| Pale lower rim | 3.128 / 4.312 | 1.455 / 1.983 | +2.49 → 0 | −4.76 → −4.75 |
| Semi-rimless | 0 / 0 | 0 / 0 | 0 → 0 | −5.55 → −5.02 |

This deliberately gives up automatic eye enlargement and whole-face
taper when rigid frames are at risk. On the red high bridge the previous
−1.25% jaw change also went to zero. A narrow lower-lid proposal left
the marked points still but gave roughly 2–2.6% iris aspect change on
five meshes. A lower-face-only alternative reached a low aviator rim.
Neither alternative is enabled. The remaining local fit may adjust a
verified nose or mouth. A zero frame error by itself is insufficient.

### Interior adjustments on a cropped silhouette

When an outer cheek or chin anchor lay exactly at the boundary, the
global fit rejected the frame. If the other checks had succeeded, this
failure also bypassed the local fallback. Four real photographs in the
development set lost all automatic shape adjustments in this way.

Route those cases through the visible-region fit when semantic evidence
is available. Keep the normal pose and visibility tests and require a
complete local falloff inside the photograph for each proposed control.
Use the same support check at shape zero to preserve unrelated edits.
Whole-face and outline solvers still require the uncut anchors.
Predictions omit the unavailable head and jaw dimensions.

Run the portrait benchmark at `--edge 0 --directions cover_normal
cover_high --isolate-shape --measure`. These measurements come from
the first interior-fit trial with native PNG readback. The final guard
retains the previous 0.88 minimum aspect ratio. All four trials were
above it. Width changes below are signed percentages, normal / high.

| Input | Eyes | Nose | Mouth | Jaw |
| --- | --- | --- | --- | --- |
| Cropped temple, 2736 × 3648 | 5.84 / 7.92 | −3.80 / −5.04 | 1.19 / 1.56 | 0 / 0 |
| Yellow veil, 1080 × 720 | 0 / 0 | −2.81 / −3.74 | 0 / 0 | 0 / 0 |
| Four detected faces, 960 × 960, largest face | 2.16 / 2.86 | −2.05 / −2.72 | 0.04 / 0.06 | 0.02 / 0.02 |
| Stage lashes, 2320 × 2900 | 4.30 / 5.98 | −4.34 / −5.76 | 0.71 / 0.94 | 0.12 / 0.16 |

Inspected the original, both results and native details. The veil still
covers one eye, and the lip field crosses the crop. Only the nose was
eligible there. Across these measurements the maximum iris aspect change
was 0.021%, with inversion residuals below 0.001 px. The stage-makeup
case has a visible upper contour just beside an eye. Even without jaw
or temple controls its upper width changed by 0.59% at high. A fixed
photo edge does not imply every nearby contour mark is stationary.

The final focused run passed 219 tests, including three crop directions,
incomplete mouth falloff, obstructed eyes, missing hand evidence, failed
anchor validation, full auto, shape reset and manual contour retention.

## Repeatability on detected groups

On a busy host, two confirmed faces could exhaust the optional two
second budget before the first extra tile. On a glasses group this gave
two subjects in one run and three in another. A second failure appeared
in a three-subject photo. One of four meshes put its iris centre on a
neighbour, extending 44% of the core face span past its own bounds. This
invalid duplicate also changed the order of the subjects.

Check the two iris centres against the 468-point mesh before clipping.
Within a detector response, require agreement at eight facial anchors
before merging overlapping boxes. In an established group of small or
mixed-size heads, reserve at most 25 search calls and three more per
vacant position up to the existing five-person limit. Rejected searches
also consume calls. Complete views have priority. A detection split
across two tiles can suggest a position with the spare budget only.
Require both a new centred detection and independent close-up agreement
before adding that person. A single or absent initial subject retains the
speculative deadline.

The development check used 16 local originals with SHA-256 verification.
Run the model twice on the same oriented RGB guide from
`analysis_image(engine.prepare_preview(doc, 1800), 1280)`. Patch only
`portrait.time` in the isolated test process. Advance its monotonic clock
by 3 seconds per read on the first pass and 0 on the second. Compare
ordered SHA-256 hashes of float32 landmark arrays, count actual detector
calls and inspect the boxes over the original guide.

| Model calls across all guides | Expired clock | Idle clock |
| --- | ---: | ---: |
| Prior detector | 45 | 207 |
| Revised detector | 232 | 232 |
| Prior meshes including the erroneous duplicate | 38 | 39 |
| Revised meshes | 39 | 39 |

All 16 ordered results now agree between clocks. The three valid meshes
from the four-mesh photo were bitwise retained. A group in coloured
stage light gained a fifth person at a tile seam. The four prior meshes
were unchanged. The other 14 guides match the prior idle-clock run
exactly. Elapsed time ranged up to 1.63 s in this run. Host contention
varies significantly and the fixed budget can cost more than a timeout.
Distant bystanders, partial profiles and people beyond the five-person
limit can remain undetected. The count is a consistency check, not recall.

```sh
python -m pytest -q tests/test_group_portraits.py tests/test_portrait_detection_budget.py tests/test_portrait_guardrails.py tests/test_studio_portrait.py::test_group_tile_candidates_require_a_second_local_confirmation
```

33 tests passed, including independent crop confirmation and duplicate,
overlap, load and call-budget regressions. This stage measures detection
only. A separate desktop check exercises the actual edits and inspector.

## Partial shape reports in the desktop inspector

The first crop trial passed native batch export. A separate run through
the Qt portrait selector then raised a missing `jaw` key on **both**
a 2736 × 3648 cropped temple and the 960 × 960 group with a cut chin.
The inspector reads jaw, eyes and nose for every applied fit. The report
now projects the local proposal onto the two available jaw samples as
well as the interior features. This measures overlap at those samples.
It neither enables a jaw control nor estimates the missing contour.

Preserving a prior single-eye trim used to remove eye measurements from
the fit even when a visible nose or mouth was still adjusted. During
analysis, measure that remaining proposal independently. When preserving
the trim, publish its projection and keep the operator's setting intact.
Older reports without that separate projection count no new enlargement
from the retained trim. No new editor widget or saved recipe field.

139 tests passed in the focused run below. The regressions call the real
inspector formatter on partial reports and check the remaining projection
against the active proposal after pinning. The original two failed desktop
runs are retained as failures in the private log.

```sh
python -m pytest -q tests/test_single_eye_fit.py tests/test_clipped_portrait.py tests/test_personal_fit.py tests/test_visible_portrait.py tests/test_portrait_targets.py tests/test_group_portraits.py
```

### Desktop verification of the inspector fix at d41c958

The opt-in entry probe now supports `--all-people`. It selects the group
after applying the treatment and checks the saved face list. It records
the displacement, preview and full-size crops per detected person.
The GUI and session schema are unchanged.

With the ordinary Linux offscreen Qt controls and exported sRGB PNGs,
DO05 (adaptive, 5 people), SH13 (f_soft, 3) and BQ23 (adaptive, 3)
completed original, 25, 74, 98 and manual nose −70 including undo/redo.
Canvas vs direct preview maximum RGB error was 0 across 15 states.
Normal stdio replays matched decoded desktop output for all three.
The largest sampled canvas vs preview proportion discrepancy was 0.007
percentage points. These three originals fit the preview without downsampling.
Only ten of eleven people had nonzero displacement. The small BQ23 face
behind sunglasses was present in the recipe but received zero geometry.
JC21 completed original and low, then stopped during normal export.
These results predate the two surface changes below.

```sh
python -m tests.portrait_entry_probe MANIFEST OUTPUT do05 --split dev --portrait-only --subject adaptive --all-people --manual --rpc normal
```

### Keep clipped reflections above the surrounding skin

Version 3 with precision skin edits now rolls off the combined Lab change
on darkened, bright, near-neutral skin before local makeup and final tone.
This avoids a grey spot when evenness and shine stack. The shoulder stays
active at zero shine when evenness is enabled so turning up the shine
control does not brighten the reflection at low strengths. No reconstruction
of detail lost to clipping is implied. Versions 1 and 2 retain their paths.

On the AM21 full-size 2448 × 3264 surface-only PNG, the fixed 280 × 152
nose crop had 3,411 source pixels with L* ≥ 96 and chroma < 12. Their
median L* was 98.83 on input, 89.45 previously and 96.02 with the fix.
Median L* from the inner core to the adjacent outer rim now decreases
from 96.97 to 91.55. The crop's L* < 80 pixels were unchanged from the
previous export. This is an isolated surface comparison, not a new blind
score. Six of seven scheduled full-size files completed before closeout.
The highlight, skin quality, skin frequency, portrait finish and selected
reflection regression tests passed (51 tests).

### Preserve local patterns during spot repair

For v3 faces with freckle protection enabled, count nearby distinct
compact marks once each. Reduce repair of weak repeated candidates after
selecting colour donors. Retained marks cannot become new donors for
adjacent corrections. Isolated and locally prominent marks retain priority.
The existing freckle control remains continuous and zero bypasses this step.

Replayed 19 development inputs captured at the repair stage from native
renders. On AQ04 the low-amplitude skin band retained 95.3% of source
magnitude (85.9% previously). On AQ08 the five strongest red sample sites
retained the previous mean correction to three decimals. These are
intermediate measurements. The corresponding fresh full-export run was
stopped at closeout before its first completed case. The four focused
pattern checks passed. The two new test files passed together on the
combined tree (9 tests).

```sh
python -m pytest -q tests/test_portrait_highlights.py tests/test_portrait_pigment.py
```

### Private Beta 1 handoff and recovery

Work stopped on request, without a new test round. The last code tree is
`94179b115e83bdc5566969bc87029a9174a76ec4`. This closing documentation
commit changes no product files. The branch starts at
`b899d9abd5ae024f27b568a0deecf615eace9135`. The pre-surface product
checkpoint is `d41c95841e89417f3d54b986e737b7d062260ef7`.
For inspection use a separate worktree at the desired SHA. Do not reset
the integration branch. To isolate the last fixes, the highlight change
is `e0c14c6a4f4d9757ae8f76e9fea6e72e356e594d` and the pattern fix is
`94179b115e83bdc5566969bc87029a9174a76ec4`.

At closeout the earlier 7d49972 development run had exported 121 of 150
full-resolution originals and 118 had visual notes. The 40 author-separated
blind originals remain sealed. No claim of full blind acceptance or of
a complete integrated desktop rerun. Existing review books refer to
57223c6 and 7d49972. The private sources and comparison assets are
excluded from Git. The original user-reported pink-hair file was not
available. AM21 is an independent substitute.

Known gaps include missed profiles and heavy occlusions, no movement on
the small sunglasses face in BQ23, occasional over-even skin or stronger
liner on already polished portraits, and residual background motion near
hair or beard boundaries (GA14, GA27). No validation on Windows or GPU.
Two thumbnail callback tests also failed on the original baseline.
If work resumes, use the private manifests and only complete entries
with result.json. Keep the original run and version separate from the
final code tree. First unfinished checks are the combined surface export,
JC21 from normal onwards and the remaining native reviews. No blind
originals should be used for tuning.
