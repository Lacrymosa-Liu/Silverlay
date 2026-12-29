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
