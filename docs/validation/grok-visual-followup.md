# Portrait visual QA follow-up (2026-12-28)

Internal benchmark: 12 original photographs (six women/six men), six equal
reference treatments per image, 72 manually verified reference previews.
Reference previews and third-party comparison photographs are **not** included
in the repository. The visual target is clear portrait treatment, realistic
local texture, independently adjustable shape and illumination, and an
independent film look.

## Implemented and measured

- Refine masculine fresh/business light correction, lifting dark studio portraits
  more when the face and highlight measurements allow it; reduce excessive warm
  skin chroma in bright outdoor feminine polished treatment. Nine real-image
  renders completed. The two previously approved normal-light female renders
  remained pixel-identical after decoding.
- Crown part: an isolated warm scalp ridge with hair on both sides can now be
  detected even when bangs hide the forehead continuation. On the specific
  A4 Wikimedia test ("佐藤里帆.jpg"), previous part filling left the image
  unchanged. The fixed detector located and filled the crown at 1500 px and
  original 3456×5184 resolution; ~0.068% of full-resolution pixels changed
  (>0.007 max display-RGB difference), concentrated in the part.
- Manual smoothing: when no strong explicit guard is active, do not treat
  high-confidence semantic hair inside a landmark face oval as skin. Brush-edited
  masks and legacy version 1 are unchanged. The same A5 test image
  ("Harajuku Fashion Street Snap (November 11, 2017) (46370503774).jpg"),
  at strength 100 and 1500 px, previously modified 62.2% of pixels in the
  high-confidence hair/face-mask overlap; now 0% (>0.007 difference).
  The selected skin area still changed 35.1%. A1 also passed: 19.0% → 0%
  hair overlap changes, while skin changes remained ~25.7%.
- A4's original part remains distinct from a hairline adjustment: bangs obscure
  the actual frontal root. A2 has a broad styled lock crossing the cheek/eye,
  not merely a narrow isolated fibre. The existing local fine-strand cleanup
  does not remove the lock; this requires separately guided larger-area repair.
  Exterior flyaway coverage and dense-group face detection remain incomplete.
  Do not market these as solved.

## Verification

397 selected tests passed, 6 subtests passed; one batch subprocess test excluded
because `Connection closed` reproduced on both baseline and candidate in
this cloud environment. This is not a Windows release/install validation.
New synthetic tests cover crown-only scalp part and exact high-confidence fringe
exclusion. No third-party input photos are added to the branch.

## Masculine geometry and tone follow-up

The owner identified over-narrow male faces. Compared the same original three
portraits with the six reference editor previews and aligned the images by
eye centers for inspection (similarity transform only). The earlier artistic
profile inherited eye spacing and jaw taper from another style; these now use
explicit minimal masculine defaults, without preventing manual adjustment.
Lowered default eye makeup and lip tint, softened excess skin saturation,
and increased exposure on dark business portraits.

Estimated jaw width relative to eye distance (change from each editor's
own original, landmark measurements on JPEG previews, approximate):

| Sample | Reference simple portrait | Previous Silverlay | Revised Silverlay |
| --- | ---: | ---: | ---: |
| m06 | -0.52% | -2.96% | -0.14% |
| m12 | -0.18% | -4.10% | +0.02% |
| m13 | -1.08% | -2.47% | -0.35% |

The revised look still performs real visible skin and light adjustments.
Approximate cheek/forehead Lab samples (L*) for revised Silverlay / reference:
m06 87.3 / 88.3, m12 86.1 / 86.8, m13 78.2 / 81.5. Do not claim pixel
parity with the reference application. Nine real image renders complete;
38 relevant regression tests passed, including a new masculine-default test.
The two previously approved female photos remain unchanged.

## Cross-image validation and confidence fallback

The fixed recipe was evaluated using 12 photos from the same reference matrix,
six independent directions (texture, soft, natural, simple portrait, Pro 400H,
Portra 400), **72 actual Silverlay exported renders**. Two real pre-existing
response tables were copied from the user's installed Silverlay and independently
matched the repository manifest SHA-256. A QA-only harness used those two
tables (not a full packaged installation); the production film decoder and
table checks remained unchanged. The fogged/obscured photo was not detected
as a face; only global adjustments were rendered where appropriate.

An additional 15 photos, not used to fit the earlier masculine adjustments,
were tested with automatic routing and manually chosen style, 14/15 with a face
detected, 17 detected faces, 12 decisive presentation suggestions (8 feminine,
4 masculine), 5 neutral fallbacks. One neon profile was missed, explicitly
included as a failure. 28 actual headless exports completed. Includes
overcast/low-key, strongly colored light, backlight, small faces, varied
facial proportions, an older sitter, and three two-person samples.
The fallback was itself a real defect: on Grok A5, automatic routing returned
neutral yet applied a strongly tapered shape. Relative to the original image
coordinate system (not eye-distance normalisation), estimated jaw width went
from -4.04% in old automatic processing to -0.61% in revised neutral automatic
processing; explicitly selected masculine direction -0.48%. These are estimates
from landmark detection, not exact geometric ground truth. No per-photo
exceptions were coded; any neutral route uses the same shape limits.
For m12 raw image-coordinate width estimates, jaw -7.54% to +0.03%, eye
distance -3.59% to +0.01%. Both measures are reported separately to avoid
confounding eye spacing with jaw movement.

The global light correction is now independent of the face-size veto for
local shaping (only if light correction is selected), using measured scene
and subject brightness. Darker faces receive extra lift while bright faces
retain highlight headroom. Natural masculine side light defaults to clear
rather than an explicitly stylized high-contrast recipe. The approved
reference photos 01 and 02 and ordinary-light 03/07/08 remained byte-identical
after decoding in the same v4/v5 matrix render settings. 83 relevant tests
passed; prior baseline subprocess exception excluded as before.
Grok independently handles stray hair, dye edges and detection gaps.

## Semantic face partition and adaptive fallback (Dec 28 evening)
A3 (strong pink creative makeup) exposed a spatial problem: the old oval
excluded valid forehead and far-cheek skin, and its texture layer included
small reflective eye decorations. Tone and texture now use separate masks.
High-confidence semantic face skin may extend the tone mask within a bounded
face-relative region; hair/accessory/clothing vetoes, feature holes and
face/neck separation remain protected. Fine texture is never extended by
this rule; local bright, isolated low-chroma eye decorations are protected.
Multi-face scenes avoid semantic expansion without per-face assignment;
explicit brush masks retain manual control. The source-adaptive finish
restrains stacked colour paint, smoothing and shaping on already-finished
creative makeup. The former neutral/general presets are no longer offered
or executed: legacy identifiers resolve to the adaptive preset, preserving
recipe loading only. No identity-specific exceptions.
Cloud CPU validation: 343 partition/related tests passed; 80 relevant
adaptive regression tests passed after the final alias changes (overlapping
suites, not additive). Holdout: 14 of 15 source photographs detected, each
rendered automatic and explicit treatments; one profile remains undetected.
A3 mask analysis: weighted tone support in high-confidence face regions
outside the previous oval increased from 2.76 to 37553.53 pixels; mean
texture support around detected eye decorations decreased from 0.399 to
0.0508. These are mask statistics, not ground-truth face segmentation scores.
Comparison images inspected privately; third-party test photos are not
committed. Physical Windows integration validation remains pending.

## Cross-photo validation and group ownership
Added independent person ownership based on distance to known neighbouring
mesh outlines, with a buffer that prevents expansion onto another face.
Incomplete neighbour lists stay conservative. A strongly oversized shared
semantic region disables broadening even when the detector reports only one
face. Separately, a single tiny mesh that covers less than 28% of a connected
semantic face component more than four times its size is rejected for
automatic local portrait/hair correction; global exposure remains available.
These are conservative contradiction gates, not a new face detector.

Tested 12 previously unseen portrait photos from Pexels (glasses, white beard,
bright eye shadow, stickers, closed eyes, face occlusion, side light, profile,
touching couple), plus 3 existing two-person photos and a fresh targeted
rerender of the 9 previously checked sample directions. Two-person masks
remained independent on all three group examples. Nine of the 12 new images
had a useful full-person automatic result; the touching couple had only one
face located and the new guard switched off mask expansion; a close cropped
half-face had no detection; one extreme side profile had an incorrect ear
mesh and the new analysis guard skipped local retouch. These three remain
detection cases, not claims of complete support. A3 and previous sample
direction rerenders remained consistent: between v7/v8 the nine targeted
8-bit output mean absolute channel changes ranged from 0 to 0.115.
234 focused guardrail, studio and natural-finish tests passed, including
multi-person ownership, ambiguous-region fallback and local-skip isolation.
Cloud CPU only, no test images in repository. Physical Windows testing pending.

## Source-quality finish and hair-aware automatic presets
The user asked for improvement beyond mask correctness, including complexion,
visible texture, natural relief and actual scalp-part/frizz/silk controls.
Added source-relative eye pigment measurement (upper lid compared with its
own cheek); the final natural finish now allocates existing controls around
captured lipstick, creative eyeshadow, rich colour and directional light
without stacking a second full makeup or global contrast increase. Strong
relative yellow/red defects get separate colour correction. Native pore
contrast is restored from the actual source fine band rather than reusing
the downscaled frequency pass; red chromatic anomalies, feature edges and
erased mask pixels are protected. Moderate compact red discoloration gets
a separate diffuse correction with a complete clean skin surround. No
generated texture or identity-specific cases.

Validated 17 portrait directions (including the previously approved images),
plus 7 new acne/freckle cases; examined actual renders. Makeup/lighting
changes are clearly visible on strong-colour and high-contrast samples;
additional spot repair is deliberately localized and often subtle. Actual
3000x4500 and 3000x5332 exports completed, with a controlled identical-recipe
native texture on/off pair. In the selected native cheek crops the standard
deviation of a fine luminance band increased about 22% and 23% respectively;
these are local contrast measurements, not an aesthetic score or fabricated
detail. No physical Windows performance claim.

Natural one-click and opted-in natural smart presets now call the actual
face-local scalp-part fill, face/background flyaway detection, lustre, silk
and internal strand controls. These remeasure each new portrait, skip
unsupported operations, leave dye/geometry as operator choices, and do not
stack legacy global hair lightening. Group recipes independently map known
people, skip unknown ownership. Existing saved fixed/dye settings outside
these eligible automatic controls remain fixed. Updated desktop range labels.
The modern hair sheen now emphasizes existing directional highlights and
subtly retains dark valleys, instead of a broad diffuse lift. Longer
two-sided tangent agreement selectively smooths frizz while preserving curl
edges; no background borrowing or generated hair.

Rendered 10 existing cases and 5/6 fresh hair cases (one windy portrait
missed face detection). Inspected black, pink, warm brown, blonde and
natural curly hair. Isolated part-fill at 60 on A4, Hannah and a previously
unseen straight-brown studio portrait changed 1056, 414 and 9059 pixels
respectively by >1/255; the studio portrait has a visibly reduced scalp
line. The new sheen is more restrained in bright hair and preserves curl
shape; stray improvements are modest pending the separate Grok detection/
cleanup changes. The Grok report was visually checked, but its remote branch
or PR was not available at this checkpoint, and no unverified code was
merged. No API credit used; test photos remain out of GitHub. 

Combined cloud CPU regression: 649 passed, 1 skipped, 6 subtests passed.
