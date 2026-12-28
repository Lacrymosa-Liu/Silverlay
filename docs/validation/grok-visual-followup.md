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
