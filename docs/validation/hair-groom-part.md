# Hair texture and scalp-part checks

## Private integration handoff

The final code for this round is `5c70dda6d359d220dc187118eaeb2bb9aa1def35`
on `codex/hair-groom-part`. The following commit adds these notes only.
The shared base was `b899d9abd5ae024f27b568a0deecf615eace9135`.
The frontend candidate remains at its separately selected snapshot.

* To resume, fetch the private topic branch and inspect the diff from the
  actual candidate snapshot. If it already contains
  `bbc84d4eeeb2ae461e05b84e4a67322c17f9842f`, the only later code change
  is the chroma repair above. A review worktree pinned to that earlier
  SHA reproduces panel H. To undo only the chroma repair on a branch
  that contains it, revert the code commit above. The earlier comparison
  baseline was `8729ae6`.
* At bbc84d4, the sunlit turn in textureC/005 retained .999 at both
  strengths. Its two thin crossings retained .139 and .100 at 100.
  The tight curl in textureC/006 retained .995 and the chestnut highlight
  in detail9/002 retained .941. Desktop and MCP export checks passed for
  textureC/005 at 100 and detail9/002 at 50 on Linux CPU.
* The last fix follows the same lock beyond the two near samples when
  a colour fringe extends past the brightness crest. It checks agreement
  across both pairs and nearby dye boundaries. Explicitly rounding
  squared tangent components before summation prevented a change of
  interpolation bin in the repeated 1.65-scale case.
* Eight focused tests passed on the final code. Repeating the affected
  50/100 case gave a maximum Lab midpoint discrepancy of 0.00000382.
  The check from `app` was `python -m pytest -q tests/test_hair_groom.py
  -k 'oblique_crest or crossing_cannot or groom_ignores or interrupted_locks_use'`.
  The larger suite and desktop export figures above predate this last fix.
* In the native detail9/003 lower loop, mean central a*b* distance
  from the interpolated flanks went from 4.62 in the source to 3.10 at
  bbc84d4 and 2.23 after this fix at 100. This is a local colour proxy.
  One of three brown-hair paths in panel 08 worsened from 1.87 to 1.96.
  The end of the backlit loop still shows a short bright remnant.
  At fit-to-screen size the benefit can be subtle. Heavily overlapping
  fibres can still lose texture. Very sparse, one-sided parts may receive
  no fill. Windows and GPU export remain unverified. No release was made.

## Replay

Run from `app` with the [Linux check environment](../BUILD.md), compiled CPU pixels
and the bundled models. The script accepts local files only. Use a new private
folder for every run, outside the checkout.

```sh
QINGYING_GPU=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m tests.hair_groom_matrix \
    --edge 1280 --out ../../hair-review /path/to/photos/*.jpg
```

Use `--edge 0` for native resolution and e.g. `--looks groom,part,strong` to limit
the PNGs. Keep the same source bytes, model inputs and render size for each
pair. The tool reads the full file, detects the primary person in the same
way as MCP, protects the other detected faces and renders display sRGB through
`engine.render`. Inspect the full frames and the same 100% crop in both runs.
Match by source SHA-256. RGB hashes refer to decoded 8-bit pixels. The
subpixel statistics come from the float render. No additional grading or
face, shape, dye, or external flyaway settings are requested.

* **Silk** isolates smoothing at 100. **Groom** adds internal strand cleanup
  at 100. **Part** and **lustre** isolate those controls at 85 and 76.
* **Medium** uses silk 58, strands 48, lustre 56 and part 58.
  **Strong** uses 90, 85, 76 and 82. These are explicit controls, separate
  from a content-adaptive automatic recipe.
* Measure inside the same source hair matte after 5×5 erosion, opacity above
  90%. Fine contrast is the standard deviation of L* minus its Gaussian
  average at σ 0.98 px. For bundles use the difference of Gaussian averages
  at σ max(1.4, 1.5s) and max(4, 6.5s), where s is the renderer's face scale.
  Divide by the original in each photo before averaging. Grain, artefacts
  and oversharpening can all raise these ratios. They need visual inspection.

## Baseline b899d9a

Python 3.12.14, OpenCV 4.12.0, NumPy 2.2.6, Linux CPU. A local Debian
libgles2 1.7.0-1+b2 runtime was needed for MediaPipe. The existing studio,
part and lustre tests passed (52). At up to 1280 px on the long edge, all
18 development photographs below had a measured hair interior.

| Control | Fine contrast retained | Bundle contrast retained |
| --- | ---: | ---: |
| Silk | 58.4% | 94.4% |
| Groom | 56.9% | 93.5% |
| Medium | 65.8% | 99.8% |
| Strong | 58.4% | 100.4% |

In the short outdoor cut the stubble and fine tips softened into thick
clumps. The loose dark curls lost their surface texture even at medium.
The red bob retained the wide light band. A separate highlighted short
cut and a curl highlight triggered part fill. These are selected observations.
An independent set was reserved before implementation.

## Development sources

The 12 [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)
validation JPEGs are the CVDF renditions under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
The remaining six are original NASA Image Library files for
[internal evaluation](https://www.nasa.gov/nasa-brand-center/images-and-media/).
These are existing, potentially graded or retouched photographs. No RAW
assumption, endorsement, permission for advertising, or licence to the
photographs under the project's GPL is implied. Images, masks, landmarks
and photo-specific projects are excluded from Git.

The [source ledger](hair-groom-sources.csv) identifies case order, photo
credit, original page, permission terms and SHA-256 of the tested files.
For CVDF use the listed split and image ID. Commons IDs are page IDs.
Groups overlap where the same source was used in several comparisons.
`dev18` is the initial matrix, `dev29` and `extra11` are additional colour,
style and lighting checks, `part24` concentrates on visible parts and
potential false positives, and `native4` repeats four at original size.
The source links and licences identify inputs for local evaluation.
No test photos are bundled or intended as promotional examples.

## Interior grooming pass

The first experiment boosted too much of the fine band. The pre-existing
parallel-strand check caught a mean error of 0.459 L* at a limit of 0.25.
Separate the wider lock band from the fibre residual and condition directional
reconstruction on neighbouring detail. The narrow steps stop growing before
the bundle radius does, since sensor-scale detail remains visible in an export.
Smooth the signed lock relief in both directions around local exposure.
A second failure case was weak short hair developing streaks in grain. The
noise and curvature tests measure recovery against known clean fibres and
independent noise, so sharpening or returning the input cannot pass alone.

The same 18 photographs and controls, with the original part detector, gave
the following per-photo means after rendering through the engine.

| Control | Fine contrast retained | Bundle contrast retained | Mean L* change |
| --- | ---: | ---: | ---: |
| Silk | 87.2% | 113.6% | −0.107 |
| Groom | 84.4% | 112.9% | −0.136 |
| Medium | 89.4% | 111.5% | +0.200 |
| Strong | 85.4% | 117.6% | +0.274 |

The original, isolated lustre and isolated part renders matched the baseline
RGB8 hashes in all 18 cases. The new groom result retained 82.0–87.5% of
fine contrast. Finer waves are visible across the short outdoor cut and the
front of the NASA curls. Strong still looks more styled than medium on coarse
short hair. The isolated groom change is subtle in deep shadow or when the
head occupies only a small part of the frame. The exterior contour and
individual background flyaways are outside this pass.

The groom, studio, lustre ribbons, part and alpha gate suites passed (75).
The new cases cover curved short fibres, projected noise, signed relief,
matte exclusions, flat-colour neutrality, continuous slider onset, arbitrary
tangent direction and the full renderer's tile joins.


On the four full-size frames the groom control retained 82.3% fine
contrast (58.6% baseline) and 114.3% bundle contrast (91.7% baseline).
Lustre alone still matched all four RGB8 hashes. The mean warmed CPU
time of the isolated dual control rose from 1.51 s to 2.00 s in these
runs. Measured times are local observations under shared CPU load.

## Rejecting bright locks

Inspect the tilt-corrected part crop in addition to the finished frame.
A plausible skin colour on the centre line can still follow a bright
filament. Compare fine gradient directions with the local tangent of
the candidate, including rows skipped by the path search. On `part24`,
the initial direction guard alone changed 9 of 24 results, all to a
skip. Examples include a warm swept highlight (001), the upper hair of
a short cut (003), a curl glint (010), one bright strand (014), and an
isolated patch on diffuse thinning (019). The erroneous crown patch
on 006 disappeared too, though the real off-centre part still needs
recovery. The remaining nine eligible images were unchanged. These
are selected development observations. No general accuracy claim.

The three new direction and gap checks plus 21 existing part tests
passed. The earlier detector accepted the synthetic warm reflection
and grain examples, as well as the real split fixture.

## Finding the exposed root beside a brighter lock

When the first track fails validation, a second search conditions the
ridge on the local forehead hue and exposure. An eligible replacement
must still have a connected root, a brighter core than the two hair
masses and usable fibre directions. A tiny detached terminal track can
be discarded before the remaining endpoint is tested. The field stays
inside the photographed hair and never moves the face boundary.

On the same 24 cases at part strength 85, 14 were eligible. Four
previous misses were recovered (011, 020–022), three transferred at
different locations or lengths (004, 006, 013), and eight old transfers
were skipped. The other seven previous positives were unchanged.
For 006 the transfer moved off the highlight to the real side part.
011 is the central brown part. 021 is an amber-lit side part beside a
broad reflection. 023 has almost black neighbouring pixels and headwear,
and remains a miss. Eligibility records where an edit ran, not whether
it is aesthetically correct.

Part and studio suites passed (53), including mirrored competing ridges,
a cool reflection and incompatible warm dye. Stress checks on already
aligned patches included a horizontal flip, JPEG qualities 88/93/96,
resizing, blur, ±11% RGB, and vertical offsets of 5 px. These isolate
the path logic from face detection. The amber-lit side part was still
declined on some variants. The native 011 and 013 crops looked too dense
at 85, motivating separate control of the centre and shoulders.

## Variable-width transfer

The fill now follows the locally measured width on a smoothed track.
Each shoulder favours that side's current native donor. A narrower
recess preserves the irregular central roots. In the full-size 011
crop this retained the bright fine roots inside a denser brown part.
013 retained a faint centre instead of becoming a dark patch.

To replay all four independent fill positions use `--looks part35,part65,part,part100`
on `part24`. In each of the 14 eligible shots we held the area fixed
to pixels darkened by more than one code at 100. Average the decrease
in sRGB luma (0.299 R + 0.587 G + 0.114 B) over that area, then across
shots, using the saved 8-bit PNGs. At 35, 65, 85 and 100 the decreases
were 6.20, 11.52, 15.06 and 17.72 codes. The largest individual reversal
between adjacent settings was 0.30 code after quantisation. The other
10 shots matched the original at all four strengths. Float monotonicity,
current-image donors and alpha/forehead protection are tested separately.

The part, part-flow, grooming, studio, lustre ribbons and alpha gate
tests passed (83). The new transfer test checks the recessed centre,
opposite donor preferences and bounded summed opacity.

## Large images

For each 416-row strip, skip gaps between locks wider than the combined
filter margins. Keep the active region and the context needed by all nested
filters. Approximate only wide grooming surrounds (σ ≥ 6 px) with three
variance-matched box filters. The isolated ribbon shader, its sampling
radius, and the dye-only path keep their original calculations.

In one warmed Linux CPU run on `native4`, mean render time for groom was
1.51 s on b899d9a, 2.00 s with curved tracing at 2ea2b90 and 1.27 s after
this optimisation. This is a local observation with four inputs. Mean
fine contrast before and after the optimisation was 82.3%, and bundle
contrast went from 114.3% to 114.4%. All four original and isolated
lustre RGB8 hashes matched b899d9a. On a separate 24 MP long-hair frame,
the total groom tile area including overlap fell from 31.14 to 16.70 MP.
The largest change there from optimising groom was 0.71 of an 8-bit
code before quantisation. Inspect the fine edge on both sides of the
face when repeating this comparison.

The 43 grooming, studio and lustre cases passed, including separated
left and right locks, full-frame versus tiled rendering, alpha protection
and simultaneous lustre and grooming.

## Solo silk and real entry points

At 8729ae6, run `--edge 0 --looks silk50,silk`. The implicit original and
these two renders use 0, 50 and 100 for silk with every other edit off.
Two private comparison sheets use the full frame with a 448 × 225 px
native detail below each panel. Matching crop origins (x, y) follow.

| Case | Origin | Detail |
| --- | --- | --- |
| dev18/006 | 194, 62 | Black hair in warm light |
| dev18/002 | 347, 25 | Backlit short hair, fine crossings still visible |
| native4/002 | 1092, 262 | Loose curls |
| dev18/005 | 111, 112 | Red fringe with existing broad specular band |
| dev18/010 | 0, 119 | Shadowed tight curls, little full-frame difference |
| dev18/001 | 221, 0 | Short hair in daylight |
| dev29/007 | 2620, 2558 | Straight dark hair with little contrast |
| native4/003 | 2275, 2430 | Loose locks, remaining crossings |

For a real single-person Qt and stdio round trip, with pytest available,
run once per file from `app`. The output must be private and new. The
check isolates the catalogue and uses the normal local CPU path.

```sh
QT_QPA_PLATFORM=offscreen python -m tests.hair_groom_entry /path/to/photo.jpg \
    --look strong --out ../../private-groom-entry
```

The check imports and detects the source, opens the hair tabs, types the
available settings into the numeric controls, undoes and redoes, saves and
reopens the edit, operates the PNG export panel and compares the desktop
canvas with MCP through an independent `mcp_main.py` subprocess. The file
chooser is substituted. The editor, workers and export panel are real.
A separate MCP recipe and the Qt recipe must both reload. Preview is sRGB
with maximum edge 1800 px. Export is sRGB PNG8 at native dimensions.

| Case | Strength | Part available | Export size |
| --- | --- | --- | --- |
| dev18/001 | Strong | No | 1024 × 770 |
| dev18/005 | Medium | No | 683 × 1024 |
| native4/001 | Strong | Yes | 1832 × 2038 |
| native4/002 | Strong | No | 2060 × 2668 |
| native4/003 | Medium | Yes | 3254 × 4556 |

All five matched exactly in decoded RGB8 for original preview, edited preview,
desktop recipe reopened in MCP and full-size export. Source SHA-256 stayed
fixed. This does not exercise Windows, GPU or monitor colour management.

For unattended matrix runs, `--record-rejections` records invalid inputs by
source digest and error, preserving the case index. Colour import policy stays
intact. Detection and rendering errors still fail the run.

## Structure review after 8729ae6

The first solo-silk sheets failed visual review. In 01 and 07, changes
to dark straight hair largely vanished at whole-picture scale. In 08,
the underlying fibres took on a uniform appearance on the strong
setting, yet two thin horizontal arcs survived. Extending the contrast
gain in shadows without addressing crossings also failed. One such
experiment shifted a neutral test patch by 0.200 L* (limit 0.15).
The first implementation remains available as a comparison revision.

Review references include the dark waves and separate light and shadow
shapes in [this photographic comparison](https://www.behance.net/gallery/74393277/Hair-retouching-before-and-after),
and the treatment of individual strands in [this professional workflow](https://phlearn.com/tutorial/master-retouching-hair/).
We consulted [HairStep](https://openaccess.thecvf.com/content/CVPR2023/papers/Zheng_HairStep_Transfer_Synthetic_to_Real_Using_Strand_and_Depth_Maps_CVPR_2023_paper.pdf),
[Structure-Aware Hair Capture](https://gfx.cs.princeton.edu/pubs/Luo_2013_SHC/)
and [Single-View Hair Modeling](https://research.lvdi.wang/publications/imagehair/2012_imagehair.pdf)
for reasoning about crossings, confidence and continuity. No training set,
code, model or images from these references are needed or bundled.

[Line marks](hair-groom-lines.tsv) describe 15 small areas in the eight
development photos above. They are strictly for review. **Reduce** labels
seven isolated crossing fibres, **retain** describes six naturally occurring
features, and **check** marks two ambiguous paths requiring visual review.
Reproduce them using the output of the native solo-silk run.

```sh
python -m tests.hair_groom_lines ../../private-native-matrix
```

The tool refines each polyline once on the original with a narrow search
(±6 px). At the same points before and after, measure L* relative to the
mean 2.8 px away on both normals. Where original contrast exceeds 0.45 L*,
average absolute contrast ratios capped at 1.5. A reversed line also has
contrast, so inspect for both dark seams and original bright fibres.
For 8729ae6, at 50 and 100, the two horizontal arcs in 08 retained
91.8% / 87.0% and 85.1% / 72.5%. The five other reduction targets retained
69.8–104.2% at 100. The six retention targets ranged from 85.0–109.1%.
These are hand-selected local diagnostics. Smoothness at normal viewing
size, adjacent texture quality and preservation of the whole light band
need separate review.

### Reconstructing crossings in the photographed fibre field

The second approach pools double-angle votes across the lock and consults
the surrounding cells when the centre disagrees. Both ends of a fine
interruption must predict a correction of the same sign. A transverse run
then has to support it on both sides. The original ends supply lightness
at the crossing. The short-range correction uses a separate, locally
calibrated estimate on integer sensor rows or columns. For the wider
modelling pass, compare the two curving ends of the lock and check
the normals before changing an existing crest or valley.

In the first native run of this approach, with silk alone, the two 08
arcs retained 48.9% / 21.0% and 59.2% / 32.0% at 50 / 100. The three
07 crossings retained 15.9–29.5% at 100 and the two 04 crossings
36.7–42.4%. The six retention paths measured 83.5–107.1%. On the same
eight full frames the long locks had clearer boundaries in 07 and 08.
The 08 diagonal was still visible, with less uniform fine texture along
the vertical locks than at 8729ae6. The small black bob in 01 and
underexposed short curls in 05 still changed very little at normal size.
02 retained visible loose tips. The sky outside this mask is intentionally
left alone. A synthetic high-contrast crossing also confuses the field at
small working scales. This is an intermediate comparison, not a sign-off.

### Bounding individual votes at preview scale

The preview failure came from a high-gradient line winning most cells
despite the centre exclusion. Bounding gradient energy before pooling
restored the two ends. A coverage minimum now rejects donors across gaps
in the matte. Use the repaired lightness for the nearer crest only, so
the repair leaves less of a halo while the distant reference stays tied
to the original exposure. On the synthetic bent lock at scale 1 and
angle −0.77 rad, mean absolute error along the injected dark line fell
from 108% to 22% of its magnitude. The 98th percentile of changes 4–20
pixels to the side fell from 1.99 to 0.98 L*. Both measurements compare
against processing the same clean lock. The check also covers naturally
aligned fibres and illumination across the lock at the same angle.

Native retest on the same files and masks (silk alone, percent of contrast
remaining, rounded to one decimal).

| Path | 8729ae6 at 100 | New at 50 | New at 100 |
| --- | ---: | ---: | ---: |
| 04 left and right | 85.8 / 69.8 | 54.7 / 65.7 | 37.1 / 41.5 |
| 07 upper, middle and lower | 75.1 / 90.1 / 104.2 | 54.6 / 57.0 / 53.4 | 15.7 / 17.4 / 10.7 |
| 08 right and left | 87.0 / 72.5 | 48.5 / 57.8 | 21.1 / 28.6 |
| 08 ambiguous diagonal | 103.6 | 97.1 | 94.4 |
| Six protected paths, range | 85.0–109.1 | 93.3–104.9 | 85.3–106.6 |

At 100 the mean shift in the eight hair interiors was −0.047 L*. On the
native crops the light fringe of 04 and the short tips in 06 now retain
fine grain. The dark curls in 05 still have very little visible change.
The diagonal in 08 crosses several natural waves and is not suppressed.
All 284 hair checks passed on Linux CPU.

## First independent run and multi-person follow-up

Two groups in the source ledger were held out until the 9b71851 render.
No source ID, link, author string (case-folded, trimmed), or file digest
overlapped the original development groups. This does not establish person
identity. A further 36 files were reserved separately. Once inspected these
first two groups are regression inputs.

* **blind56** uses the Open Images test split. Six files had no detected
  face and six no measurable interior. File 048 is a gray JPEG with an
  inconsistent RGB profile. Use `--record-rejections` to preserve the
  import failure in sequence. Of 43 measured inputs, 006, 008, 018, 025,
  046, 051 and 052 were illustrative, wig/composite or reproduced subjects
  on visual review. Count them separately from the 36 photographic checks.
  The latter include occlusions, groups and subjects with very little hair.
  The baseline marked light hair in 012 and a glint to the left of a real
  side part in 021. Both actual fill footprints were avoided at 9b71851.
  The real off-centre part remained undetected.
* **nativeblind** adds 18 different Commons files, including long dark hair,
  daylight, stage light, head turns and dyed hair. All 18 had a measurable
  hair interior. Use `--edge 1280` for the two groups and `--edge 0` for
  **challenge8**, a native repeat of eight cases selected after inspection.
  Use `--looks silk50,silk` to isolate the new path. For the 8729ae6
  comparison, 15b111c adds the benchmark harness with identical production
  code. On all 67 face detections in the two groups the original and
  lustre-only RGB hashes matched b899d9a exactly.

| Silk at 100 | 8729ae6 fine / lock | 9b71851 fine / lock | 9b71851 mean ΔL* |
| --- | ---: | ---: | ---: |
| blind56 photographic subset, 36 | 87.6% / 113.6% | 89.8% / 118.5% | −0.017 |
| nativeblind previews, 18 | 86.4% / 116.8% | 86.6% / 125.7% | −0.096 |
| challenge8 native, 8 | 84.3% / 118.2% | 86.8% / 130.8% | −0.021 |

In 006 and 014 of nativeblind the wave edges and dark long locks read more
clearly at normal size. In 004 the backlit hair retained more grain at
native size, with some diagonal strands still visible. The short cut in
018 kept more of its sharp ends. In 007 the deeper shadows made individual
locks more prominent, sometimes too strongly. In distant or very short
hair, including 016 and 017, the difference at full composition was small.
The extra geometric checks cost time. On challenge8, average warm silk
render times were 0.54 and 0.96 seconds respectively in shared CPU runs.
These are observations of this machine, not a performance guarantee.

### Hair assigned to the wrong person

Blind56 011 and 026 included undetected secondary heads. In a separate
12-file run, **ownercheck**, compare 9b71851 with the detached-head guard.
Run at 1280 with `--looks silk,groom,lustre,medium,strong`. The guard
only changes the support for silk and internal strand cleanup. The other
controls can still affect the second person. A large disconnected region
must be away from the anchored hair and offset from the face. Keep lower
sections interrupted by clothing or the person's cheek.

Count RGB8 pixels with any nonzero difference from the same run's original
in the following normalized rectangles. Multiply x by width, y by height,
truncate each bound and omit the upper endpoints. The counts below are
for isolated silk at 100.

| Case | (left, top, right, bottom) | Before | With guard |
| --- | --- | ---: | ---: |
| 001 | (0.72, 0.36, 0.96, 0.79) | 64686 | 0 |
| 002 | (0.73, 0.08, 0.97, 0.27) | 14640 | 0 |
| 003 | (0.68, 0.19, 0.98, 0.48) | 68512 | 0 |
| 004 | (0.78, 0.43, 0.89, 0.71) | 7869 | 0 |

Inspection of the difference masks confirmed continued edits to the
selected hair in all four. All five render settings of the remaining
eight cases and all 12 isolated lustre outputs matched pixel for pixel.
This cannot resolve touching heads within one connected component.

### Input changes and sparse hair

Pass the 24 local files in **part24** order, as listed in the source manifest.

```sh
QINGYING_GPU=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m tests.hair_part_variants \
    --out ../../part-variants /path/to/ordered/photos/*
```

The script loads each original independently. From a 1280 px preview it also
writes and reopens temporary JPEGs at quality 88 and 96, a horizontal flip,
and PNGs with 0.89× and 1.11× clipped sRGB values. These are display changes,
not camera exposures. It repeats face detection, isolates fill at 85, undoes
the flip for comparison, and records the centroid weighted by maximum RGB
change above one code. Check the saved before/after crops. A rejected path
must leave the entire float render unchanged.

Relative to b2fb420, the number of accepted paths was 79 → 80 out of 144.
The small net change hides two important differences.

* **011** kept its real part under both JPEG encodes, the mirror, and both
  gain changes. Previously quality 88, the mirror and the brighter frame
  triggered the reflection veto. The broad warm gradient extends smoothly
  into the forehead. Look for silver filaments above this gradient.
* **016** had two spurious fills inside braids under JPEG compression
  (488 and 481 pixels). Both now reject. Long gaps in the primary path
  require stronger evidence of diverging locks. A path found from the
  forehead must be supported by the connected section near the roots.

All 24 original images kept their results. **007** at 0.89× changed from
1068 to 1055 pixels. Amber side lighting in **021** and the dark accessory
in **023** still caused intermittent misses. For the separate six **thin**
cases at 1280, wide areas of receding hair and exposed forehead all stayed
unchanged at fill 85. This checks that sparse hair does not trigger a broad
clone. It does not demonstrate restoration of a receded hairline.

### Shallow crossings in long hair

Use the same eight native solo silk files and frozen line marks as the
9b71851 run. The short predictor sees both donors inside a shallow diagonal.
Measure a local extremum sustained along the fine strand and compare the
two enclosing lock orientations across it. Where they agree, pool their
axial projections across the occlusion and follow the covered fibre past
both shoulders. Interpolate the original colour as well as luminance.
Colour agreement between the two donors limits changes near a dye edge.

| Source line | 9b71851 at 50 / 100 | With extended donors at 50 / 100 |
| --- | ---: | ---: |
| Brown diagonal, 147 samples | 97.1% / 94.4% | 50.4% / 8.9% |
| Brown right arc, 198 | 48.5% / 21.1% | 48.4% / 20.8% |
| Brown left arc, 158 | 57.8% / 28.6% | 58.5% / 30.7% |
| Short loose arc, 65 | 82.1% / 65.5% | 76.4% / 54.5% |

The original diagonal was marked for review because it diverges less
than the horizontal crossings. At 100 its lower end still has a faint
trace. The three dark crossings retained 10.5–17.5% of their luminance
contrast, similar to before. Their residual reddish traces receded on
visual inspection. The six protected lines retained 84.6–105.5%. The
bright diagonal in challenge8 004 running into the backlit lock is still
largely untouched. In some already straight, glossy hair the earlier
lock shaping can still amplify unevenness. This step addresses crossings
only. It does not resolve that broader problem.

The hair suite passed 296 tests. Four rotated, slightly curved, coloured
fixtures check both sides of the occlusion at 0.68–3.1 face scale, including
the half-dose and a bound on neighbouring luminance echoes. Another test
checks a supported colour stripe and protects the donors across a mask gap.

### Negative controls for straight hair and original illumination

Use the **protected** files in manifest order. Eight files extend the set.
Four repeat earlier tests. This is a development set, including dark straight
hair at several angles, coloured stage and daylight reflections, grey
streaks, warm brown and very low contrast hair. The salon comparison in
008 is a rear view with no detectable face. Record the rejection separately.
006 is an MPO that the editor could not load directly. The manifest hash
is for frame zero, EXIF transposed, converted to RGB and saved as PNG with
its ICC profile by Pillow. Do not count either failure as an unchanged edit.

From app/, supply ordered licensed files outside the checkout.

```sh
python -m tests.hair_groom_matrix --edge 0 --record-rejections --looks silk50,silk \
    --out ../../protect-native /path/to/ordered/photos/*
python -m tests.hair_groom_locks ../../protect-native
```

Use the same two commands with the eight earlier solo files and challenge8.
The 22 marked rectangles in hair-groom-locks.tsv use post-import original
coordinates (x, y, width, height). An additional local TSV can include a
source_sha256 column to match a different set by file hash. All measurements
compare the exact same pixels to their own zero setting. The original image
alone determines gradient axes, supported positions and strong edges.

* **fibre** and **along** are RMS ratios of signed derivatives of the L*
  detail above a 1.25 px Gaussian base. Project across and along the source
  fibres respectively. The paired cosine correlations catch a phase shift
  even if the total energy is unchanged.
* **edge** measures the strongest 15% of the original cross-lock gradients
  at sigma 2 px. **bright_links** is Dice overlap of horizontal and vertical
  bright neighbour pairs at sigma 5 px with the original 75th percentile
  as a fixed threshold. It measures spatial changes to bright areas,
  including diffuse light. It cannot identify specular material by itself.
* **dL** and **abs_dL** are mean signed and absolute changes on each crop.
  Missing or flat data return NA. A perfect identity has no grooming benefit.
  Review the actual full frames, 1:1 crops and transverse marks separately.

Medians over the same 11 detected protected portraits at original size:

| Silk | Fibre / correlation | Along / correlation | Edge | Bright links | Mean absolute ΔL* |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8729ae6 at 50 | .943 / .987 | .760 / .974 | 1.081 | .982 | .489 |
| 8729ae6 at 100 | .905 / .944 | .573 / .827 | 1.167 | .960 | .994 |
| 9ff7d49 at 50 | .964 / .987 | .827 / .963 | 1.108 | .939 | .810 |
| 9ff7d49 at 100 | .941 / .947 | .701 / .862 | 1.238 | .893 | 1.633 |

In 9ff7d49, the bright lines in 001 and 010 became too even, 005 lost
fine grain and 009 showed excess edge contrast. The isolated crossing
gains above do not justify those changes to already aligned hair.

### Protecting coherent hair in a broad reflection

Use a second orientation vote on sensor-scale texture. A bright band can
otherwise dominate a large lock in a high-resolution export. Gate the
correction by sustained signed support or a local change of axis. Measure
direction disagreement *before* pooling, so a coherent rotation of a curl
does not look like random texture. Replace the previous contrast gain
with a comparison of the two ends of an interrupted lock. Measure each
relative to its own two neighbours, keeping changes in illumination
common to adjacent locks.

| Protected, 11 native | Fibre / correlation | Along / correlation | Edge | Bright links | Mean absolute ΔL* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Silk 50 | .980 / .996 | .930 / .990 | .993 | .998 | .059 |
| Silk 100 | .964 / .984 | .882 / .963 | .987 | .996 | .128 |

The fine irregularities in 004, 005, 010 and 011 stayed visible. The
highlights in 002 were still distorted in the original. Neither import
nor detection was changed. On the eight solo photos at 100, the brown
diagonal retained 9.3%, its two arcs 22.0% and 36.2%, the three dark
crossings 12.4–21.8% and the six marked protected lines 89.8–101.7%.
The short loose arc retained 60.0%. The copper fringe lost less of its
natural grain, but the right crossing retained 57.0%. Improvement in
both short cuts and the curls at full composition remained subtle.
The eight original and eight isolated lustre pixel hashes matched 9ff7d49.

The earlier synthetic clean-lock test required an increase in contrast
even without a defect. It now bounds RMS and absolute error on both bright
and dark crests. Tests for direction sign and person separation use genuine
interruptions in their fixtures. Four additional scales check phase, edges
and light continuity on a curved, irregular specular band at 0/50/100.
The hair suite passed 304 tests on CPU.

### Wind, backlight and difficult crossings

Ten additional licensed photographs form **wind10**, a development set.
Use a 1320 px long edge and `--looks silk50,silk,lustre,part`. Cases 006
and 009 had no detected face. The other eight had identical unedited,
isolated lustre and isolated fill RGB hashes to b899d9a. None had an
accepted part. A separate native run of **wind_native5** uses the five
specified originals with the isolated silk and lock commands above.

* On bdd4cdf, the dark chestnut arc retained 66.0% and 44.6% at 50 and
  100. The diagonal retained 71.4% and 59.0%. The control strand in the
  same part of the frame retained 100.7% and 101.3%. At 100 there was
  still a visible central trace of the arc.
* The blonde lock in 002 stayed distinct. In the grainy shadow in 003
  the source had a weak direction estimate and fine RMS fell to 74.7%.
  A loss of both natural detail and noise can lower that score. The soft
  black ends in 005 retained 98.5%. The bright rim in 004 had only about
  43% opaque hair coverage in the marked rectangle. Count it as a boundary
  failure, separately from retention. Avoid editing the sunglasses.
* Four extra line checks in **challenge8** describe two failures at
  native size. At 100, the silver lower and upper crossings retained
  69.0% and 50.9%. In backlight the oblique strand turns towards an
  aligned lock. Its annotated convergence retained 95.2%, the upper arc
  90.7%. Follow the visible path through its turn on both edits. A line
  that disappears only through its middle can leave conspicuous stubs.

### Distinguishing grain from conflicting hairs

A sharp grain peak and two adjacent troughs can pass the crossing test.
Require a neighbourhood of resolved fibres before applying an interior
repair, including its chroma correction. Average the local confidences
without averaging their angles. A turn in a resolved curl should still
pass. The synthetic test uses unstructured noise over slowly varying
shadow at four preview and export scales. Keep the existing positive test
of embedded sensor noise on realigned, curving fibres.

Replayed **wind_native5** at source resolution with just silk at 0/50/100.
The marked shadow interior in 003 (9,726 measured pixels) had zero
measured change at both strengths, up from 74.7% fibre RMS at 100 on
bdd4cdf. The whole picture still had 669 pixels over one RGB code at
100. The reduction scores on both crossings and the retained strand in
001 matched bdd4cdf to three decimals. Viewed the same pixels in all five
portraits. The central trace on the arc and the backlit boundary miss
remain. All 308 hair tests passed.

### Native review of curls and bright wires

Added six credited CC photographs. These groups are development examples.
They include visible failure cases and are separate from the remaining
unseen evaluation photographs. To replay 76903c4, run the matrix once
per group in ledger order with `--record-rejections`.

* **hard12** uses `--edge 1360 --looks silk50,silk`. Compared all 11
  renderable portraits with 8729ae6. Fine curls in oblique sunlight and
  strongly lit monochrome hair should remain individually recognisable.
  Changes to the full frame are small. A large portion of the volume
  in the soft, frizzy silhouettes is outside the interior matte.
  003 is an orange and blue hairstyle viewed from behind. The original
  MPO is rejected at import. The manifest specifies its first image
  converted to PNG. This loaded but had no detected face. Both attempts
  are coverage misses.
* **curlnative** uses the same controls at `--edge 0`, followed by the
  line and lock commands. The 7700 × 5133 frame at 006 shows why an
  overall fine-detail measurement can be misleading. Two fine arcs cut
  through the lock. At 50/100, they kept 67.4/43.2% and 70.8/48.3% of
  their contrast. They remain especially visible at the lower end of
  the loop. Two source hairs following the lock kept 93.5/87.3% and
  100.7/100.9%. Inspect the upper turn for interruptions. On 003 the
  short pale diagonal over the part kept 70.7/40.7%. On the two tight
  curls in 001/002 the original edge strengths at 100 were 97.1/99.4%.
* **part8** uses `--edge 0 --looks part35,part65,part100`. Seven paths
  were accepted. 007 stayed byte-identical to the original at each
  setting. Inspect the skin visible between both sides in 001/002 and
  check the amber part of 003 separately after recompression as above.

### Single-control desktop replay

`hair_groom_entry` now accepts the individual matrix controls, e.g.
`--look silk50`, `--look silk` and `--look part65`. Supply a photo with the
control enabled. The driver checks all other desktop parameters against
their starting values, checks the remaining hair controls in the stdio
process, and leaves the relevant desktop panel selected in the screenshot.

With the 76903c4 engine, the 50 setting on **dev18/006**, 100 on
**dev18/002** and **challenge8/004**, and fill 65 on **part8/001** passed.
Checked the saved panels. The CPU Qt and MCP previews matched as did the
native PNG exports. These exercise the actual controls, undo/redo, recipe
save and reopen. Render consistency alone does not certify appearance.

### Following individual crossings through a turn

Replayed **challenge8** and **curlnative** at original dimensions with
`--looks silk50,silk`. The new path vote follows signed subpixel crests,
checks the two surrounding tangents, and stops at incompatible turns.
The replacement samples still come from this lock on the same image.
The longer reach is limited by distance to holes in the matte.

| Marked strand | Earlier 100 | Path vote 50 | Path vote 100 |
| --- | ---: | ---: | ---: |
| challenge8/004 upper arc | 90.7% | 60.7% | 22.7% |
| challenge8/004 convergence, inspect | 95.2% | 77.0% | 54.6% |
| curlnative/003 light diagonal | 40.7% | 57.0% | 23.3% |
| curlnative/006 inner / outer | 43.2 / 48.3% | 54.7 / 56.1% | 21.9 / 21.9% |
| curlnative/006 upper turn, protect | 87.3% | 90.0% | 83.0% |
| curlnative/006 middle, protect | 100.9% | 100.7% | 101.0% |

Entries measure remaining source contrast. Earlier runs are bdd4cdf
(challenge) and 76903c4 (curl). Inspect at 1:1. Some short remnants on
the backlit edge survive, and the upper turn loses some strength. The
six curl portraits still look similar at thumbnail scale. The path search
also costs time at export. Of six signed synthetic crossings on curved
hair, four failed on 76903c4. All six pass with the path vote, including
the separate end checks. The hair suite passed 314 tests on CPU.

### A shaded part next to a brighter lock

Ran the 24-file `hair_part_variants` command above with clipping, JPEG
re-encoding and mirroring. Changed paths were inspected at 1:1. 80 of
144 renders were accepted before this change, 89 after. All previously
accepted placements were retained.

* **018** lost the first rows of its short crown ridge under JPEG 88.
  A compact opening still needs a strong crest and separate flanks.
  The new centroid (522, 139) is on the short part.
* **021** now finds the warm bend in all six inputs. The four new
  centres are within x 381–382 and y 155–156 after undoing the mirror.
  A quadratic fit checks the bend without changing the transfer path.
* **023** goes from one to five detections. The retry isolates the
  exposed lower segment beneath a dark accessory. The 1.11× version
  remains uncertain. Both sides of the original are almost black.
  Inspect at maximum strength for loss of detail.
* **019** is a broad thinning forehead. A discarded colour-only retry
  marked it in all six cases. The accepted version checks for light
  rising together across the whole area. All six and the separate
  **thin** set stayed unchanged. **024** had a chain of bright glints.
  The old internal fit on the mirror passed but the crop guard blocked
  it. The profile check now rejects the fit itself.

The hair tests passed 325 cases. Five of the first nine new arc,
glint and short-crest cases failed with 995a24d. The remaining pair
isolates the check for simultaneous brightening in the candidate and
both donor bands.

### Transfer from clipped shadows

After 5ee9d24, repeated `hair_part_variants` on **part24** and native
`part35,part65,part100` on its entries 023, 018, 021, 009, 011, 004,
013, 019 in that order. Only **023** had a change in the five accepted
variant summaries. No detection changed. The other seven original photos
matched the previous native PNGs in decoded RGB at all three strengths.

In **023**, both donor bands include clipped shadows. In the source
rectangle x 380–408, y 238–267, select the 279 pixels with Pillow L
strictly between 32 and 152 in the original. Their median was 62.
At 65 / 100 the previous transfer gave 40 / 27, the revised one 50 / 43.
Inspect the narrow remaining line against the black hair at 1:1.
Both donor-side tests failed on the preceding commit. All 327 hair
tests passed with the revised coverage.

### Interpolation and export tiling

Replayed 12 cached hair rectangles through `hair_colour.finish` with
silk 100 and all other adjustments at zero. Input sizes follow **dev18**
002, 005, 001 and **challenge8** 004 at
preview size, then **challenge8** 006 and **wind10** 001, **curlnative**
001, **part24** 009, **challenge8** 001, **dev29** 005, 007 and
**curlnative** 006 at source size. Sum the area of every padded `_tile`
input, including overlaps. Balancing both axes reduced this from 92.8
to 84.7 MP. Largest single input decreased from 1.38 to 1.33 MP.
For **wind10** 001, median of three CPU runs with two OpenCV threads
went from 3.69 s to 2.94 s, excluding decoding and segmentation.

With identical relative sampling, compared previous and new tiling for
silk 90, strand 85, lustre 76. The largest absolute channel differences
on hair, in 8-bit units, were below 0.001 for **wind10** 001,
**curlnative** 001 and **part24** 009, and 0.017 for **curlnative** 006.
Switching from absolute to relative offsets also resolves occasional
half-step rounding differences in OpenCV. Against 995a24d on **wind10**
001, nine silk-only pixels changed by more than one code, maximum 1.95.
Rechecked seven portrait previews and ran the 330 hair tests, including
mixed seam, subpixel origin and signed crest connectivity checks.

### Local recovery with a known reference

`tests.hair_groom_recovery` uses the same native lock rectangles as
`hair_groom_locks`. From `app/`, pass the directories produced by
`hair_groom_matrix --edge 0` for **challenge8**, **curlnative**, **solo8**
(the original eight silk cases in the review order), **protected** and
**wind_native5**. The corresponding photos carry the case labels in
`hair-groom-locks.tsv`.

```
python -m tests.hair_groom_recovery CHALLENGE CURLS EIGHT PROTECTED WIND --scale 1
python -m tests.hair_groom_recovery CHALLENGE CURLS EIGHT PROTECTED WIND --scale 2.8
```

For each of 32 distinct interior patches, add a small curved ±21 L*
perturbation at 32° or −71° to the dominant source axis, with σ of 0.78
or 1.12 sensor pixels respectively. Clip to the valid L* range, run
`_flow` on the whole patch at silk 100, then compare with the unaltered
source. Report the mean absolute error within 1.5 pixels, the 97th
percentile error on its two shoulders 2.5–6 pixels away, and the
correlation of high-pass L* with the original inside the centre strip.
Keep the silk 0 rows to measure the error already in the overlay.

Average of 128 cases per fixed scale, with f9168f9 on CPU

| Scale | Silk | Core error | Shoulder P97 | Phase correlation |
| --- | ---: | ---: | ---: | ---: |
| Either | 0 | 12.949 | 0.736 | 0.578 |
| 1 | 100 | 6.850 | 3.781 | 0.445 |
| 2.8 | 100 | 5.827 | 5.376 | 0.424 |

Light and dark lines are artificial. The true background is known in
this test but both the matte and optical formation of real crossed fibres
are simplified. Look at native unmodified portraits and recorded real
lines too. The protected and tidy examples in this report overlap
earlier tests and provide no independent holdout. The original eight
lock reports were byte-identical after sharing the crop reader. Both
new scoring tests and four existing lock tests passed.

### Recover a partly visible lock under an interruption

The foreground crest and the underlying lock now carry separate axes.
Pool the two-sided correction along the measured crest when it has the
expected sign. Limit the result to the donor envelope with a small
allowance for a highlight. A ring of competing, resolved directions
reduces the vote for a short shallow crossing near a turn.

Repeated the 32-patch test above at both scales after this change

| Scale | Silk | Core error | Shoulder P97 | Phase correlation |
| --- | ---: | ---: | ---: | ---: |
| 1 | 100 | 6.608 | 3.675 | 0.559 |
| 2.8 | 100 | 5.578 | 5.096 | 0.575 |

Each row averages 128 trials. A shoulder error of 5.096 still warrants
inspection. At scale 2.8 the earlier wide directional search prototype
decreased mean core error to 4.848 but increased shoulder P97 to 8.356
and weakened a real curling tip. It was excluded. Four new synthetic
phase checks on partially visible fibres failed on f9168f9. All 336
hair tests passed on CPU with this change.

### Native photograph and entry checks on 5054aab

Repeated isolated silk at 0, 50 and 100 on the eight original portraits,
eight challenge cases, six curl cases and twelve protection cases.
Two photos appear in both the challenge and protection lists. The face
detector missed protected/008 again. In the eleven remaining protection
crops the median signed L* change, fine RMS ratio, fine correlation,
along-lock derivative ratio, edge ratio and bright-link Dice were

| Silk | ΔL* | Fine | Correlation | Along | Edge | Bright links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | −0.012 | .980 | .996 | .930 | .992 | .998 |
| 100 | −0.023 | .964 | .984 | .871 | .985 | .996 |

On curlnative/006, the upper turning strand retained .904 of its
contrast at 100, up from .830 on 995a24d. Two crossing loops retained
.191 and .196. The back of dev29/004 still lost some curl contrast
(.897). Residual contrast on the short loose arc in dev18/002 **rose**
from .542 to .571. The left and right brown arcs on dev29/005 retained
.324 and .206 and the diagonal .093. Native crops show less interruption
there. The full portraits still have limited visible change, especially
the short blond cut. These figures do not establish a visual pass.

Five separate Linux offscreen desktop checks passed with matching MCP
previews, recipe reloads, undo/redo and native PNG pixels. They used
dev18/001 and dev18/002 at silk 100, dev18/006 at silk 50,
challenge8/004 at silk 100 and protected/011 at part fill 65. The eight
isolated lustre PNGs matched the 995a24d run byte for byte.

### Rejoining a group of disrupted strands

Individual crests alone left short, overlapping wisps in the blond
crown and the loose brown forelock. Predict two bands along the existing
curved lock on a grid tied to face scale. Pool unsigned directions, use
the projected midpoint to follow a bend, check room against the native
matte and give priority to crests sustained by the two nearby samples.
The local phase correlation limits amplitude compensation. Only borrow
from the photographed lock, leaving the broad light and the finest
fibres out of these bands. Account for any same-sign repair already
applied by the single crossing pass.

The new test `test_silk_repairs_a_group_at_viewing_scale_without_losing_its_profile`
superimposes 22 light and dark wavy components on known fibres, a curved
base and a wider reflection. Report RMS L* error after a Gaussian with
σ = 1.7 × scale. In the last two columns, project the native residual on
the true base and fine pattern at 100. A value of 0 means no net gain
or loss in that component.

| Scale | Input | 5054aab 100 | New 50 | New 100 | Base | Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| .68 | 1.759 | 1.552 | 1.603 | 1.480 | −.005 | −.028 |
| 1 | 1.782 | 1.586 | 1.675 | 1.583 | −.015 | −.045 |
| 2.5 | 1.812 | 1.452 | 1.244 | .858 | .090 | −.014 |
| 3.7 | 1.788 | 1.381 | 1.160 | .810 | .163 | −.012 |

The two larger-scale cases failed on 5054aab. At scale 1 the new pass
barely helps on this pattern. At 3.7 it still reinforces some of the
underlying profile. The pattern is a controlled diagnostic. Judge the
look from unaltered portraits as well.

A second test forces an off-grid tile origin at scales 1.8 and 3.7.
Without horizontal grid alignment the maximum RGB errors were .01661
and .01297 on a 0–1 scale. Both aligned runs passed at .00001. Six
additional four-tile checks on reflected native hair crops, with holes
in the matte and scales .68–3.7, differed from single-tile output by
at most .0000006.

For the 128 single-line trials per scale, core L* error, shoulder
P97 and high-pass correlation became 6.599, 3.741, .560 at scale 1
and 5.563, 5.147, .575 at 2.8. The first profile prototype raised the
scale-1 shoulder measure to 3.973. Accounting for the signed correction
and protecting the footprint reduced that cost, though both scales are
still slightly above the single-line baseline. All 342 CPU hair tests
passed including the new group and tile checks.

### Native photograph and entry checks on 58ee3dd

Repeated the four native sets used for 5054aab. Eleven protected locks
were measurable. The twelfth portrait still had no face detection.

| Silk | ΔL* | Fine | Correlation | Along | Edge | Bright links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | −.012 | .979 | .996 | .916 | .992 | .998 |
| 100 | −.024 | .963 | .984 | .847 | .985 | .996 |

These are medians. The fine detail and light bands largely survive, but
along-lock derivatives are lower than on 5054aab. On dev18/002 the loose
arc now retains .685 at 50 and .430 at 100. The temple wave on dev18/001
retains .977 and .927. The broad light on dev18/006 retains .993 and .984.
The two brown arcs and diagonal on dev29/005 stay near .324, .207 and .093
at 100. The back curl on dev29/004 still drops to .897. Inspect the
convergence on challenge8/004 (.511) and the lower silver line on
challenge8/001 (.681). Both still show a partial interruption in the
photograph. On curlnative/006 the loops recede (.190 and .197), while the
upper turn and middle bright strand retain .902 and 1.010. Look for loss
of local texture at the intersection. The biggest visible change in the
whole portraits is on the short, overlapping wisps. Some long and very
dark hairstyles still show little change at fit-to-screen size.

All five desktop checks listed for 5054aab passed again, as did the strong
combined look on dev18/001, dev29/004 and protected/011 and the medium
look on dev18/005 and dev29/005. Eight native lustre-only PNG files again
matched 5054aab byte for byte. These were Linux offscreen CPU checks.

### Reuse during silk slider changes

Cache the response at unit strength before the strand and lustre mix.
Use the complete current Lab tile, effective floating matte, dimensions
and scale as the key. Compact the five response channels to active pixels
and evict at 48 MiB or 24 entries. No files, image objects, RGB arrays,
or references to a document are kept. A render above 1800 px on the long
side bypasses this cache. Clearing the models also drops the plans.

In a separate CPU process with one OpenCV thread, load the source once,
detect with `batch._detect`, prepare the preview and warm
`engine.render` at silk 20. For each of 31, 54, 87 and 100, render once
with `hair_colour._clear_silk()` immediately before timing, and once
with the existing plan, alternating which runs first. Other controls are
zero. The following are medians of the four measurements, in seconds.
The source for dev18/002 is only 1024 px long.

| Photo | 960 new | 960 reuse | 1800 new | 1800 reuse |
| --- | ---: | ---: | ---: | ---: |
| dev18/002 | .240 | .021 | .214 | .021 |
| protected/011 | 1.418 | .079 | 3.534 | .251 |
| dev29/005 | 1.072 | .064 | 4.206 | .225 |

The largest difference between paired float RGB renders was 9e−8.
8-bit pixels matched for every pair. Timings exclude file load, face
detection, analysis and GUI display. Changing an earlier adjustment
or a mask can require the full search again. The first render on a
large hair region remains slow. The 346 hair tests passed, including
invalidation, release of the image, eviction and a clear during a render.

### Additional portraits and cache replay on 2248c59

The ledger adds 30 Commons files in three groups of ten. Compare their
author names, source links and file hashes against the other sets. No
entry matches across sources. This checks metadata, without attempting
to identify people. The 30 photos are development cases from this point.
As with the other MPOs, textureA/004 uses the decoded first frame saved
as an RGB PNG with EXIF orientation applied. The unconverted MPO was
rejected by the editor.

* Use `--edge 1280 --record-rejections --looks silk50,silk` for textureA,
  adding `,part65` to the looks for textureB and textureC. The respective
  groups have 7, 7 and 6 detections with a hair interior. TextureC/003
  includes a second detected face. No reliable part was returned on these
  20 additional cases. In particular textureC/007–010 have **no detected
  face**. These rear, top or side views of thinning hair cannot validate
  part fill. Keep them in the entry coverage report.
* Use `--edge 0 --looks silk50,silk` for detail9, a subset of A and B.
  All nine rendered. TextureA/008 has several curved pale lines across
  darker locks. Check the intersections on the right. In textureB/008
  two oblique strands diminish but part of the copper hair becomes
  noticeably smoother than its surroundings. Fine grain at that scale
  needs further attention. The nearly clipped backlight of textureB/003
  and the very soft shadow in textureA/004 show little change.
* Repeat `--looks silk50,silk` with `--edge 960` and `--edge 1800` for
  preview15. For all 60 outputs and the 14 textureA outputs at 1280, the
  8-bit RGB hashes before and after caching agreed. The two preview sizes
  can still show different amounts of correction at the same slider value.
  In particular preview15/014 looked more strongly processed at 960.
* Replayed the Qt and MCP checks at silk 100 on dev18/002, silk 50 on
  dev18/006, part 65 on protected/011 and medium on dev29/005. All four
  passed, including native desktop vs MCP export pixel comparisons.

### Check the resolution of the fine texture separately

A copper lock in detail9/004 has a clear broad direction and visible
photographic grain. At 100 the two light crossings largely disappear,
but a smooth patch replaces some grain. A strong tensor on broad hair
is not sufficient evidence of a resolved fibre. Project gradients of a
narrow band onto the local normal and tangent before applying the fine
repair. The separate crossing, broader profile and gloss paths keep
their existing inputs.

The four new cases in
`test_silk_preserves_fine_grain_where_only_broad_fibres_are_in_focus`
all failed before this change. The grain column is the projection on
the known original grain away from the crossing. A value of 1 preserves
its amplitude and phase. The last column is the mean absolute error
at the crossing core relative to the input error.

| Scale | Previous grain | New grain | New core ratio |
| --- | ---: | ---: | ---: |
| 1.5 | .409 | .956 | .045 |
| 2 | .414 | .981 | .042 |
| 2.75 | .414 | .972 | .042 |
| 3.7 | .563 | .967 | .040 |

The bending-fibre tests for sharply resolved hair still require removal
of uncorrelated contamination. All 350 hair tests passed. On the original
32 photographic patches and 128 single-line trials per scale, core L*
error, shoulder P97 and high-pass correlation became 6.597, 3.505, .564
at scale 1 and 5.575, 5.097, .573 at scale 2.8. At 2.8, the small gain
on the shoulders comes with a small cost at the core.

Seven new native rectangles and twelve new marked lines cover detail9
and textureC. To repeat this subset at native size use detail9/002–005
and textureC/005–006. Run the lines and locks checks with the original
and isolated 50/100 renders. The earlier 32-patch figures in this log
refer to the original rectangles, before this addition.

### Native checks on 02da499 and a turning highlight

The native detail9/004 fine ratios at 100 improved from .824 to .856
around two thin copper crossings and .830 to .871 in softer hair. The
along-lock derivative ratios rose from .762 to .891 and .760 to .903.
The crossings retain .083 and .181, while the wider diagonal lock retains
.975. Some grain still disappears near the repair. The tight ringlet on
textureC/006 retains .994 and the chestnut highlight on detail9/002
retains .879. On detail9/003 the two loops retain .143 and .183. At that
intersection the edge ratio is only .619. The removed curves contribute
to this number, so inspect the original vertical fibres as well. On
textureC/005 the two short interruptions recede (.143 and .101) but a
golden turn beneath them retains only .741. This was a visible error.

The CPU desktop and MCP checks passed for detail9/004 at 100 and
textureC/005 at 50. The largest discrepancy versus one tile in the six
reflected, masked four-tile checks was 6e−7 in 0–1 RGB.

### Separate a broad glint from a narrow line on the same curve

Measure the contrast at 2.5 and 4.2 pixels along the normal of a
candidate crossing. A fine crest has already lost most of its contrast
by the first sample. Pool the relative width on that crest. Protect
the glint in both the single-line repair and the wider lock prediction.
Protecting just the fine repair still allowed a coarser pass to cut
through the turn.

`test_turning_reflection_survives_on_the_same_path_as_a_thin_crossing`
compares the retained response of two cross-sections on the same path.
Brightness, curvature and the original texture are fixed within each
row. All four cases failed on 02da499. With a 3 px standard deviation
the new pass retained approximately .97–1.00 across the same cases.

| Scale | Previous σ 2.4 | New σ 2.4 | New σ 1.08 |
| --- | ---: | ---: | ---: |
| 1 | .838 | 1.00 | .28 |
| 1.65 | .722 | .99 | .46 |
| 2.6 | .374 | .99 | .09 |
| 3.7 | .495 | .98 | .33 |

The oblique thin strand at scale 1.65 is still quite visible. In the
32-patch recovery test the average core L* error, shoulder P97 and phase
correlation are 6.604, 3.489, .565 at scale 1 and 5.583, 5.039, .573
at 2.8. An alternative subpixel search for matching donor profiles gave
no consistent phase improvement and required extra remaps. It was excluded.

All 354 hair tests passed on CPU.
