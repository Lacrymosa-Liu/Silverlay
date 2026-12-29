# Colour comparison on photographs

Run from the repository root in the Linux test environment in [BUILD.md](../../../docs/BUILD.md).
Use a separate local folder for the licensed input files in [sources.csv](sources.csv).
The register records credit, source page, terms, exact rendition and SHA-256.
The published JPEGs may already have been graded. They are **not** camera originals.
The two RAFs share a city view and the two CR3s show the same garden. Treat those
as two scenes, including a high ISO variant, not four independent subjects.

The tool does not download anything. The photos, project files and rendered
comparisons stay outside Git. The source licenses apply separately from the
code. These are internal engineering checks, with no claim of model releases or
permission for promotional use. To test a different collection, use a private
copy of the roster with the matching hashes. Never commit a private register.

Split by photographer before tuning. Use the 22 development photographs and
four RAW files for iteration. Keep the 17 remaining photographs out of tuning.
Inspect both full frames and matched crops. The face and background samples
are high-confidence regions of the bundled model. They may include other
features or miss small or occluded faces. No inference of identity or ethnicity
is needed. Do not interpret the measurements as a rating of beauty or quality.

```bash
export QINGYING_GPU=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python app/tests/color/matrix.py ../input ../base-dev --app ../base/app
python app/tests/color/matrix.py ../input ../base-raw --app ../base/app --split raw
python app/tests/color/matrix.py ../input ../new-dev --sets balance adaptive film reference
python app/tests/color/matrix.py ../input ../new-raw --split raw --sets balance adaptive film reference
python app/tests/color/matrix.py ../input ../new-holdout --split holdout --sets balance adaptive film reference
python app/tests/color/matrix.py ../input ../full --native --edge 8192 --ids w1 --sets balance adaptive
```

Use a clean checkout of the comparison revision at `../base`. The default path
decodes full pixels, then prepares the same 1100 px linear-light preview for
every rendering. The optional `--native` path calls the full-resolution PNG
exporter and applies the requested edge only after rendering. Both reopen each
tagged sRGB PNG. Filter strength defaults to the desktop's 80%. Film uses
its exact six canonical recipes. All style runs use the same unedited exposure,
no portrait treatment, no LUT and no extra grading. The separate balance column
uses intent `balance`, strength 85, with local and detail processing disabled.
Full RGB pixel hashes include all three channels at 8 bits. Other metrics use a
regular stride, typically 3 px at the default size. Clipped means any channel is
255. Crushed means all channels are 0. Lab differences are Euclidean CIE76 on
encoded sRGB input converted with OpenCV. Original hashes are checked twice.

## Baseline at b899d9a

Linux x86-64, Python 3.12.14, pinned packages from requirements-check.txt,
including MediaPipe 1.2.3, bundled native CPU pixels built with GCC. This
cloud host also needed the matching Debian 13 libgles2 1.7.0-1+b2 runtime
in an isolated directory. 466 selected tests and 9 subtests passed, including
all 132 film tables, six preset exports, Qt thumbnail tests and stdio MCP.
The 26 development and RAW inputs produced 364 frames at the default edge.

- In c4 (car interior), sampled three-channel black rose from 0.14% to
  37.06% after balance. In h2 (dark suit) it went from 26.15% to 54.60%.
  The contrast increase erased visible low-key detail.
- On j2 (orange light against blue), sampled single-or-multiple channel
  clipping rose from 0.11% to 7.54%. White or grey balance alone does not
  describe the headroom in a strongly lit red channel.
- On w1 (warm window) the old bright warm filter pushed skin further orange.
  On d2 (white clothing and foliage) the film outputs retained a much more
  restrained separation. Preserve the shipped film and legacy filter renders.

## Integration boundaries

The existing filter catalog supplies the desktop cards, thumbnails, recipe
validation and MCP list. Additional adaptive directions can use this path
without editing UI or adding a recipe field. Only the filter call in the
renderer's colour pass needs source context for the existing semantic
probabilities and cancellation. Keep analysis changes confined to the
`balance` light proposal. Other portrait intents also consume the original
white-balance estimate for local decisions and should remain independent.
Any new style identifiers require this revision or later to load. No
migration of old saved recipes or presets is needed.

## Standalone balance and Auto WB

With identical base pixels (22 development photos) the mean sampled black
fraction was 1.240% unedited, 4.710% with b899d9a balance and 1.134% with
the revised metering. Mean channel clipping was 0.409%, 0.456% and 0.002%
respectively. No development photo gained sampled black, but f2 gained
0.036 percentage points of channel clipping. These measurements cannot
tell whether highlights lost in the source are recoverable.

Viewed matched full frames, including c4 (0.01% black after the change),
h2 (24.14% black), j2 (0% sampled channel clipping), the lifted freckles
on g2, and the flash-lit face on w2. Reduced the first iteration's w2
correction from +0.49 EV to +0.34 EV to avoid lifting the lit subject too
far. The dark suit and car stay low-key. The new balance patch changes
only light and colour. With insufficient neutral evidence it omits WB
controls, leaving any manual edit intact. Auto WB uses the same estimate
at full strength. Other automatic intents keep their original metering.
196 focused tests passed, including standalone metering, RAW, detail and
studio coverage.

Use OMP_NUM_THREADS=1 to compare decoder pixels. With two OpenMP threads,
separate decodes of the two X-Trans samples differed by up to two 8-bit
codes. With one thread all four unedited RAW preview hashes matched.

## Camera white-balance checks

The additional RAW sources are CC0 files from [raw.pixls.us](https://raw.pixls.us/).
Run the following commands without an automatic exposure or contrast change.

```bash
python app/tests/color/neutral.py ../input ../wb-before --app ../base/app
python app/tests/color/neutral.py ../input ../wb-after
python app/tests/color/neutral.py ../input ../wb-native --native
python app/tests/color/matrix.py ../input ../extra-scenes --split scene --sets balance film
```

The eight development targets use four manually labelled grey patches each.
The automatic command receives the unlabelled frame. The eyedropper receives
only the second patch centre. For each patch take the median of each rendered
sRGB channel in 15×15 pixels, then the range across channels in units of 1/255.
Average the four ranges. Smaller means closer to neutral. Levels are measured
before PNG quantisation. These are comparisons of repeatable grey patches,
not absolute colour accuracy, ground truth illuminants or sensor profiles.
The default 1800 px RAW proxy and the full decode have different demosaicing.
Do not compare the two as if they were identical.

| File | As shot | Auto b899d9a | Auto b44012a | Neutral picker |
| --- | ---: | ---: | ---: | ---: |
| Sony 967 | 4.04 | 3.58 | 4.04 | 1.29 |
| Sony 968 | 4.21 | 8.29 | 5.57 | 1.29 |
| Olympus 1993 | 4.17 | 3.54 | 4.17 | 0.51 |
| Canon 1346 | 2.05 | 3.28 | 2.05 | 1.47 |
| Pentax 1376 | 6.83 | 3.91 | 4.40 | 1.18 |
| Nikon 2238 | 12.48 | 12.58 | 12.48 | 1.01 |
| Fujifilm 865 | 4.97 | 3.61 | 4.10 | 1.94 |
| Panasonic 4096 | 3.24 | 2.85 | 2.71 | 0.28 |

Viewing the paired renders exposed conflicting evidence on the warm Sony
scene. A pale background dominates the neutral pixels even though the actual
grey steps have a different cast. The Nikon image shows cool grey steps on
warmer wood. An abstention is measurable as an empty automatic patch.
The Pentax file lacks usable absolute Kelvin calibration. The picker still
succeeds through relative edits. Additional scenes include metal on dark
fabric, backlit trees, dunes, an indoor still life and phone DNG foliage.

### Recheck with agreement across brightness levels

Average proxy spread on the eight targets was 5.25 as shot, 5.21 in
b899d9a Auto WB, 4.94 in b44012a, 4.61 after checking the brightness
bands, and 1.12 with the picker. The last automatic pass gives 3.78,
4.21, 3.86, 2.05, 4.29, 12.48, 3.51 and 2.71 in table order. Full sensor
decodes averaged 5.39 as shot, 4.97 automatic and 1.51 picked. Both passes
skip 968, 1346 and 2238. The remaining large blue error on 2238 requires
choosing a neutral manually. Abstaining when the grey steps disagree with
the rest of the photo is preferable to imposing the colour of the wood.

Inspected the paired chart renders and repeated all 22 development balance
renders. Black averaged 1.134% and clipping 0.0022% with a maximum increase
of 0.040 percentage points. Verified warm window, flash, grey beard, foliage,
yellow background and low-key skin. 18 metering tests passed.

### Independent white-balance targets

After freezing the estimator in 7e4cd4f, run the neutral commands above
with `--split proof` on six other camera models (Panasonic GF1, Sony
ILCE-5000, Olympus E-P5, Canon 5D II, Sony RX100 VI and Nikon D2H).
The average proxy spread was 7.40 as shot, 7.44 with the baseline,
7.26 with the revised Auto WB and 1.49 picked. The revised estimator
improved two, skipped three and worsened one. In 5227, the target is in
the shade against a sunny background. Auto WB moved 18.78 to 19.35
(baseline 22.76), while the picker reached 1.40. For 880 and 1090 the
old correction helped but the new estimator abstained. A single global
white balance remains limited under mixed lighting. No estimates or
model constants were adjusted on these files.

The first comparison runs lacked usable background metrics. Confidence
often plateaued at 234/255 so the original >235 cutoff returned too few
samples. Subsequent runs use >220/255 for **both** regions. The additional
`ab76` metric gives median chromatic change in the Lab a/b plane.
`new_white` and `new_black` count newly clipped pixels directly, without
netting out simultaneous improvements elsewhere.

## Digital colour directions

Six added entries share the existing `filter_style` and `filter_amount`
fields. On the desktop choose the digital filter category 自适应调色. MCP
can enumerate the same IDs through `list_styles`. Synchronising only the
`look` group transfers the style, amount and existing LUT fields. The
render recalculates the scene per photo. It does not write exposure or
white-balance sliders, person settings or a mask into the preset. Selecting
a film preset still clears the digital filter. A deliberate digital selection
on top of active film remains a separate editable layer. For adaptive colour
with an explicit RAW Kelvin, retain the as-shot decode for semantic analysis
during batch delivery. Existing single-pass delivery is unchanged elsewhere.

The implementation uses the published [Oklab colour space](https://bottosson.github.io/posts/oklab/)
and a soft knee along linear RGB rays towards grey. See also the discussion
of [out-of-gamut colours](https://bottosson.github.io/posts/gamutclipping/).
It does not import a colour library, new model or online service.

Compared the six directions at 80% against the same 22 unretouched sources.
The first pass increased clipping by 1.77 percentage points on w1 with
`auto_studio`. Orange light on j2 looked detached from the desaturated scene
under `auto_silver`. Rechecked the matched face crops, dark suit, white
clothing, grey hair, neon, foliage and red flowers after correcting the
bright end, the first shadow steps and saturation under strong light.
The third pass introduced zero *sampled* black or clipped pixels across
132 images. The 15 mean pairwise differences ranged from 5.06 to 14.24
sRGB levels. On very dark h2 some individual pairs remained close.
These averages are a check on separation, not an aesthetic ranking.
162 tests passed across automatic metering, directions, style thumbnails,
RAW white balance and existing filters. On the Linux CPU, odd-width strips
and full-frame colour matched exactly in all six directions, including
the 16-bit comparison. The existing sixteen filters and six film recipes
were left intact.

## Desktop and MCP export parity

```bash
python app/tests/color/interop.py ../input ../qt-mcp-full --id w1
python app/tests/color/interop.py ../input ../qt-mcp-16 --id w2 --depth 16 --edge 1400 --only balance
```

The script drives the offscreen Qt application, checks the default home
film selector, clicks actual cards with QtTest, fills the export dialog and
waits for the delivery queue. In parallel it maintains a separate stdio
session against mcp_main.py, enumerates styles, applies the same controls
and calls export_photo. Each pair is decoded and compared as full RGB with
an embedded profile. The script checks source hashes before and after.
The opt-in test relies on the pytest suite's StdioRPC client.

On Linux CPU with the candidate from 7dd7cf5, all 13 pairs matched on w1
at 2944×4416, sRGB 8-bit PNG. This covers six digital directions, six
canonical film recipes and Balance with only light and colour at 85%.
Examined native eye, cheek, hair-edge and high-key background details.
On w2, two 910 px exports (Air and Portra) and one 1400 px 16-bit Balance
export also matched. Qt offscreen does not exercise the Windows installer,
display driver, GPU acceleration or optional native film backend.

## Film exposure and finish

```bash
python app/tests/color/matrix.py ../input ../before-film --app ../base/app --sets film film_meter
python app/tests/color/matrix.py ../input ../after-film --sets film film_meter
python app/tests/color/matrix.py ../input ../print --sets finish --ids w1 j2 h2 d2 c4
```

On Linux CPU the default six stock recipes all leave film metering off.
All 132 decoded default RGB frames matched b899d9a. Enabling
`film_auto_exposure` now budgets headroom continuously for diffuse light,
small highlights, saturated channels and isolated subjects against dark
surroundings. Manual EV remains additive. Existing opt-in projects will
re-meter. To reproduce an old opt-in exposure, turn the meter off and add
the originally measured EV to the manual trim within slider limits.

18 of the 22 photos had enough face samples. For those 108 comparisons,
take the absolute median L* change from the unedited photo in each face
region. The mean and 95th percentile were 9.68 and 18.50 with the old
meter, 2.74 and 6.05 with the revised meter, and 2.03 and 4.18 with
metering off. Observed less washout in the flash portrait w2 (median
change across six recipes +15.98 to +6.48) and on the red-lit j2
(+14.31 to -0.02). The first iteration still lifted w2 by +9.27.
Checked both full frames and matched crops with the tighter low-key limit.
These measurements describe preservation of existing light, without
establishing an ideal exposure.

For each stock, compare grain 45, halation 70 and manual print 2393 against
a clean stock with both effects at zero. Across five photos, mean absolute
RGB changes by stock ranged from 0.65 to 0.78 levels for grain, 0.005 to
0.030 for the sparse halo, and 1.44 to 6.28 for print on negative film.
The reversal recipe ignored the paper switch. Inspected grain at 1:1.
The film tests cover repeatability, midtone texture, red-biased edge glow,
paper independence and unchanged EV trim. 72 tests plus 9 subtests passed.

## Batch transfer across cameras

```bash
python app/tests/color/sync_photos.py ../input ../sync --ids w2 e4 j2 a1 3115 3068
```

With 40637e9, selected Cinema at 80 on the flash master and added +0.24 EV.
Chose only 滤镜与 LUT in the desktop sync dialog. Independently saved only
`look` through MCP and ran studio_batch.py in groups of two. The preset held
the four expected fields. No manual exposure or Kelvin transferred. All
five pairs matched exactly in tagged sRGB 16-bit PNG at 1200 px, including
the Ricoh DNG and Fuji RAF. Inspected the three portraits, dunes and city.
An earlier smoke run using the red-flower frame d1 also matched.

Compared the six digital directions on w2, d4, e4, h2 and j2 via the
matrix with and without `--native`, both at 1100 px. All five unedited
pairs were identical. Rendering before or after resizing changed the mean
absolute RGB difference by 0.01–0.28 code levels across the 30 graded
pairs. Each 99th percentile was at most three levels.

## Midtone separation, sparse colour and fractional highlights

On the development photos the Documentary change from base was often barely
visible (mean 1.41 levels). A bounded band of local light now separates
midtones in Documentary and Studio, attenuated at strong edges and under
the skin guard. Compared against the same curve without that band, a gentle
16 px wave on the 320 px guide gained 29% contrast at full strength. A
2 px signal gained under 1%. A hard dark-to-white step stayed within one
level of the flat regions. Examined the dark suit, freckles, beard, window,
backlight, foliage and high ISO garden. Silver has cooler shadows. An
average of the capped upper chroma tail smooths the transition between
monochrome and a small coloured subject against black.

One sampled pixel in the intermediate Studio build rose from 254.49994 to
254.50002 on the red channel of w1. Net clipping hid the change. Reaching
full peak protection earlier prevented this rounding error in the 80 and
100% runs. Rechecked the 132 development frames at 80%. No new sampled
white or black. Documentary now differs by 2.46 levels on average. The
15 pair means span 5.52–14.24. The black backdrop on h2 still makes some
individual frame means small even when the subject crops differ. 48
adaptive grading tests passed, including 8- and 16-bit rounding boundaries.

## Colour noise under differing sensor gains

```bash
# Run both commands again with --split raw and new output names.
python app/tests/color/matrix.py ../input ../old-sensor --split sensor --sets adaptive --app ../e41958a/app
python app/tests/color/matrix.py ../input ../new-sensor --split sensor --sets adaptive
python app/tests/color/audit.py ../old-sensor ../new-sensor --flat
```

The sensor group adds six CC0 captures to the four RAWs. In the digital
directions, limit *extra* saturation and contrast only with sensor gain
and measurable chroma residuals in the developed picture. A high ISO tag
alone cannot activate it. No denoise slider changes. The initial version
responded a little to the X-Pro2 mural, so also require the colour
variation to be appreciable relative to the luminance texture.

For a separate check on the exported 1100 px frames, select moderately lit,
locally flat pixels in the unedited L* image. On precisely that set, measure
the median a/b distance from a Gaussian-smoothed copy (sigma 1.05 px).
Residuals include texture and grain. Lower values alone do not imply a
better photograph. Compare to the original, not to zero.

| Camera / ID | Base | Documentary before → after | Studio before → after |
| --- | ---: | ---: | ---: |
| EOS R50, ISO 32000 / 6645 | 7.09 | 7.42 → 7.04 | 7.69 → 7.08 |
| PowerShot SX100 IS, ISO 800 / 3823 | 6.41 | 6.94 → 6.41 | 7.34 → 6.44 |

Checked skies, branches, saturated paint, metal, pavement and electronics
at matched crops. Visible source noise remains, particularly in the R50
sky. The other eight photos gave 48 identical digital outputs to e41958a,
including the ISO 100 garden and X-Pro2 mural. 170 tests passed across
adaptive grades, metering, filter and thumbnail behaviour and RAW balance.

## CPU halation memory

```bash
python app/tests/color/matrix.py ../input ../old-finish --sets finish --ids w1 j2 h2 d2 c4 --app ../base/app
python app/tests/color/matrix.py ../input ../new-finish --sets finish --ids w1 j2 h2 d2 c4
python app/tests/color/audit.py ../old-finish ../new-finish --same finish
```

All 120 pairs matched b899d9a. Repeating with `--native --edge 8192
--ids w2` matched another 24 pairs at 3000×2000. Inspected unscaled
patches of the dark print on the white top. Grain 45 changed luminance
texture, the halo was concentrated at bright edges, and switching paper
changed the negative stocks while leaving reversal unchanged. 78 film
tests and 9 subtests passed, including both blur paths at three formats.

Isolated measurement with 6647 at 6000×4000, one OpenCV thread. After
loading the source and before each call, start tracemalloc with a fresh
peak. Compare the returned float32 buffer hash and peak tracked allocations
of `film_cpu._glow_field(doc.rgb, np.float32(1), mm, {"use": kind})`
against e41958a. Exclude the input and loader. These are allocations in
this step alone, not total process RSS or export performance.

| kind | mm | before MiB | after MiB | float bytes |
| --- | ---: | ---: | ---: | --- |
| photo | 36 | 207.58 | 189.23 | identical |
| photo | 90 | 336.03 | 221.34 | identical |
| photo | 300 | 366.21 | 274.66 | identical |
| cine | 36 | 224.45 | 193.44 | identical |
| cine | 90 | 441.51 | 285.35 | identical |
| cine | 300 | 366.21 | 274.66 | identical |

## Manual RAW controls and optional film metering

```bash
python app/tests/color/interop.py ../input ../sony-wb --id 967 --depth 16 --edge 1300 --only wb_auto wb_pick
python app/tests/color/interop.py ../input ../nikon-wb --id 2238 --depth 16 --edge 1250 --only balance wb_auto wb_pick
python app/tests/color/interop.py ../input ../kelvin --id 967 --depth 16 --edge 1400 --kelvin 4850 --only auto_documentary auto_studio
python app/tests/color/interop.py ../input ../meter --id w2 --depth 16 --edge 1600 --only portrait_portra_ae air_400h_ae gold_200_ae day_250d_ae night_500t_ae chrome_100_ae
```

All 13 Linux CPU pairs matched. The desktop checks enter Kelvin by
keyboard, click the automatic WB control, use a 15×15 eyedropper at a
projected canvas coordinate or toggle the real film meter. On the Sony,
Auto WB yielded relative trims of -1.2 and +0.2, while the picker used
4740 K with trims. On the Nikon, Auto WB abstained and kept a prior +5
temperature trim. The picker used 5610 K. MCP exposes
parameter edits, without a canvas eyedropper. For both WB operations the
script checks the desktop control against the calculation, then applies
the same parameters in MCP. Balance uses its dedicated apply_auto tool.
Inspected the rendered targets, flash-lit face and bright shirt.

## Editable Balance endpoints

Re-run the Balance column with 22 development JPEGs, 15 non-chart RAWs
and `--native --edge 8192 --ids w1 c4 f2 e4 g1 d2`. Compare every pixel
in the PNGs against the matching unedited export. Count a new peak when
the highest channel moves from below 255 to 255. Count a new black when
the highest channel moves from above 0 to 0. These counts do not measure
the recovery of detail already lost in a source.

After budgeting for editable contrast, vibrance and shadow offsets,
all 22 development previews had zero new peaks and blacks. The same
photos had 79,980 and 639,460 respectively at b899d9a. At native size,
the six selected frames had 4,572 and 54 at 8576e37 and zero of both
after this change. Inspected the eye in g1, the red rim of the light
in c4 and facial highlights in f2 at 1:1, plus full-frame portraits,
street scenes, the garden, backlit trees and metal against dark fabric.
The 15 RAW previews still have seven isolated new peaks on 6645, 1955
and 1974, down from 9,162. The metering proxy can miss tiny reflections.
74 tests passed across automatic metering and RAW balance.

A second pass selects one actual pixel per horizontal band (up to 128)
before the proxy reduction. The extra pixels affect only the shoulder.
Across the same 37 previews, all seven remaining new peaks disappeared.
The largest mean RGB change relative to f51ac80 was under 0.002 codes out
of 255. Inspected matched crops at the flowers in 6645, white facade in
1955 and roof through branches in 1974. At native size, only c4 changed
of the six JPEGs, with no new peaks or blacks. These are counts for
these files and strength 85, without further edits, not a general guarantee
of zero clipping. 78 tests passed. On this Linux CPU, the median time for
`_pinpoints` alone on w1 over ten warm calls was 0.76 ms at 733×1100,
2.20 ms at 1200×1800 and 14.49 ms at 2944×4416.

## Bounded digital grading work

The digital tile budget is now shared between at most three workers, one
of which is the caller. Guides and semantic confidence are sampled once.
Only the caller checks cancellation. The next band is scheduled after the
previous band finishes. Images below 600,000 pixels keep one worker.

Timing the isolated `auto_grade.apply` on w1, at 80% with the ungraded
render as input, using OpenCV with one thread on this Linux host. Alternate
`_PARALLELISM` = 1, 3, 2 and 2, 3, 1. Discard one warm-up in each
configuration. Check the complete float32 SHA-256 every time. Report
median wall seconds of five calls per setting, or three for 4416 px.

| Edge | Studio 1 → 3 | Air 1 → 3 |
| --- | ---: | ---: |
| 1100 | 0.169 → 0.108 | 0.169 → 0.115 |
| 1800 | 0.368 → 0.234 | 0.315 → 0.223 |
| 4416 | 2.270 → 1.484 | 2.081 → 1.279 |

The float bytes matched at every size and worker count. Total CPU time
increased, e.g. 2.25 → 3.15 CPU seconds for the last Studio case. These
are individual grading calls without file decoding, UI, encoding, or
other simultaneous jobs. 117 tests passed for digital grades, existing
styles and thumbnails.

Re-running the 22 development, four RAW, five scene and six sensor cases
and checking `audit.py ../single ../parallel --same adaptive` matched
all 222 8-bit sRGB grade outputs to 733a80d. Also checked paired crops
of the flash portrait, grey beard and blue window light visually.

## Single-frame RAW portraits

The mobile, daylight, mobile_check, shade and shade_check files are from
Samuel W. Hasinoff
et al., [HDR+ burst photography dataset](https://hdrplusdata.org/dataset.html),
20171106 curated subset. The source files are separately licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
For each selected burst use only the unmodified, unmerged camera frame
`payload_N000.dng` identified by its URL and SHA-256. Keep the source and
test edits offline. Retain attribution, note the changes and apply the
photo licence to adapted images if shared. No code, processed photos or
camera profiles from HDR+ ship with the application. No model releases
or publicity rights are implied.

    python app/tests/color/matrix.py ../input ../mobile-base --app ../base/app --split mobile --sets balance film legacy film_meter
    python app/tests/color/matrix.py ../input ../mobile-new --split mobile --sets balance adaptive film legacy film_meter
    python app/tests/color/audit.py ../mobile-base ../mobile-new --same film legacy

Repeat with `--split daylight`. The first twelve captures include sunset,
rocky terrain, a bright city overlook, indoor tungsten, direct side light,
a night plaza and blue hour. All 72 stock and 192 existing digital outputs
matched b899d9a at 5986df8. On single-frame DNGs with a bright environment
and a subject in shade (hp008, hp009, hp049, hp102), the subject stayed
dark. Compared to a manual +1.6 EV reference with shoulder 46, this
preserved sky and bright buildings but left room for fill. Raising the
night plaza equally brightened noise and the already lit subjects. The
four other bursts in `mobile_check` share a source prefix not used in
the first twelve. Reserve their RAW processing for a separate check.

## Backlight and available light

Compare the above matrices against 4f82229. The shared shade estimate
reads the same local confidence map as digital colour. It measures the
difference between upper subject and environment brightness percentiles.
The meter changes only global, editable light and colour controls. A
digital grade bends its lightness curve across the full frame. No
geometry or subject settings are saved. With no reliable mask there is
no additional fill. The method can still miss a small person or include
arms and non-skin pixels. An intentionally dark environmental portrait
may call for a lower strength.

Tested different combinations of exposure and shadows. Large exposure
increases followed by strong highlight compression flattened the clouds
in hp008. Limiting exposure according to ambient brightness improved
separation. An isolated coloured reflection in hp102 was also crowded out
by white peaks. When fill is active a second peak candidate now favours
strong signals with lower luminance. Checked sky, fabric, branches and
faces at matching locations, including the night group and side light.

| ID | Face median ΔL* from original, Balance | Same measure, Studio 80% |
| --- | ---: | ---: |
| hp008 | +0.5 → +5.5 | +2.6 → +9.0 |
| hp009 | +1.5 → +8.0 | +1.8 → +9.5 |
| hp049 | +0.6 → +6.6 | +1.8 → +8.9 |

The profile view in hp102 lacks a sufficiently confident face-only
sample for this table. It still has a usable combined skin probability.
The other eight mobile/daylight inputs retained their prior Balance
and digital outputs. The 37 earlier development scenes retained the
same Balance patches and only b1 differed in digital colour by less
than 0.001 mean RGB codes. No new Balance peaks or blacks were measured
in the 49 preview PNGs at strength 85. 146 tests passed in the automatic
metering, grade and RAW balance suites.

    python app/tests/color/interop.py ../input ../shade --id hp102 --depth 16 --edge 1600 --only auto_studio auto_air auto_cinema balance

The desktop and stdio MCP returned identical 1600×1202 RGB exports in
all four cases, including matching Balance parameters.

## Missing sensitivity and colour noise

Ten of the 12 mobile and daylight files have no ISO value in the editor.
Measure the same flat-region residual as in the sensor check above with
`audit.py ../ffdd62a ../current --flat`. Compare 1100 px, 80% digital
grades with identical source pixel hashes. Four files showed strong
colour variation relative to lightness texture. For these, the increase
in local a/b variation relative to the unedited render was as follows.

| ID | Documentary before → after | Studio before → after |
| --- | ---: | ---: |
| hp020 | +5.54% → −0.12% | +11.65% → +0.63% |
| hp048 | +6.92% → −0.26% | +13.22% → +1.03% |
| hp059 | +5.96% → −0.01% | +14.97% → +1.72% |
| hp109 | +4.65% → −0.67% | +11.58% → +0.69% |

The other eight mobile/daylight and 15 previous natural RAWs retained
all 138 digital outputs. At matching crops the darker clothing and night
faces still show source noise. The grade limits additional saturation,
without enabling denoise or smoothing the source. 147 tests passed.

## RAW Balance integration boundary

On hp109 at 31f7786 the desktop and stdio produced identical unedited
and Studio images. Automatic Balance diverged. The desktop and batch
commands used an 1800 px RAW proxy but MCP used an 1800 px resize of
the full decode. Exposure differed (+0.30 vs +0.31), as did contrast
(1.7 vs 1.5) and shoulder (33.1 vs 31.6). Do not compare exports with
different settings as a passing result. Keep the integration limited to
the standalone Balance analysis path. Other intents, UI, image decoding,
manual WB and MCP interfaces need no change. Verify source identity when
a command needs a second RAW decode.

The editor reference now caches one verified camera proxy on a reduced
document when its full RAW decode is large enough for the two methods
to differ. Native analysis explicitly given the full sensor raster stays
native. A reduced, non-proxy RAW may need one additional local decode for
Balance. Desktop or batch camera proxies, small sensors, in-memory inputs
and explicit Kelvin decodes bypass it. The reference is independent of
the existence of a live full-size parent. A changed source hash aborts
the first read. There is no new recipe key or MCP option.

    python app/tests/color/interop.py ../input ../warm --id hp109 --depth 16 --edge 1800 --only base auto_studio balance balance_detail balance_auto_studio
    python app/tests/color/interop.py ../input ../backlit --id hp008 --depth 16 --edge 1600 --only base auto_studio balance balance_detail balance_auto_studio

All ten pairs matched. The warm photo now meters +0.30 EV and shoulder
33.1 in both paths. The detail checkbox set chroma denoise to 58 for
hp109 and 9.8 for hp008. Inspected the crops including skin, scarf
and sunglasses. The backlit combination revealed excessive additive
fill when applying Studio after Balance. Re-ran the 27 non-chart RAW
previews and counted no new Balance peaks or blacks. 161 focused tests
passed and one optional external portrait test was skipped.

## Combined Balance, detail and a digital direction

Use a foreground luminance **change** measured on a reduced view of
the original and the actual input to the grade. A preceding lift, including
manual shadows, gradually consumes the supplemental fill. A brighter
background alone does not. This leaves the selected palette, structure
and base curve in place. No extra recipe field carries hidden exposure.

    python app/tests/color/matrix.py ../input ../stack-a --sets stack adaptive --split mobile --ids hp008 hp102 hp109
    python app/tests/color/matrix.py ../input ../stack-b --sets stack adaptive --split daylight --ids hp009 hp049 hp056
    python app/tests/color/interop.py ../input ../stack-live --id hp008 --depth 16 --edge 1600 --only base auto_studio balance_detail balance_auto_studio

At 1100 px, compare Studio 80% applied after Balance 85 with detail
enabled, identical starting exposure and unedited reference. Face
median lightness differences are in CIE L*.

| ID | Balance with detail | Combined at 3f0012c | Combined after |
| --- | ---: | ---: | ---: |
| hp008 | +5.43 | +13.51 | +8.00 |
| hp009 | +8.01 | +16.89 | +10.00 |
| hp049 | +6.61 | +14.97 | +8.72 |
| hp056 | +0.56 | +3.22 | +3.22 |
| hp109 | +4.98 | +7.89 | +7.89 |

Inspected the profile view in hp102 separately. In all six photographs
the 36 independently applied digital grades retained exact pixel hashes
against 3f0012c. For a historical comparison use the new matrix script
with the earlier checkout passed to `--app`. 154 grade, meter and
RAW balance tests passed.

At 1600 px the Qt desktop and actual stdio MCP delivered identical
16-bit sRGB PNG pixels for the four commands above. On hp049 also
checked Balance alone. All five cases matched. Reviewed the face crops,
sunglasses, buildings and sky. Skin retains its original colour variation
and some source noise. The previous wash over the foreground is reduced.

## Response while moving the exposure slider

The first combined correction above (dce0b47) looked better at zero EV,
but could darken a backlit subject when exposure was raised. Reclassifying
backlight during an edit and spending the lift over too narrow a range were
both contributing. Keep the ambient gap anchored to the source. Limit the
supplemental bend and reduce it gradually over 0.12 of the measured
foreground luminance increase in encoded RGB. Manual controls remain
independent and the digital grade still adapts contrast and palette to
the edited frame.

    python app/tests/color/matrix.py ../input ../ev-a --split mobile --ids hp008 hp102 --sets bracket --amount 100 --edge 650
    python app/tests/color/matrix.py ../input ../ev-b --split daylight --ids hp009 hp049 --sets bracket --amount 100 --edge 650

Repeat with `--app ../previous/app` pointing to dce0b47. All source,
unedited pixel and parameter comparisons matched. The 13 exposures
run from −0.2 to +1.0 EV in 0.1 EV steps for each of six styles.
Measure mean CIE L* over the same high-confidence area of combined
face and body skin probabilities (>220/255) at each step. The worst
step across 24 sequences went from −1.55 to +0.19 L*. Of 288 adjacent
steps, decreases fell from 98 to zero. These hand-picked backlit
examples are development cases, not a guarantee for arbitrary scenes.

At the normal 80% strength, on hp008, hp009 and hp049 the final Studio
increments after Balance and detail are +10.50, +12.30 and +11.28 L*
relative to unedited face medians. Air plus Balance measured +12.11,
+15.06 and +13.37, down from +15.12, +19.72 and +17.02 before accounting
for prior edits. Reviewed the sunset, trees, city and sunglass crops.
Raising exposure manually can still clip the sky. 160 focused tests
passed, including six full-strength slider tests on three starting tones.

## Fitted preview, actual pixels and export

    python app/tests/color/interop.py ../input ../fit --id w1 --canvas preview --depth 16
    python app/tests/color/interop.py ../input ../actual --id w2 --canvas full --depth 16 --only auto_cinema auto_studio portrait_portra balance
    python app/tests/color/interop.py ../input ../slider --id hp008 --canvas preview --sweep auto_studio --depth 16 --edge 1800
    python app/tests/color/interop.py ../input ../camera --id hp109 --canvas preview --depth 16 --edge 1800 --only auto_air auto_studio balance balance_detail balance_auto_studio

In the last command repeat with hp008 and 6645 in new output directories.
Across the 43 pairs above, desktop queue and actual stdio MCP exports
matched in every 16-bit RGB sample. The w1 output size was 2944×4416.
On w2, the 100% view also matched the native 3000×2000 render rounded
to eight bits in all five cases. The slider run keeps Studio on while
moving exposure through +0.2, +0.4, +0.6 and +0.8 EV. Inspected the
eyes, sunglasses, warm scarf, foliage and sky in these exports.

Canvas metrics use the final current sRGB raster before monitor conversion
and clipping overlays, never a transient drag result. Reduce both copies
in float to a common 640 px edge. Compare outputs directly, then compare
changes relative to their own unedited rasters, in units of 1/255 per
channel. These are mean absolute differences in the **changes**.

| Input | Air | Studio | Balance | With detail | With detail and Studio |
| --- | ---: | ---: | ---: | ---: | ---: |
| hp008 | 0.16 | 0.20 | 0.13 | 0.15 | 0.18 |
| hp109 | 0.79 | 0.32 | 0.34 | 2.65 | 2.75 |
| 6645 | 0.82 | 0.34 | 0.61 | 4.07 | 4.30 |

On w1 the six digital mean differences were 0.104–0.106, six film
means 0.126–0.199, Balance 0.104. The largest discrepancy was in the
ISO 32000 example with detail enabled. Direct output error on 6645 was
2.15 unedited, 4.49 after Balance with detail and 4.73 with Studio
added. The reduced RAW decode and denoising at the fitted size do not
reproduce every change at delivery size. Review fine noise at 100%.
No UI, RAW decoder or denoising implementation was changed for this test.

### Mixed noise levels in a saved look

    python app/tests/color/sync_photos.py ../input ../sync-studio --style auto_studio --ids w2 f2 hp008 3823 6645

With a flash portrait as the master, Studio 80% and +0.24 EV, synchronise
only the look in the Qt dialog. Compare the saved stdio preset applied
by the batch command in groups of two. All four target outputs matched
in 16-bit sRGB at a 1200 px edge. Reviewed the grey beard, backlit
portrait, small-sensor DNG and ISO 32000 CR3. No master exposure or
camera settings transferred. The noisy foliage still needs a separate
detail adjustment.

### Additional neutral checks

Five more CC0 camera RAWs have a separate `--split cross` selection
in `neutral.py`. Use 1183 (Canon EOS 7D), 1430, 1431 and 1432 (Olympus
E-PL6, E-PL7 and XZ-2 photographing IT8 targets outdoors), and 4731
(Sony RX100 II). Manually marked four descending neutral steps on
each unedited original, excluding the endpoints. These are repeated
target types across cameras. Keep this set out of tuning. All five
complete the baseline as-shot, automatic and 15 px picker sequence
through the standard 1800 px RAW path.

## Native visual review at d38d276

The following are crop locations for visual inspection, never inputs to
the renderer. At the pinned revision, run
`matrix.py INPUT OUTPUT --native --edge 8192 --split GROUP --ids ID --sets film adaptive balance`
in a fresh output directory for each group. Each row below uses the same
438×192 RGB crop of the unedited export and all twelve directions (zero
input exposure compensation, six stock defaults, six digital looks at
80%, no Balance on the styled frames). Top-left coordinates are zero based.

| Group | ID | x, y | Inspection |
| --- | --- | --- | --- |
| dev | d2 | 750, 1857 | Daylight eyes, green foliage and white fabric |
| mobile | hp008 | 2823, 1648 | Reflected blue light and backlit skin |
| mobile | hp059 | 1696, 1389 | Dark plaza, eyes and colour speckle |
| scene | 3115 | 1780, 1457 | Sea, breaking waves and grasses |
| mobile | hp109 | 2095, 799 | Mixed indoor light, colour noise around the eyes |
| raw | 6645 | 3045, 1320 | ISO 32000 hedge against sky |
| dev | a1 | 1368, 2346 | Eye against warm studio background |
| dev | e4 | 1151, 1417 | Bright reflection and shadow detail |
| dev | w1 | 1456, 2236 | Warm window light on the face |
| dev | b1 | 1182, 1048 | Neon reflections and mixed colour on skin |

Repeated all ten native exports with the d38d276 harness targeting
`--app ../base/app` at b899d9a. For each row, use its group and ID with
`--native --edge 8192 --sets film` and compare the two result directories
with `audit.py BEFORE AFTER --same film`. All ten unedited RGB hashes and
all 60 default film recipes and RGB hashes matched, covering 902,973,384
styled pixels. This is a decoded 8-bit sRGB PNG check on the CPU. It does
not compare PNG file metadata or opt-in automatic film metering.

Inspected the full frames and verified the native crops against the RGB
exports. Raising dark midtones also reveals single-frame noise on hp059
and hp109. The ISO 32000 example retains strong chroma flecks in every
direction. In a separate failure on 5227 (Nikon D2H), four grey patches
in shade with a sunlit background went from a mean RGB spread of 18.56
as shot to 19.13 under Auto WB, versus 1.34 when picked. Reproduce with
`neutral.py INPUT OUTPUT --native --split proof --ids 5227`. Keep that
camera out of development.

For exposure checks use two fresh runs of
`matrix.py INPUT OUTPUT --native --edge 8192 --ids c4 j2 --sets balance`,
first with `--app ../base/app` at b899d9a, then at d38d276.
`audit.py BEFORE AFTER --endpoints balance` checks all pixels, without a
sampling stride. The two arrays in the output give counts relative to
the identical original for the before and after revisions, respectively.
On the 3000×4500 car image this gave 42,270 new peaks and 4,895,267 new
blacks before, then zero of both. For the warm portrait the corresponding
counts were 829,872 and 249,484 before, both zero after. These are
standalone Balance controls at 85%, without detail or local treatment.

### Auto WB sensitivity on the eight development files

    python app/tests/color/neutral.py ../input ../calibration --stress --app ../base/app

Repeat on each revision in a fresh directory. The unmodified as-shot,
automatic and picker results are unchanged by the additional checks.
Each perturbation starts from the same 1800 px as-shot camera decode.
`stress[].input` records relative temperature, tint and EV. The first ten
trials apply pairs of opposite linear RGB gains along the editor's axes.
The other six shift exposure by ±0.1, ±0.25 and ±0.5 EV before metering.
A shift is made to the decoded input, never to the user's exposure slider.
Positive values may clip at 1. Render the modified input both uncorrected
and after Auto WB. Count a change greater than 0.1 in four-patch mean
spread as an improvement or regression. An abstention retains the input.
These are correlated sensitivity checks, not 128 independent scenes.

| Revision | 80 gain trials, mean | Improved / worse | 48 exposure trials, mean | Improved / worse | Max temperature / tint range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncorrected | 9.411 | — | 5.273 | — | — |
| b899d9a | 7.876 | 68 / 9 | 5.127 | 33 / 14 | 5.3 / 1.7 |
| d38d276 | 8.719 | 33 / 1 | 4.805 | 26 / 0 | 8.8 / 7.7 |

For each camera file measure the range of each editable trim over the
seven exposures including as shot. The final column gives the maximum
over all eight files. The more cautious d38d276 response avoided several
large errors but missed many actual casts and sometimes changed its
recommendation sharply between adjacent exposures.

### Repeated neutral colour in camera files

As-shot RAW metering can use a recurring log chromaticity across multiple
tones when the spatial estimate alone is uncertain. Colour and support
are measured on the unedited 520 px working sample. A second concentrated
colour can veto a majority vote. The extra evidence is confined to Auto WB
and standalone Balance. It does not touch relative trims in saved edits,
manual Kelvin development, JPEG metering or the digital style renderer.

Repeated `neutral.py --stress` on all eight development files. Mean spread
fell from 4.61 at d38d276 to 4.08 on the editor proxies, and from 4.97 to
4.23 on separate `--native` decodes. The 80 controlled gains averaged
7.113 (61 improved, none worse by more than 0.1, largest increase 0.093).
The 48 exposure variants averaged 4.096 (42 improved, none worse). Maximum
temperature and tint spans over a seven-exposure series were 3.2 and 4.2.
The native Pentax went from 5.58 to 2.63, but the Nikon 2238 on warm wood
still scored 12.00 against 1.28 picked. Inspected the four original-size
patches from each camera and the full frames.

Of 27 unmodified non-chart RAW editor proxies in the raw, scene, sensor,
mobile and daylight sets, 25 still abstained. All 27 unedited or corrected
Auto WB renders matched d38d276. Retained camera colour on the two X-T30
frames with a roughly 0.3 stop difference. An earlier variant overreacted
to the buildings and pulled the two skies apart. On this cloud CPU the
median combined estimate took 43 ms against 18 ms for the spatial branch
alone (35 camera files, five calls after warm-up, single-threaded OpenCV,
other checks running). The dedicated metering, RAW balance, adaptive grade
and film exposure suites passed 200 tests.

### Desktop camera controls and additional format checks

    python app/tests/color/interop.py ../input ../wb-1376 --id 1376 --depth 16 --edge 1180 --only base wb_auto wb_pick balance
    python app/tests/color/neutral.py ../input ../indoor --split cube --stress

Repeated the first command at 0423689 for 1376, 2238, 968 and 865. The
desktop and stdio results matched throughout all 16 pairs. Auto WB on
1376 used relative 15.4/8.3 despite no absolute Kelvin calibration.
On 968, abstaining preserved the test's prior +5 temperature adjustment.
Checked each full composition and the visible grey patches after export.
MCP applies the desktop WB controls as parameters. Balance uses the MCP
command that computes its own proposal.

The three `cube` files are successive Canon 6D CR2 test photos of the
same winter-daylight still life in RAW, mRAW and sRAW. Treat the three as
one scene. Record the upper shaded grey, upper lit grey and lower shaded
white faces of the neutral cube separately in `grey_rgb`. Omit the
clipped white face. The 15×15 picker uses the upper lit grey and therefore
does not necessarily neutralise the shaded planes. At 0423689 Auto WB
abstained on all three. Mean channel spreads were 22.14, 23.24 and 22.25
as shot versus 10.75, 8.58 and 9.11 with the picker. Preserve local colour
and assess the fruit, blue bulb and cloth as well as the target.

The additional `matrix.py --split formats` group comprises two views of
a ceiling light (K-70 PEF and DNG) and dense autumn foliage (OM-5 ORF).
All six new CC0 sources decoded successfully through the editor's 1800 px
path. The K-70 DNG has no calibrated Kelvin estimate. The companion OM-5
ORI is outside the product's supported extensions and is excluded.

### Large warm or cool residuals

When an as-shot RAW lacks near-neutrals, require the same direction in
the mean colour, a fifth-power diffuse estimate and local texture with
stable log channel ratios. Reject a second coherent light. Limit this
estimate to half confidence and a partial trim of at most 24 temperature
and 10 tint units. Manual Kelvin and rendered RGB inputs retain their own
paths. Background reading on the statistical assumptions is available in
[Edge-based Color Constancy](https://pubmed.ncbi.nlm.nih.gov/17784594/)
and [On Finding Gray Pixels](https://arxiv.org/abs/1901.03198).

Repeated the preceding cube commands. The three-format mean spread fell
from 22.55 at 06cd218 to 16.03 (9.48 picked) on the editor previews and
from 22.70 as shot to 16.09 with `--native`. The 30 extra gain trials went
from 22.83 to 18.40, with 27 improvements and no regression above 0.1.
All 18 exposure variants improved, with a maximum temperature span of 1.0
and no tint changes across the brackets. The shaded cloth retains some
blue. The 12 desktop and stdio 16-bit pairs at 1180 px matched, including
all three picker results. Reviewed the faces of the cube at actual pixels.

On the eight development charts the original mean remains 4.08. The 80
gain checks averaged 7.09 (62 improved, none worse above 0.1). Of 27
unmodified non-chart development RAWs in the original five groups, only
1955, 3582, hp001, hp049 and hp109 received new Auto WB trims. Inspected
the compositions and portrait crops. Mixed indoor light on hp109 remains
warm and the face in open shade on hp049 remains cool. Run
`matrix.py INPUT OUTPUT --split daylight --ids hp001 hp049 --sets balance adaptive stack`
for the two backlit views. The strong blue light in the sky alone is
insufficient for a reliable local correction on a face.

The median estimator cost on 41 cached 520 px RAW samples, including the
three formats and three cube frames, was 55 ms versus 43 ms before this
fallback (five calls after warm-up, single-threaded OpenCV, cloud CPU,
other checks running). The metering, RAW balance, adaptive grade and film
exposure suites passed 212 tests.

### Additional daylight and shadow controls

    python app/tests/color/matrix.py ../input ../day-shade --split shade --sets balance adaptive stack

Nine further single DNG frames cover reflected sky on glass, a sunset
street, people under patchy light, a cave entrance, a blue bottle in front
of a portrait, shallow water, sunglasses under cloud, a red doorway and
sunlit sculptures. The six remaining DNGs in `shade_check` have burst
prefixes (47L8, 6G7M and c1b1) absent from development. 6G7M is also in
`mobile_check`. A prefix does not establish photographer identity.

Reviewed 135 frames with the 7330b24 renderer. In the backlit hp095
portrait, the high-confidence face sample averaged L* 27.0 originally,
33.9 with Balance, 30.7 with Documentary, 34.7 with Studio and 38.5 with
Balance, detail and Studio. The hp058 group remains unevenly lit, and the
blue bottle in hp090 is in sharper focus than the person. A warm cast
in the shadow of hp095 coexists with a cool sky. Assuming all outdoor
shadows require warming would also affect the rock and red doorway.

For the preceding white balance change, also matched 11 camera files
between 06cd218 and 7330b24 with `--sets balance adaptive stack` (1955,
3582, hp001, hp049, hp109, all cube and formats cases). The 66 standalone
directions matched exactly. Checking all 1100 px output samples with
`audit.py BEFORE AFTER --same adaptive --endpoints balance balance_detail balance_auto_cinema balance_auto_studio`
found no new white or black endpoints at 7330b24 in those four treatments.

### Repeated lighting and open shade

    python app/tests/color/matrix.py ../input ../open --split open_shade --sets balance adaptive stack
    python app/tests/color/matrix.py ../input ../pairs --split series --sets balance adaptive stack

Both groups use the full 20171106 release of the same Google HDR+
dataset, under the same photo terms as above. The 24 unmerged DNG
frames use different bursts from the curated subset. The 20 open_shade
development files include portraits under trees, a white canopy, an
overhang and open sky, plus snow, stone and strongly coloured light.
The other four files are two series. Treat them as correlated captures.
mp096 and mp014 are patio groups 17 minutes apart. mp057 and mp043 are
sunset portraits about 4 minutes apart. Their crops and poses differ.

Rendered 360 frames with the 7330b24 colour code. In the patio series
Balance chose shadows 18.8 on the wide view and 54.0 on the closer one.
The high confidence face sample went from L* 7.7 to 10.5 in the wide
composition, and 9.8 to 17.6 in the closer composition. The corresponding
sunset changes were 17.7 to 26.3 and 20.3 to 28.7. The brightest 15%
of foreground pixels in mp096 were darker than those in mp014, despite
similar broad outdoor highlights. Check shadow detail and noise directly
before treating a near-black subject like the other backlit portraits.

### Exposure changes before metering

```bash
for ev in -.5 -.25 -.1 0 .1 .25 .5; do
  python app/tests/color/matrix.py ../input "../old/$ev" --app ../base/app --split series --sets balance adaptive --input-ev "$ev" --edge 720
  python app/tests/color/matrix.py ../input "../new/$ev" --split series --sets balance adaptive --input-ev "$ev" --edge 720
done
python app/tests/color/audit.py ../old ../new --series
```

Use the same test harness with both app checkouts. This multiplies the
1800 px editor decode in linear light and clips at one *before* analysis.
It simulates a light change, including loss of highlight information.
It cannot simulate changes to the sensor noise or more captured photons.
Even the zero step must specify `--input-ev 0` to use the same decode.
The original high-confidence skin regions are for measurements only.
A fresh document drives the automatic controls and the six digital
directions at each level. All directions start at the same exposure and
use their own rendering pass. No Balance or detail edit precedes them.

The report checks the same base RGB and exposure levels, then tracks
mean L* over the same visible skin sample, including the face. It needs
at least 100 such samples. The earlier `--sets bracket` test instead moves
the user's exposure slider and keeps the original as a reference.
Repeating with `--split open_shade --ids mp026 mp028 mp087` adds three
particularly dark subjects. Keep each output set in a fresh directory.

### Recoverable dark subjects

In deep shade, measure the spread that survives a small spatial average
within the foreground. Compare it to the residual noise, and compare
subject to ambient brightness with the sRGB transfer offset restored.
Only the strength of the existing global fill changes. No spatial mask
is applied to the pixels by this meter.

Replayed the two commands above against 287a9d3. Seven unmerged photos,
seven decoded exposure levels, Balance and six independent directions
gave 343 edited renders per version. All 294 adjacent skin-lightness
steps stayed positive in both versions. The minimum step was +0.13 then
+0.15 L*. Across the seven subjects the median within-series range of
the proposed shadows slider fell from 22.7 to 3.9 points, maximum
37.7 to 5.8. The largest adjacent Balance change on any subject fell
from 3.93 to 1.46 L*. A full-pixel endpoint check of these 720 px
renders found zero new peaks and zero new blacks in both versions.

At 1100 px without synthetic shifts, patio shadows now measured 50.5
and 55.7. The wide-view face sample in Balance went from L* 10.45 to
14.82 and the closer sample from 17.61 to 17.88. The man in green in
mp026 went from 9.05 to 12.96. The shadows remain dark. Reviewed these
crops across all seven input levels and compared the original, Balance,
Studio and the combination with detail. An earlier variant based on
absolute tonal spread was unstable across exposure changes in mp026.
The dedicated suites passed 220 tests, including flat and noisy
silhouettes, narrow regions, transparent pixels and two preview scales.

### Preview metering and native endpoints

`matrix.py --native` directly meters the native image. To test the other
important path, apply the patch measured on the 1800 px editor decode to
the full-resolution photo. This keeps one JSON per photo and no images.

    python app/tests/color/native_balance.py ../input ../prior --app ../old/app --ids mp026 mp028 hp102 hp109 3115
    python app/tests/color/native_balance.py ../input ../test --ids mp026 mp028 hp102 hp109 3115

Check that size, source SHA-256 and the unedited peak-plane hash agree
on both runs. For every pixel count a **new peak** when max(R,G,B)
reaches the maximum code from below, or a **new black** when the same
maximum reaches zero from above. Round the rendered sRGB at 8 and 16
bits as for opaque PNG. This tests the renderer before encoding. It does
not detect a second clipped channel on an already clipped pixel. The
first peak uses zero-based x,y. Add `--detail` separately to include
the editor's detail proposal. Full development RAW selection:

    python app/tests/color/native_balance.py ../input ../native --split raw scene sensor mobile daylight cube formats shade open_shade series

On 8d598b2, Balance at 85 with no detail produced 3, 2, 8, 3 and 2 new
8-bit peaks on the five IDs above, 15 in total at 16 bits. These are
very small highlights or isolated coloured pixels that a resized
preview can miss. The affected regions include the backlit strands in
hp102, a noisy edge in hp109, and the distant building in 3115.

For a reduced RAW only, test each measured reflection at up to +1/3
stop, preserving its channel ratios. The extension rises smoothly from
zero at a linear peak of 0.75 to a third stop at 0.90. It affects only
the shoulder, with the larger search bound reserved for strong fill.
The proposed exposure, WB, shadows, vibrance and contrast stay identical.
A quarter stop still rounded to 255 on hp102. Relaxing the headroom to
0.8% also missed hp109 and mp028. This is a finite safety margin, not a
guarantee that a preview contains every colour of the full demosaic.

Across the 66 RAWs above (936,007,672 native pixels), new peaks fell
from 18 to 0 at 8 bits and from 15 to 0 at 16 bits. New blacks remained
zero. The median rolloff change was +1.9 slider points, 13 patches
stayed identical and the largest change was +14.1 on hp102. The first
five cases also passed the standalone script against 8d598b2 with
matching original peak hashes. Inspected native crops at the failures
and at the brightest areas of 1142, hp091, mp014, hp049 and mp037.
For the five failures the sampled mean absolute RGB change was at most
0.18 of an 8-bit level. Every fourth pixel in both axes was measured.
Below a prior peak of 170 the sampled RGB was unchanged. The bright
strands, ripples and tree edges are still visible. A featureless blown
lamp in the source stays featureless. Dedicated tests now pass 227 cases.

Through `interop.py --depth 8 --canvas preview --only base balance`
on the same five failures, add `balance_auto_studio` to the selection
on mp026 and hp102. All 12 desktop versus MCP stdio export pairs
matched exactly, including all five patches from the independent meter
run. Mean absolute edit drift from the fitted preview to the resized
native Balance export ranged from 0.135 to 0.739 levels on a 255 scale.

The combination adds detail before the Studio grade. Relative to base
there were 204 new black and 4 new peak pixels in mp026, and 1 and 2
in hp102. Replaying the patch with sharpness off or checking Balance
alone gave 0 and 0 on both. Studio itself added no endpoint to the
sharpened result. The detail pass is outside this change.

### Available light, silhouettes and direct sun

    python app/tests/color/matrix.py ../input ../day --split midday --input-ev 0 --edge 720 --sets balance adaptive
    python app/tests/color/native_balance.py ../input ../day-native --split midday

The 20 additional development DNGs are first unmerged frames from
distinct bursts in the same Google 20171106 dataset, CC BY-SA 4.0.
Their prefixes exclude the mobile_check and shade_check groups. The
split includes two people against blue sky (dp007), a lakeside
silhouette (dp008), direct light on stone (dp035, dp187), mixed
indoor light (dp061, dp089, dp092), two views of the same valley
eleven minutes apart (dp105, dp106), strong backlight (dp086, dp087,
dp107), a shaded restaurant and much brighter street (dp124, dp125),
a flare (dp146), colour reflected by parasols (dp147) and hard light
from one side (dp158). Capture times need not correspond to local noon.
The supplied previews in the dataset gallery are not comparison targets.

At 130df3d, all 160 previews rendered and the 20 native Balance pairs
(242,214,080 pixels) contained zero added peaks or blacks at both depths.
The 15 pairwise mean differences for six directions at 80% ranged from
5.44 to 19.53 RGB levels across the set. Visual review showed the limits
of this aggregate. The shaded faces in dp086 and dp087 remained hard
to read in all six grades. The restaurant portrait in dp124 stayed too
dark. Studio and Silver on dp158 differed by only 1.96 levels on average.

See [RAW display and exposure controls](RAW_DISPLAY.md) for the
subsequent tests on these sources.

See [CPU film exposure checks](FILM_METER.md) for the opt-in meter,
one-sided crops and the two exposure sweeps.

## Private integration checkpoint, 2026-12-29

Branch `codex/color-auto-style` starts at
`b899d9abd5ae024f27b568a0deecf615eace9135`.
The final product code is `f7693acc0941540a788e98eb0648002daa72d89a`.
The following handoff commit changes only this record. No UI, main or
release candidate was changed. For a previous integration snapshot,
review its diff to the product SHA before selecting revisions. The last
two code commits are independent of each other on c9611d5.

* `61e0743bcd613fc4aad0f027c65ccb103ad1a9cb` restores shadow separation.
  See [RAW display](RAW_DISPLAY.md). In addition to the ten 16-bit
  comparisons, native 4208 × 3120 mp014 8-bit desktop and stdio exports
  matched for unedited, Documentary 100 and Studio 100. Fitted Studio
  preview remained different by 2.38 mean RGB levels at comparison size.
* `f7693acc0941540a788e98eb0648002daa72d89a` changes the opt-in CPU
  film meter. See [partial results](FILM_METER.md). The 11 outstanding
  inputs are vp129, vp140, vp146, vp148, vp151, vp152, pr57266, pr60117,
  pr61227, pr62836 and pr63940. No new full suite, Windows, GPU or
  independent visual acceptance run was completed on this checkpoint.
  Private visual books at d38d276 and 8d3678a remain historical records.

Work stopped at the owner's request. No background run remains. For a
later authorized resumption use separate local inputs from sources.csv,
fresh output directories and the recorded comparison baselines. Restore
this exact source with `git worktree add --detach ../colour-resume f7693acc0941540a788e98eb0648002daa72d89a`.
Linux checks used CPU, Qt offscreen, OMP_NUM_THREADS=1 and a local
libGLESv2 compatibility library, with no runtime or image files in Git.

Open issue for later review: a small crop can change inferred subject
coverage and therefore global fill. On b3c18f6 logic at 512 px, mp096
lost the rightmost 2% and shifted by 3.62 mean absolute L* on the
coincident subject area. A stone sculpture in dp035 received subject
confidence. The proposed fill changes were not landed. Reproduce with
`python app/tests/color/light_fields.py ../input ../crop-check --ids mp096 dp035 dp085 dp008 dp105 --edge 512 --images`.
The unlit sunset figures in pr62836 remain dark. Extreme ISO colour
noise and proxy versus native differences remain visible. The automatic
WB issue on Nikon 5227 in the first book has no new independent retest.
