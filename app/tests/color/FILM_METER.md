# CPU film exposure checks

The six stock presets leave automatic exposure **off**. These checks exercise
the optional meter before the independent film EV trim. Run from the project
root with the private local inputs described in [the colour roster](README.md).

    splits="dev raw scene sensor mobile daylight cube formats shade open_shade series midday variety community"
    python app/tests/color/film_meter.py ../input ../before --split $splits --app ../dd744d5/app
    python app/tests/color/film_meter.py ../input ../after --split $splits --reference ../before

For each verified source, decode the editor proxy at 1800 px and pass the
unmodified linear RGB to the CPU meter. The programme checks the image
dimensions and pre-meter pixel digest before comparing two versions.
Each crop removes a strip along **one** edge without stretching the remainder.
At each percentage, take the largest absolute change of the four positions
per image. The median, p90 and maximum below are across photographs.
Each separate exposure sweep uses 21 points from −1 to +1 EV. One retains
linear values above white like the global exposure slider. The other clips
each channel to simulate saturated input. These calculations measure the
effective exposure entering the stock. They do not measure print brightness
or certify colour accuracy.

At dd744d5 on the 137 development photos, both sweeps had 2,740 positive
steps with a minimum of +0.03336 EV. Replaying bp037, mp057, w1 and pr63940
against the same version gave identical input hashes and meter readings.

| Strip | Median absolute EV | p90 | Maximum | Source |
| --- | ---: | ---: | ---: | --- |
| 0.5% | .0022 | .0118 | .0916 | bp037 |
| 1% | .0030 | .0137 | .1176 | bp037 |
| 2% | .0046 | .0245 | .1312 | bp037 |
| 4% | .0076 | .0472 | .1916 | hp009 |

The largest 2% changes also included bp013 (.1185), hp009 (.1132) and
pr63940 (.0879). The position of a bright window or reflection near an
edge can materially change the available highlight budget. Compare the
resulting images as well as the table. A completely unresponsive meter
could score well on crop consistency and badly on actual exposure.

## Fix for lights crossing a percentile boundary

For opt-in CPU AE, integrate rank intervals in log luminance and measure
the RMS peak over the brightest 0.4% with a gentle reduction near the
edges. The broad-window check still sees the entire frame. Neither the
default six profiles nor their print, grain or glow response changed.

At shutdown 126 of the 137 input pairs had completed with identical
linear hashes. On these same 126, maximum absolute shifts before and
after at 0.5%, 1%, 2%, 4% were .0916 → .0165, .1176 → .0280,
.1312 → .0552, .1916 → .1203 EV. The 2% p90 fell from .0245 to .0223.
The median at 2% rose from .0046 to .0047 and at 4% from .0072 to
.0100 EV. The largest uncropped change was .2086 EV on hp009.
Both sweeps preserved all 2,520 positive steps each, minimum +.03355 EV.
Treat this as a partial development comparison. No holdout run was made.

Only mp057 completed the six-stock image comparison at 1024 px,
as-shot WB and zero input EV before shutdown. The six unmetered images
matched exactly. Metered exposure rose from +.215 to +.421 EV without
new white peaks versus the earlier metered renders. The shadowed face
remained dark. Twelve focused tests passed, including a light crossing
0.2%, 3% and 50% area one pixel at a time and all six manual EV trims.
