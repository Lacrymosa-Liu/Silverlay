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
