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
