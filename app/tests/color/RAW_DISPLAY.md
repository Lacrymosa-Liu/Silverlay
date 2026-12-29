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
