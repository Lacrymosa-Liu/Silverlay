# Natural finish: visible artistic polish and film recipes

The first visual matrix was judged too subtle. This revision distinguishes
natural-looking photography from weak retouching. It uses the existing local
renderer, more deliberate (editable) geometry vectors at high shaping strength,
stronger localized blemish/under-eye/face-light work, and per-direction
surface/contrast targets. The source's face and scene are measured; a stronger
effect is not an automatic attempt to replicate the original proportions.
At lower strengths, the original fitted direction remains available.

## Visual evaluation

- Five real source portraits (frontal, partial-profile, bright outdoor,
  mature and masculine presentation) rendered at equal 1500px size, including
  two manual exploratory intensity matrices and final automatic output.
  Final examples used strength 100, shape 94, makeup 82. Normal-size full
  frames as well as close-ups were reviewed. The effect is appreciably stronger
  than the first round, including the partial-profile case previously skipped.
- Local treatment options remain independent of optional color and scene
  treatment. Four feminine and four masculine style directions were rendered
  from identical sources; artistic choices are visibly differentiated.
  Direct colors and film are not conflated. This is a product-development
  visual review, not a representative user trial.
- Shape zero, obstructed anatomy, and low confidence do not force geometry;
  explicit original-style and no-makeup options are retained. The selected
  intensity, color and scene scopes can all be edited.

## Real film recipes

Six starting points materialize the existing film/paper response parameters:
Portra 400, Pro 400H, Gold 200, Vision3 250D + Kodak 2383,
Vision3 500T + Kodak 2383, and Provia 100F direct. Available in the smart
filter and film panels, and from the existing MCP list_film_profiles result.
Selecting a film recipe replaces the digital creative-filter layer, preserving
the user's manual color and portrait adjustments. Grain/halation remain
editable and low by default. These are actual response simulations, not claims
of identical scans of physical film.

## Verification

- 244 targeted cloud regression tests passed; 98 additional desktop workflow
  and adaptive preset checks passed (one skipped). Cloud uses the isolated
  MediaPipe compatibility environment described in round 1.
- Actual Windows GUI selected all relevant portrait and film controls, with
  pinned MediaPipe 1.2.3 and RTX 4060 Laptop OpenCL color calls (no fallbacks).
  At strength 100 / shape 94 / defined makeup 82 the preview settled in 3.53 s
  for one 1500px portrait. Actual stdio MCP and GUI parameter patch and exported
  JPEG RGB deltas were identical (0 mean / 0 maximum). 
- Six film recipe exports from real Windows film response engine completed
  in 1.80–1.95 s each on the same proxy photo and were visually inspected.
  The final integrated desktop and MCP Portra 400 exports also had zero RGB
  pixel delta. The existing installed app was not changed.
- All source photos are separately retained under their recorded licenses;
  no stock images, private images or generated QA image outputs are committed.

Not a release: important remaining work includes broader poster-quality
samples at native resolution, actual target-user judgment, preserving complex
hair and group-edge quality in stronger edits, and formal distribution tests.
