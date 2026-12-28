# Natural-looking portrait polish: round 1

Prototype, not a completed release. Adds an independent Natural portrait intent
(`natural`, UI 自然上镜). It retains the commercial local portrait solver,
keeps shaping intensity independent and retains stronger local blemish,
under-eye and midface work while reducing diffuse smoothing and automatic
background grade. The ordinary commercial, bridal and editorial modes are unchanged.

## Evidence

- Baseline: main f5260e77b9a6f9b0340c62ed3d27eb510c63ed01.
- Eight different stock photographs rendered at equal 1500-pixel long edge
  from the source, comparing original, original commercial default and
  multiple experimental Natural directions. Four detailed matrices visually
  inspected. Photos retained separately; no stock images are added to this branch.
- Example options: light strength 75 / shape 40 / soft makeup 40;
  polished 95 / shape 82 / soft makeup 70; strong 100 / shape 94 /
  defined makeup 82. Profiles were manually chosen for comparison, not inferred identities.
- In the frontal smile sample, commercial default skin smoothing 57 and jaw width
  -4.7; Natural strong skin smoothing 32.3, skin detail 98.6 and jaw width -16.5.
  The edited face is more deliberately shaped, with more visible residual texture.
  Actual artistic preference remains subjective. Side-lit/profile and partially
  cropped faces can still show substantially less change. Mature and male
  profile choices also need additional style tuning.
- 239 targeted regression checks passed (natural finish, finish meter,
  studio portrait, portrait guardrails).
- Actual Qt desktop and actual stdio MCP export matched exactly for one same
  source with explicit natural polished options: identical parameter patches
  and zero RGB pixel delta in JPEG. Both detected a real face.
- Cloud-only Linux test: the pinned MediaPipe 1.2.3 binary aborted on CPU-count
  discovery in this container. Isolated compatibility MediaPipe 0.10.21 and
  protobuf 4.25.x used the same hash-verified face models; production
  requirements unchanged. Physical Windows candidate verification pending.
- 3000×1688 full-source export also completed with the new intent.
- Current visual evaluation is author-side observation, not a representative
  consumer trial. Research can guide selectable style directions but cannot
  prove preferences for individual faces or demographic groups.

## Next

Improve visually weak profile/partial-face outputs without forcing a frontal
shape projection onto them. Validate per-person group treatment, full-resolution
texture and hair edges on Windows. Then compare genuinely different non-film
color grades and film-engine presets with matched portrait treatment.

## Windows verification (same round)

- Candidate source blobs verified and copied to an isolated test folder; the installed application was not changed. The portable Python runtime automatically imports its installed package at startup, so the test explicitly removed that cached package before loading the candidate and verified the candidate import path.
- Physical RTX 4060 Laptop GPU: OpenCL device recognized, two GPU color calls, no fallbacks reported. MediaPipe pinned 1.2.3 ran successfully.
- Actual desktop natural polished render on one 1500px image took 3.67 seconds from request through settled preview. Real stdio MCP with identical options produced the same editable parameter patch and exact exported JPEG RGB values (mean/max delta 0). Both identified the real face. Closed cleanly.
- Cloud group tests: two separate two-person sample photos at 1800px detected both faces and generated one additional-person report each. Full source 3000×1688 test passed. This does not establish complete group-edge or Windows installation/release validation.

