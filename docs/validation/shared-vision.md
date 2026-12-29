# Shared vision development check

Base 6a02f542a20fb1fab4b85cdedc30bbd6fa64244e, Silverlay 0.8.0 Beta 1 source. All images and outputs stay in a private QA directory. The desktop tests use the native Windows x64 pixel library from the matching 4a5d564 Windows tree. Tests ran on Windows with CPython 3.12.15, the installed Silverlay runtime packages, OpenCV 4.12.0, NumPy 2.2.6, CPU and OpenCL rendering and Qt offscreen. No new runtime package or model is required. Candidate model experiments are documented in [vision-models.md](../vision-models.md).

## What changed

The existing six-channel segmenter supplies background, hair, body skin, face skin, clothing and other/accessory confidence. Coverage is the fraction of samples above 172/255 in each channel, so the totals can fall below one. Brightness and chroma are omitted for fewer than 40 confident pixels. Existing combined skin and scene grading measurements remain available. The scene cache holds up to 16 scalar reports. The segmenter and hair support caches still own the masks.

When the primary detector misses a person, up to two unassigned face-skin regions can suggest a second look. The landmark model must agree across two distinct crops. A region alone never becomes a face. Retained neighbours protect both skin and hair, even when the hair option is turned off. The profile on the right in 16-double-studio now has 478 landmarks, with automatic shape disabled by the pose guard.

Full portrait suggestions with hair enabled use separate checks for the part, skin flyaways, exterior flyaways and finishing. The finishing mask supplies local median and P90 luminance for that person. Hair-only mode can run with facial treatment off. A missing face, incomplete group or unavailable repair cannot trigger a new global hair pass. The legacy global hair sliders remain manual, and existing settings can still be visible on older recipes. Manual dye and geometry stay independent. Automatic edits do not replace the base skin renderer, strand reconstruction or flyaway detectors.

## Reproduce a private comparison

From the app directory, use a local manifest in the format accepted by tests.portrait_benchmark. Alternatively use --dev-sources with a dedicated, credited development-only sources.json and files named ID.jpg. The tool verifies SHA-256 and rejects mixed evaluation splits. Keep inputs and the new output directory outside the repository.

```text
python -m tests.vision_benchmark MANIFEST OUTPUT --dev-sources --ids 09-dual 16-double-studio --intent cover --scope both --strengths 50 92 --edge 1200 --keep
```

The default pair keeps photographic grading, detail and shape off to isolate the hair switch. Read each sheet left to right as original, hair off and hair on. Use --edge 0 for native sRGB PNG readback and --full for light, scene, detail and shape. Independent geometric head windows can include a neighbour. The additional owned_toggle metric uses nonoverlapping hair cores at confidence 230/255 or above, at render resolution. Missing evidence is reported as null. These are diagnostics, not aesthetic ratings.

| Development photo | Second person's core pixels | Peak delta, first person only at 50 / 92 | Second person's pixels changing by >2 codes, all people at 50 / 92 |
| --- | ---: | ---: | ---: |
| 09-dual | 11,976 | 0 / 0 | 548 / 973 |
| 16-double-studio | 16,672 | 0 / 0 | 1,894 / 2,505 |

In a separate native MCP check on 09-dual, select the right person (index 1), use cover 50, shape 74, per_photo, makeup defined 100, all scene options enabled, then compare against the same recipe with its active hair strengths set to zero. The left half contained 90,128 changed pixels at baseline (any one-code change counts), and zero after the change. The right half still contained 100,354 changed pixels. These results apply to this composition.

### Desktop and stdio MCP

Qt export and actual stdio MCP used identical source, person, cover, per_photo, shape 74, makeup defined 100, automatic subject, all scene and hair options enabled, all_people false. PNG was native 8-bit sRGB. The patches, effective settings, portrait state and measurements matched. PNG byte hashes can differ because of the generated ICC timestamp.

| Photo | Selected index | Strength | Native size | Differing RGB pixels |
| --- | ---: | ---: | --- | ---: |
| 01-studio-smile | 0 | 92 | 3000 × 1688 | 0 |
| 07-neon-profile | 0 | 92 | 3000 × 4500 | 0 |
| 09-dual | 1 | 50 | 3000 × 4500 | 0 |
| 16-double-studio | 1 | 92 | 2880 × 3840 | 0 |

### Historical CPU baseline at d833d32

An isolated CPU pass used four OpenCV threads, 1800px previews and cover 92 on the first detected person. Initial planning excludes decode and face detection. Repeat planning is the median of strengths 50, 75 and 92, without drawing. Rendering is a separate call. Each cold measurement is a single observation on this host.

| Photo | Initial planning old / new, s | Repeat planning new, ms | Preview render old / new, s |
| --- | ---: | ---: | ---: |
| 01-studio-smile | 0.834 / 3.679 | 47 | 3.242 / 7.896 |
| 09-dual | 0.589 / 2.189 | 17 | 1.985 / 2.019 |
| 16-double-studio | 0.645 / 2.098 | 48 | 2.440 / 2.396 |

Fine-line detection now limits convolutions to the candidate extent plus a 12-pixel halo. Expensive first-pass exterior and skin traces and the silk reconstruction still dominate close-ups. The observed repeat planning latency does not describe total slider latency. At this revision the near-profile and windblown examples 07 and 15 were still unconfirmed. Some crossing fibres and wisps remain visible at native resolution. Judge future changes on matched crops, including highlight texture and unselected people.

## Per-person texture and profile recovery

At matched settings, an interior crop uses two 5 × 5 and 17 × 17 structure tensors, at a face width of up to 320 pixels. Confidence in both tensors weights their angular disagreement. Small distributed departures drive silk. Larger transverse outliers independently drive strand cleanup. Low-confidence rims and detached heads do not contribute. When an unassigned detached mass exists, automatic lustre is withheld because the manual light mask can extend beyond the grooming region. Exterior and skin flyaway removal still require independent line tracing and donor checks. The same bounded preview cache now retains strand donors when needed.

For example, at cover 92 the two people in 16-double-studio received silk 46.2 / 79.1 and strand 24.1 / 70.7. On 01-studio-smile the settings were 66.6 / 43.0. A native crop still shows some long crossing hairs, despite improved control over the amount of work applied. These examples do not establish a rate of successful retouching.

When all three original search scales collapse onto one square for an undetected solo face, use a tighter crop and a shifted second observation. On the 16-image development set, detection increased from 13 to 14 images and 15 to 16 faces. All previous boxes and landmarks were unchanged. The additional 07 profile has a 478-point mesh. The pose guard blocks automatic reshaping in all five tested directions. 05 and 15 still have no confirmed mesh and receive no automatic portrait pass. The second crop on 07 added about 22 ms with cached segmentation.

## GPU and preview behavior

The existing GPU switch controls the new optional PyOpenCL paths. Face lighting batches fields sharing one coordinate grid. The interior pass votes across eight directions, samples two bands along curved locks and predicts local relief. Large flyaway searches retain OpenCV filters and the CPU fit while OpenCL ranks and suppresses duplicate candidates. Small areas, unsupported devices and failed kernels use the CPU. Program compilation is lazy and adds first-use latency. The application does not require CUDA or new weights.

The CPU search runs in blocks of 65,536 sites. Two independent padded silk tiles can execute together within the existing 1,382,400-pixel tile budget. Only the caller checks UI cancellation. New analysis supersedes old preview jobs and thumbnail work yields to the main image. An eligible large fit view briefly shows a 704-pixel display overlay. The normal 1800-pixel preview then replaces it. The overlay never enters the histogram, pixel sampler, export or edit history. Native zoom, alpha and mask inspection bypass it.

RTX 4060 Laptop GPU, Windows driver 610.62. With the new GPU paths enabled, Qt and stdio MCP again produced identical RGB8 output on 01 and 09 using the options in the desktop table. Comparing GPU export to the same revision's CPU export, 01 had a single pixel differing by one code among 5,064,000. All 13,500,000 pixels on 09 matched. No device fallback was recorded. Results on other devices may differ.

### Measuring the wait

From the app directory, run one fresh process per pass with the same unmodified portrait. The harness uses an isolated catalogue and a temporary local copy of the input. It reports the assigned device, actual GPU calls, errors, time to the display overlay and time until the final preview can be edited. GPU call counts alone cannot measure speed.

```text
python -m tests.vision_latency PHOTO --device gpu
python -m tests.vision_latency PHOTO --device cpu
```

On 01-studio-smile, 3000 × 1688 sRGB input, cover 92 then 65, shape 74, per-photo look, defined makeup 100 and all five edit groups enabled. Qt was offscreen at 1320 × 860. The clock starts after opening the image and choosing the settings. The overlay time ends when the UI accepts the proof. The ready time includes both passes and ends when the current revision is editable. The OS driver cache was not cleared. The four rows are individual runs in execution order.

| Device | Open, s | First proof, s | First ready, s | Adjust proof, s | Adjust ready, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU | 3.116 | 4.493 | 10.197 | 1.157 | 6.992 |
| CPU | 2.551 | 5.219 | 11.798 | 1.173 | 9.320 |
| CPU | 2.663 | 4.567 | 11.364 | 1.261 | 8.506 |
| GPU | 3.797 | 4.638 | 10.801 | 1.281 | 7.658 |

The two GPU processes recorded 33 device operations during initial application and 27 during adjustment, with no fallback. The CPU processes recorded zero. On this example the average first ready time fell by about 9% and adjustment by 18% compared with the same code on CPU. The first proof benefits mostly from the two display passes. Device setup takes additional time on open. Two runs per device on one machine cannot predict performance on other systems.

For comparison, before these changes at d833d32, two offscreen Qt runs on 01 with the existing GPU setting enabled took 16.828 and 13.203 s to first editable preview, then 11.422 and 12.125 s for the strength change. That build had no intermediate proof, computed different automatic hair amounts and was tested under varying system load. The difference includes CPU work scheduling and algorithm changes.

### Regression coverage

On this Windows host the related CPU selection passed 1,075 checks and skipped five device tests. An overlapping OpenCL selection passed 321 checks, including the five device tests and the Qt preview tests. The desktop self-test completed 83 checks. These selections do not constitute a full release certification.

## Development photo credits

Sources are existing development JPEGs with unknown prior camera or editorial processing. No model releases were independently verified. These photos and generated crops are excluded from the repository and its code license.

- [01-studio-smile](https://unsplash.com/photos/5V6takmtNUM) by Vitaly Gariev, [terms](https://unsplash.com/license)
- [02-window](https://unsplash.com/photos/q09L6bHRdYo) by Hongwei FAN, [terms](https://unsplash.com/license)
- [03-golden-hair](https://unsplash.com/photos/j_F2GrvnVt0) by oktavianus mulyadi, [terms](https://unsplash.com/license)
- [07-neon-profile](https://unsplash.com/photos/vTO-QK-wbQo) by oktavianus mulyadi, [terms](https://unsplash.com/license)
- [09-dual](https://unsplash.com/photos/w05W2YkKSU8) by simas Mo, [terms](https://unsplash.com/license)
- [13-natural-close](https://www.pexels.com/photo/close-up-shot-of-a-woman-s-face-10617538/) by cottonbro studio, [terms](https://www.pexels.com/license/)
- [15-wind](https://www.pexels.com/photo/portrait-of-woman-with-long-hair-20201115/) by Toàn Đỗ Công, [terms](https://www.pexels.com/license/)
- [16-double-studio](https://www.pexels.com/photo/two-young-elegant-women-posing-in-studio-19601328/) by Tran Nhu Tuan, [terms](https://www.pexels.com/license/)
