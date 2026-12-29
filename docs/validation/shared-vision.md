# Shared vision development check

Base 6a02f542a20fb1fab4b85cdedc30bbd6fa64244e, Silverlay 0.8.0 Beta 1 source. All images and outputs stay in a private QA directory. The desktop tests use the native Windows x64 pixel library from the matching 4a5d564 Windows tree. Tests ran on Windows with CPython 3.12.15, the installed Silverlay runtime packages, OpenCV 4.12.0, NumPy 2.2.6, CPU rendering and Qt offscreen. No new runtime package or model is required. Candidate model experiments are documented in [vision-models.md](../vision-models.md).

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
| 09-dual | 11,976 | 0 / 0 | 543 / 965 |
| 16-double-studio | 16,672 | 0 / 0 | 1,772 / 2,349 |

In a separate native MCP check on 09-dual, select the right person (index 1), use cover 50, shape 74, per_photo, makeup defined 100, all scene options enabled, then compare against the same recipe with its active hair strengths set to zero. The left half contained 90,128 changed pixels at baseline (any one-code change counts), and zero after the change. The right half still contained 100,210 changed pixels. These results apply to this composition.

### Desktop and stdio MCP

Qt export and actual stdio MCP used identical source, person, cover, per_photo, shape 74, makeup defined 100, automatic subject, all scene and hair options enabled, all_people false. PNG was native 8-bit sRGB. The patches, effective settings, portrait state and measurements matched. PNG byte hashes can differ because of the generated ICC timestamp.

| Photo | Selected index | Strength | Native size | Differing RGB pixels |
| --- | ---: | ---: | --- | ---: |
| 01-studio-smile | 0 | 92 | 3000 × 1688 | 0 |
| 09-dual | 1 | 50 | 3000 × 4500 | 0 |
| 16-double-studio | 1 | 92 | 2880 × 3840 | 0 |

### Speed and remaining gaps

An isolated CPU pass used four OpenCV threads, 1800px previews and cover 92 on the first detected person. Initial planning excludes decode and face detection. Repeat planning is the median of strengths 50, 75 and 92, without drawing. Rendering is a separate call. Each cold measurement is a single observation on this host.

| Photo | Initial planning old / new, s | Repeat planning new, ms | Preview render old / new, s |
| --- | ---: | ---: | ---: |
| 01-studio-smile | 0.834 / 3.679 | 47 | 3.242 / 7.896 |
| 09-dual | 0.589 / 2.189 | 17 | 1.985 / 2.019 |
| 16-double-studio | 0.645 / 2.098 | 48 | 2.440 / 2.396 |

Fine-line detection now limits convolutions to the candidate extent plus a 12-pixel halo. Expensive first-pass exterior and skin traces and the silk reconstruction still dominate close-ups. The observed repeat planning latency does not describe total slider latency. The near-profile and windblown examples 07 and 15 remain unconfirmed. Their automatic hair processing is skipped. Some crossing fibres and wisps remain visible at native resolution. Judge future changes on matched crops, including highlight texture and unselected people.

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
