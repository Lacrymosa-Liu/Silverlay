# Hair reconstruction — 0.9 Alpha 2 development target

This work targets the image quality of the second alpha. Version strings, Windows distribution, update channel and release status are unchanged. See [Shared vision](shared-vision.md) for source setup and measurements before this iteration. The immediate comparison base is cdc18ed.

## Rendering

- The existing six-class and hair-specific local models supply material and ownership evidence. No new weights, runtime packages or online service are needed. There is no trained multitask prediction head in this implementation.
- Each subject has one source-space structure map. It combines the refined matte, a sign-invariant double-angle direction field, coherence, interruptions, transverse strands, existing reflections and sparse support. A detected scalp part is projected with the actual pixel centres of the original and the analysis crop. Low support by itself never enables scalp fill.
- Five pairs of tangent samples separate genuine fibres from interruptions at two scales. The signed corrections to lightness are stored in 1/128 L* increments. The same source profile is sampled by the temporary proof, the editable preview and camera-size tiles. The bounded cache retains at most four maps of at most 960 by 960 cells, about 57 MiB of packed planes in the worst case. No rendered RGB or document is kept by this cache.
- The editable preview and export still search native pixels for crossings, colour and lock detail. Local prior changes count toward the correction so a previously removed line is less likely to reappear with reversed contrast. Lustre follows the real light band, rolls off strong peaks and checks RGB headroom. Manual dye preserves more of the illuminant on the crest. Root balance alone skips the new analysis.
- Face and background traces share semantic evidence and ownership safeguards with the portrait pipeline. They retain their own surface-specific line and donor checks. Face-side additions require a narrow crossing on supported cheek skin away from the eyes. Backdrop additions test independent intersecting arcs or a continuous taper anchored to a lock. Pixels already reconstructed on these surfaces are kept out of the final colour and grooming contribution. Geometry, manual brushes and recoveries stay separate.
- The optional hair_trace OpenCL kernel and the CPU reference use the same five offsets and 1/32-pixel donor interpolation. Device failure returns to the CPU implementation. Only the transient 704-pixel Qt overlay can skip the second native strand search. It is replaced before editing. A full-resolution render always runs the normal detail path.

## Development comparisons

Windows x64, CPython 3.12.15, OpenCV 4.12.0, NumPy 2.2.6, PySide6 offscreen, NVIDIA GeForce RTX 4060 Laptop GPU, driver 610.62. The matching native library was taken from the Windows tree 4a5d564. These are local development measurements on existing JPEGs with unknown prior processing. No held-out images, blind ratings or comparison with a commercial renderer were used.

Run from app with a private development manifest and a fresh output directory for each version.

```text
python -m tests.vision_benchmark MANIFEST OUTPUT --dev-sources --ids 01-studio-smile 02-window 03-golden-hair 04-outdoor-smile 06-dusk 07-neon-profile 09-dual 12-natural-front 13-natural-close 16-double-studio --intent cover --scope primary --strengths 50 92 --edge 1200 --keep
```

Each hair-disabled render was pixel-identical across the two versions. For fit_toggle, downsample each 8-bit sRGB result to 460 pixels on the long edge with area averaging. Compare Lab L* with the same recipe's hair-disabled result. Use nonoverlapping owned hair at 230/255 or higher, with over 80% support after reduction. Entries are percentages of that person's core showing |ΔL*| above 3. This measures the size of the visible intervention. It does not measure retouching quality.

| Development case | 50 before | 50 after | 92 before | 92 after |
| --- | ---: | ---: | ---: | ---: |
| 01-studio-smile | 1.42 | 7.91 | 4.45 | 14.17 |
| 02-window | 1.02 | 1.25 | 2.11 | 2.96 |
| 03-golden-hair | 0.24 | 3.47 | 1.08 | 7.59 |
| 04-outdoor-smile | 1.73 | 7.20 | 4.01 | 13.53 |
| 06-dusk | 0.08 | 0.79 | 0.33 | 2.79 |
| 07-neon-profile | 0.00 | 0.20 | 0.10 | 1.40 |
| 09-dual | 1.67 | 3.78 | 5.01 | 8.62 |
| 12-natural-front | 0.23 | 2.07 | 1.05 | 7.16 |
| 13-natural-close | 2.49 | 4.60 | 3.96 | 7.39 |
| 16-double-studio | 0.00 | 0.62 | 0.00 | 2.64 |
| Median across photos | 0.63 | 2.77 | 1.60 | 7.28 |

The side-lit locks on 01 and the crown on 04 show stronger separation. In 02 and 07 the differences are much more subdued, especially at strength 50. In 09 and 16 the second person's high-confidence hair core contained 11,976 and 16,672 pixels respectively. Both cores had zero change when only the primary subject's hair switch was enabled at either strength. Hair outside those cores was examined visually. Fine edge hairs can remain, particularly around low contrast and occlusion.

### Stray hair

Fourteen credited development cases from the [flyaway manifests](flyaways/) were used, with their existing removal and protection annotations. IDs were 125, 169, 190, 137, 174, 211, 244, 210, 213, 221, 07, 23, 46 and 50. Run the background and skin tools in that order on the first detection, each at 100 on a 2000-pixel long-edge preview, with the other faces protected. Resample the projected centre lines with the existing flyaway_measure sampling convention and count a hit if any channel moves by more than 0.5/255.

- The 96 removal lines had 3,536 of 5,784 sampled points touched at baseline and 3,891 after the change. A hit measures coverage only. This is a 6.1 percentage point improvement before rounding the endpoints.
- Gains were concentrated in three photos. The diagonal cheek strand on 125 went from 6/47 to 40/47, the fading tip on 211 from 0/65 to 61/65, and the bright crossing on 244 from 0/221 to 128/221. Short ends remain near some protection boundaries.
- All 3,003 points on the 48 protected lines and all feature-protection masks had zero hits. Three of 59 wider keep boxes already had 532 changed pixels altogether. The change did not increase this count. The three affected photos had matching CPU and GPU outputs on the checked trace passes.

### Desktop and MCP parity

Actual Qt and stdio MCP exported 8-bit sRGB PNG with cover, per_photo, shape 74, defined makeup 100, all scene and portrait switches, single-person scope. Source, effective settings, analysis, decoded dimensions, ICC apart from its creation timestamp and RGB were compared. On 01, detection 0 at strength 92 exported at 3000 × 1688. On 09, detection 1 at 50 exported at 3000 × 4500. Both had zero differing RGB pixels. Whole file hashes differ with the ICC timestamp.

For timing, run a fresh process with `python -m tests.vision_latency PHOTO --device gpu` on 01. Both measurements below start after opening. The first pass applies cover 92 and the adjustment changes strength to 65. Values are seconds from that action, including the overlay in the total. No fallback was reported.

| Run | First proof | First editable | Adjustment proof | Adjustment editable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4.349 | 9.928 | 0.724 | 6.262 |
| 2 | 4.475 | 10.039 | 0.678 | 6.296 |

Model setup and the editable pass still take several seconds. A proof cannot be sampled or exported as the final result.

### Regression scope

The GPU selection passed 935 tests with `--capture=sys` and the Windows desktop self-test passed 83 checks. A first run using pytest file-descriptor capture terminated with Windows 0xc0000008 during MediaPipe segmenter creation. The same GPU selection completed after switching capture mode. A focused CPU follow-up including the fit metric passed 35 checks with one GPU-only skip. The wider CPU selection had 1,382 passes, 10 skips and one failure in the short-window film contact button visibility test. That failure also reproduced on the unchanged cdc18ed worktree. These selections overlap.

## Image sources

See [prior credits](shared-vision.md#development-photo-credits) and the flyaway CSV files for source URLs, credits, licensing and hashes. Additional portrait cases were [04 by oktavianus mulyadi](https://unsplash.com/photos/X0JVDIOqCEA) and [06 by Arnab De](https://unsplash.com/photos/WYwNK-zW7u4) under the [Unsplash license](https://unsplash.com/license), and [12 by Roberto Hund](https://www.pexels.com/photo/serious-asian-woman-looking-at-camera-5317540/) under the [Pexels license](https://www.pexels.com/license/).

Comparison crops use [125 by Apsora Tripura](https://commons.wikimedia.org/wiki/File:Apsora_Tripura.jpg) and [244 by Petervonfelbert](https://commons.wikimedia.org/wiki/File:Marica_Bodro%C5%BEi%C4%87,.jpg) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), plus [211 by Mario A. P.](https://commons.wikimedia.org/wiki/File:Answering_in_Premios_Forque.jpg) under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The private comparison shows crops, resizing and retouching with the same respective licenses. Photos remain outside the code license and repository. Publicity clearances were not independently checked.
