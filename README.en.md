<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

[简体中文](README.md) · **English**

**Silverlay is a free, open-source, local-first photo editor for portrait retouching, film-inspired colour, and everyday photography.** Compare six film looks on your own photographs, refine skin, features and hair for each person, then carry the colour through a whole shoot. Your originals stay intact and you can return to the settings later.

[**Download Silverlay 0.8.0 Beta 1 · Windows x64**](https://github.com/Lacrymosa-Liu/Silverlay/archive/4a5d56456245a4edfcb50f9e3a318f0129e44f69.zip) · [Install and verify](docs/INSTALL.md#english) · [0.8 source](https://github.com/Lacrymosa-Liu/Silverlay/tree/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e) · [Build guide](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/BUILD.md) · [Changes](CHANGELOG.md)

This public beta is available to everyone. The first installation needs Internet access. After setup, you can edit offline without a subscription or cloud account. The Windows build is unsigned. Try a copy of a photo and inspect the export before using it for client work.

![Silverlay 0.8 in Chinese, showing the import and project controls and six illustrated film rolls](docs/media/welcome-080.png)

[First edit](#first-edit) · [Six film looks](#six-film-looks) · [Portraits and hair](#portraits-and-hair) · [Light and colour](#light-and-colour) · [Deliver a shoot](#deliver-a-shoot) · [Shortcuts](#shortcuts)

## First edit

Choose a portrait with visible eyes, hair and skin texture. A window-lit face with one cheek in shadow and a bright background is a useful starting point for judging skin tone and highlights together.

1. **Import the original.** Click **导入照片** or drag in a JPEG or supported RAW file. A normal import leaves the colour treatment alone. To start with film, choose **选择照片预览六款胶片** and pick one of your own pictures.
2. **Set the light.** Choose **光色校正** under **智能**, then refine exposure, highlights and shadows in **光线**. Check the shadow side of the face first, then look for detail in bright skin and white clothing.
3. **Select the person.** Preview a suggested look and adjust overall intensity and shaping separately. For a skin edit that keeps the original proportions, set shaping to zero, enable **保留原妆** to keep the makeup, and open **分项微调** to refine individual groups.
4. **Inspect the detail.** Use `D` to inspect the face, `Y` for the before/after divider and `Z` for native pixels. Check eyelids, hairline and the edge of the jaw against the background. Wait for the full preview to finish before judging fine texture.
5. **Save and export.** Press `Ctrl+S` to save the project, then `Ctrl+Shift+E` to export. Inspect one full-size sRGB JPEG before applying the edit across the shoot.

## Six film looks

The start screen draws the six rolls itself. Drop one photo on a roll to try it and undo once to return to the original. Dropping multiple files or a folder simply imports them. In the editor, open **胶片** to compare all six previews on the current frame.

| Film | Start with | What to compare |
| --- | --- | --- |
| **Portra 400** | Window light, light makeup, close portraits | Skin warmth and the transition into highlights |
| **Pro 400H** | Pale clothing, foliage, natural light | Whites and the prominence of greens |
| **Gold 200** | Afternoon street scenes and candid portraits | Colour separation between warm sunlight and shade |
| **Vision3 250D** | Daylight exteriors with a wide tonal range | Layers of sky, buildings and subject |
| **Vision3 500T** | Shop windows, neon and mixed indoor light | Warm and cool light on skin in shadow |
| **Provia 100F** | Landscapes, travel and colourful clothing | Rich colours and fine edges |

The presets simulate film response. Negatives can use a print profile, while Provia 100F follows a direct slide scan. Adjust strength, grain, halation and other controls after choosing a look. Choosing a film directly replaces the current creative filter and retains manual colour and portrait edits. A film-only sync keeps each target's existing filter and LUT.

## Portraits and hair

| Area | How to approach it |
| --- | --- |
| Skin and light | Adjust smoothing, texture, small blemishes, redness and shine separately. Zoom in for pores, then fit the photo to compare the face, neck and hands. |
| Features and makeup | Refine contour, brows, eyes, nose and lips. Trim the two eyes independently and select **保留原唇色** to keep the original lip colour. In a group, select the person first. |
| Profiles and obstructions | Shaping depends on visible landmarks. If one eye is hidden, the editor only adjusts the other independently when the evidence is reliable. Check glasses, fringe and fingers, or turn shaping off. |
| Flyaways | Adjust the person and the background separately. Review individual candidates in a selected area, trace missed strands by hand or brush back the original hair where needed. |
| Part and texture | Fill a visible part using neighbouring hair, then refine smoothness and shine along the direction of growth. Leave a little scalp visible. Check curls, tips and reflections. Part fill can be unavailable when the part is unclear. |

You can override the recommendation or choose **通用 · 不分型** to skip automatic classification. The [portrait guide](docs/RETOUCH.md) covers the controls and what to inspect.

## Light and colour

Set RAW white balance and exposure, then fine-tune curves, HSL, colour grading or a custom LUT. Under **滤镜 → 自适应调色**, six digital grades adapt to the brightness and colour distribution of the current photograph. Choose from airy daylight, natural documentary, warm retro, cinematic teal and gold, studio portrait and cool silver.

For a backlit series, try **自然纪实** first, then compare the skin tones with Portra 400. A RAW preview and the full-resolution decode can differ in shadow noise and individual hairs. Open the finished file to check both.

## Deliver a shoot

- **Cull.** Rate, flag and colour-label in the library. Select two to four frames and press `C` to compare. Assisted culling can flag focus, exposure and near duplicates. Choose the expression yourself.
- **Sync.** Keep your finished image active, Ctrl-click other thumbnails and choose **同步到选中**. For shots under the same lighting, transfer only light and colour. Leave portrait groups unchecked to retain individual face adjustments.
- **Try a batch.** Fixed presets transfer values. Adaptive presets recalculate eligible edits on each subject. **仅处理已试修** limits the batch to reviewed photos. You can undo the most recent sync or batch retouch. Files already exported stay on disk.
- **Collect client picks.** Generate an offline HTML proof book. Clients can select frames, add notes and send back the downloaded `.slpick.json` file. Import it in the original project and review the matches. Anyone with the HTML can extract the embedded previews.
- **Export.** Check framing, dimensions and filenames for each shot. JPEG is 8-bit. PNG and TIFF support 8 or 16 bits. Choose an ICC profile, limit the long edge, add sequence numbers for duplicate names or use anonymous numbering to hide original filenames.

[Full workflow](docs/WORKFLOW.md) · [Seven importable presets](examples/README.md)

## Shortcuts

| Action | Keys |
| --- | --- |
| Import photos / folder | `Ctrl+O` / `Ctrl+Shift+O` |
| Library / edit / compare frames | `G` / `E` / `C` |
| Inspect face / native pixels / fit | `D` / `Z` / `F` |
| Hold for original / before and after / move divider | `\` / `Y` / `[` and `]` |
| Find tools / focus view | `Ctrl+F` / `F11` |
| Undo / redo | `Ctrl+Z` / `Ctrl+Shift+Z` |
| Save project / single-photo recipe | `Ctrl+S` / `Ctrl+Alt+S` |
| Sync selection / export | `Ctrl+Shift+S` / `Ctrl+Shift+E` |

Drag a parameter label to adjust it, hold `Shift` for smaller steps or double-click the label to reset.

## Local editing and privacy

A `.qystudio` project holds the shoot. A `.qingying.json` recipe stores a single edit. Keep your originals, external LUTs and work folder together. Review metadata before sharing. Recipes, projects and proof records can reveal paths, face landmarks and notes.

The desktop editor works independently. For automation, use the batch command line or a trusted MCP client to open saved projects and recipes. A remote assistant may receive previews and tool responses. See the [privacy notes](SECURITY.md) for setup downloads and third-party usage metrics.

[Batch and MCP](docs/MCP.md) · [0.8 integration notes and known limits](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/validation/integration-0.8.md) · [Contribute](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
