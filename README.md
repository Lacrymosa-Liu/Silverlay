<h1><img src="app/qingying/assets/silverlay.svg" width="38" alt=""> Silverlay</h1>

**A local-first photography workstation for Windows.** Cull a shoot, fine-tune one frame, sync selected adjustments and bring client picks back to the originals.

**面向摄影师的本地优先开源工作站。** 从筛片、精修、批量交付到客户选片回传，在同一份项目中完成。

[中文说明](README.zh-CN.md) · [Windows 安装 / Install](docs/INSTALL.md) · [32.5 秒实录 / Watch the workflow](docs/media/workflow.mp4) · [实测记录 / Test results](docs/validation/README.md)

![Silverlay desktop comparing two states of a summer photograph. Dragging the divider reveals the unedited frame on the left.](docs/media/compare.png)

*Beta 1 · 0.7.1 · Simplified Chinese interface · Windows x64 target.* The screenshot is from the running Qt editor on Linux. [Windows application running under Wine 11](docs/media/wine/compare.png).

## From a shoot to a shortlist

| Step | What you can do |
| --- | --- |
| [Pick](docs/media/library.png) | Rate, label, flag and compare frames. Inspect focus, blink and near-duplicate suggestions. Review XMP marks and RAW + JPEG pairs. |
| [Develop](docs/media/editor.png) | Adjust RAW white balance, exposure, curves, HSL, colour grading and detail. Apply a matching lens correction, film response or a local LUT. |
| [Retouch](docs/RETOUCH.md) | Work on each detected person. Adjust skin tone and texture, facial proportions, makeup, body, hair shape and colour. Refine locally with masks, repair and liquify. |
| [Sync](docs/media/survey.png) | Select which parameter groups to transfer. Save presets or let an adaptive preset recalculate eligible portrait edits. Review warnings before delivery. |
| [Deliver](docs/media/client.png) | Export JPEG, PNG or TIFF. Create one HTML proof gallery. Clients pick frames and add notes in a browser, then send a small file back for [review](docs/media/reply.png). |

The project points to your files. It keeps adjustments and selections separately, so you can change a treatment without replacing the photograph. Back up your originals, project, linked LUTs and local proof records together.

## Try Beta 1

1. From the [release assets](https://github.com/Lacrymosa-Liu/Silverlay/releases), choose the **Windows x64 Setup ZIP** and `SHA256SUMS.txt` when available. Verify the archive and extract it to a short, writable folder. The build is unsigned.
2. Run `Install.cmd` once. It retrieves about 231 MB of pinned dependencies and checks their hashes. After setup, launch `Silverlay.exe` or `Start.cmd`. Local editing and proof generation work offline.
3. Drop the two [sample photographs](samples/photos/) into the gallery. Press `P` to flag one, then `E` to edit. Move **曝光** (exposure) and press `Y` for a split view. Save with `Ctrl+S`. [Follow the full walkthrough](docs/WORKFLOW.md).

**Hardware.** Target a 64-bit Windows 10 or 11 PC. For RAW testing, start with 16 GB of memory, a 1366 × 768 or larger desktop and 3 GB free for setup, plus room for photos and exports. These are planning estimates. A discrete GPU is optional. Only some operations use OpenCL.

**From source.** Windows users can run `Install.cmd` and `Start.cmd` from a clean checkout. Developers with 64-bit CPython 3.12 can use `Setup.cmd` instead. See [build and test instructions](docs/BUILD.md) for the native launcher, CPU library, Linux environment and release archives.

## Judge the output

[![Two matching crops of the same EOS R50 capture before and after light and colour sync.](docs/media/summer.jpg)](docs/media/summer.jpg)

The two views are different crops of one Canon EOS R50 photograph. The recording uses 12 study frames derived from two camera files. [See the sources, settings and finished JPEGs](docs/media/README.md).

| [Skin](docs/media/skin.png) | [Hair](docs/media/hair.png) | [Edges](docs/media/edge.png) |
| --- | --- | --- |
| [![Skin texture at two matched crops, with makeup off](docs/media/skin.png)](docs/media/skin.png) | [![Face flyaways, a visible part and hair tint](docs/media/hair.png)](docs/media/hair.png) | [![A soft strand against a light background, with controls](docs/media/edge.png)](docs/media/edge.png) |

Look at the cheek highlight, the bright spot near the part and the small hairs at the edge. Strong corrections can lose texture, and a difficult region may stay unchanged. Open the plates at full size. These details show local effects only.

## What the tests cover

- Windows x64 binaries ran under **Wine 11 on Linux** with a Chinese path, a Fujifilm X-T30 RAF and a Canon EOS R50 CR3. Physical Windows, calibrated displays and the RTX 4060 Laptop GPU remain untested.
- A separate Linux CPU run exported 116 JPEGs at 960 px. **84 needed review** during development. The [measurement notes](docs/validation/README.md) separate this workload from RAW timings, test counts and visual checks.
- The working colour pipeline is based on sRGB. Display P3 and Adobe RGB output cannot recover colour already clipped in processing. Large inputs are capped at 60 megapixels. Automatic face, style and hair decisions can be wrong.
- Review the [privacy notes](SECURITY.md) before working with clients. The included models process images locally. MediaPipe's notice describes possible usage metrics. A connected MCP client can relay data according to its own settings.

## Project

Beta 1 is feature-frozen. Next up for verification are physical Windows and GPU measurements, a wider RAW and portrait test set, and more reliable handling of difficult hair boundaries. These are priorities for a future build.

[Release notes](CHANGELOG.md) · [Batch & MCP](docs/MCP.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Application code is available under [GPL-3.0-or-later](LICENSE). Model files, data tables, typefaces and photographs have separate terms. Editing a photograph with Silverlay does not change its ownership.
