<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**Retouch portraits. Deliver the whole shoot. All on your computer.**

[**Download for Windows x64**](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) · [简体中文](README.zh-CN.md) · [Watch the 32-second workflow](docs/media/workflow.mp4)

[![Two real portrait details, before and after. Fine hairs fade across the forehead. The curl shifts from copper to violet while the highlights follow the strands.](docs/media/portrait-details.jpg)](docs/media/hair.png)

*Two real photographs, matching crops in each pair. Pro5 vn and Jeremy Royan via Pexels. [Settings and credits](docs/media/README.md).*

Silverlay is an open-source desktop editor for independent portrait photographers and small studios. Pick frames, finish a set and bring back client notes in one project. No editing subscription required.

## Keep control of the details

**Clean up a strand without flattening the hairline.** Adjust flyaways on skin and in the background separately. In the first pair, a faint trace remains near the roots at maximum strength. In the second, follow the bright sweep across the curl after the colour change. [Inspect skin texture](docs/media/skin.png) · [Check the hair edge](docs/media/edge.png).

**Share the light, keep each face individual.** Finish one frame and sync only light and colour. Keep skin, shape and makeup editable for each person. Compare the set [side by side](docs/media/survey.png) before exporting. Originals stay separate from your edits.

## Two picks. One note. The right original.

The client opens a single offline HTML gallery, chooses two frames and adds a note to the second. They download the selection file and send it back. Import it to see the matched filenames and note before confirming.

[![Silverlay matches two returned picks to their original filenames and attaches the note to frame 002.](docs/media/reply.png)](docs/media/client.png)

[See the client’s view](docs/media/client.png) · [Follow the handoff](docs/WORKFLOW.md)

## Try it on a copy

**Beta 1 · Simplified Chinese interface · Unsigned Windows x64 build.** The Windows app was exercised under Wine 11. Physical Windows and RTX 4060 Laptop testing are still pending.

1. [Download the Windows ZIP](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) while signed into an account with repository access. [Verify and extract it](docs/INSTALL.md). Run `Install.cmd` once with an internet connection, then `Silverlay.exe`.
2. Drop in a portrait you have permission to edit. Press `E`, choose **头发 → 去碎发** (Hair → Flyaways) and move **人物区域** (skin area). Press `Y` to compare. The bundled landscapes are for testing sync and delivery.
3. Select more frames, choose **同步到选中** and tick only light and colour. Save with `Ctrl+S` before export.

[Setup and hardware](docs/INSTALL.md) · [Portrait guide](docs/RETOUCH.md) · [Test evidence and limits](docs/validation/README.md) · [Privacy](SECURITY.md)

[Build](docs/BUILD.md) · [Batch & MCP](docs/MCP.md) · [Changes](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [Other licenses](THIRD_PARTY_NOTICES.md)
