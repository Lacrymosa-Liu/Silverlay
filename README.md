<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**An open-source AI photo editor**

Retouch portraits, develop RAW files and colour grade a whole shoot on your computer. Ask an assistant like Codex for a first pass, then open the result in Silverlay and fine-tune the same sliders yourself.

[**Download for Windows x64**](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip)　[Install](docs/INSTALL.md)　[Connect an AI assistant](docs/MCP.md)　[简体中文](README.zh-CN.md)

[![A portrait in a white shawl, before and after the Winter Light grade. The cooler edit lifts the midtones. The strip below shows the settings used.](docs/media/winter-en.jpg)](docs/media/winter.md)

Photo by [Rondell Melling](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/) · Canon EOS 5D Mark III, 85 mm. Silverlay graded the right frame via MCP with skin and shape controls off. [Get the Winter Light preset](docs/media/winter.md)

## Start with one face

Drop in a portrait, press `E` to edit, select a face and press `D` for a closer look. Keep shaping at zero if you want to preserve facial proportions. Adjust skin texture, soften shadows under the eyes or clean up a stray hair. Press `Y` and drag the divider across the cheek to check how much fine texture remains.

[Skin texture](docs/media/skin.png) · [Flyaways and hair colour](docs/media/hair.png) · [Portrait guide](docs/RETOUCH.md) · [More presets](examples/README.md)

## Carry the grade across a shoot

Start with RAW white balance, curves, HSL and colour grading. Add a film response or a LUT of your own. Select the other frames from the same scene, press `Ctrl+Shift+S` and sync only light and colour. Each person keeps their own skin and facial adjustments.

[![Silverlay desktop editor with colour curves and a filmstrip of the shoot](docs/media/editor.png)](docs/media/survey.png)

[Compare three frames](docs/media/survey.png) · [32-second landscape workflow](docs/media/workflow.mp4) · [RAW performance notes](docs/validation/README.md)

## Give an AI assistant the first pass

Connect an MCP client and try a brief like this one.

> Open the project I just saved. The white shawl in the first portrait looks a little yellow. Cool it down and lift the shadows. Keep the knit texture and leave facial proportions alone. Show me the comparison and wait for my approval before saving a new project copy.

Save with `Ctrl+S` and give the assistant the full path to the `.qystudio` file. It reads the saved project in a separate session. Open the new copy in Silverlay to refine the edit. Your original project and source files stay intact.

Silverlay runs its image processing and portrait models locally. You can edit without a subscription or an AI assistant. If you connect a cloud assistant, its provider may receive previews and tool responses.

[Set up MCP and batch editing](docs/MCP.md) · [Photo privacy](SECURITY.md)

## Pick frames and deliver

Press `P` to keep a frame or `X` to reject it. Filter by rating and colour, check RAW + JPEG pairs, then export a batch as JPEG, PNG or TIFF. For client work, share an offline proof gallery and import the selection file your client sends back to review notes beside each original.

[From import to handoff](docs/WORKFLOW.md) · [Client gallery](docs/media/client.png)

## Get started

**0.7.1 Beta 1** · Windows x64 · Simplified Chinese interface · Unsigned build

Sign in to GitHub with repository access to download the ZIP. [Verify and extract it](docs/INSTALL.md), run `Install.cmd` with an internet connection for the first setup, then launch `Silverlay.exe`. The Windows build has run under Wine 11. Testing on physical Windows hardware is still pending.

[Build from source](docs/BUILD.md) · [Changes](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [Third-party licenses](THIRD_PARTY_NOTICES.md)
