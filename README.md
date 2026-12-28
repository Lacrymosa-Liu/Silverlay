<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**Make portraits look their best. Keep the edit yours.**

Silverlay is a free, open-source desktop photo editor built around portrait retouching. Start with an automatic edit, refine skin, facial features, hair and light to your taste, then give the whole shoot a consistent colour. Everything in the editing engine runs on your computer.

[中文](README.zh-CN.md) · [Windows installation](docs/INSTALL.md) · [Portrait guide](docs/RETOUCH.md)

![Window-lit portrait before and after Silverlay](docs/media/portrait-window.jpg)

*Window-light portrait · photograph by [Hongwei FAN](https://unsplash.com/photos/q09L6bHRdYo). Actual Silverlay development-build output; no external image generation or manual Photoshop retouch. [Render notes and image credit](docs/media/portrait-finishing.md).*

## Six film looks. One click away.

Portra 400, Pro 400H, Gold 200, Vision3 250D and 500T, and Provia 100F. These editable film looks use actual film-response simulation and corresponding print profiles, not just colour filters. Choose one directly from the main editor, or open the Film tab for six live previews of your current photograph.

![Six film presets on the same photograph](docs/media/film-six-looks.jpg)

*Actual output on the same photograph by [Hongwei FAN](https://unsplash.com/photos/q09L6bHRdYo). The portrait, exposure, and composition are unchanged outside the preset's own film response. [Film preview validation](docs/validation/film-home-entry.md).*

## A first pass that you can actually use

Choose a direction, from a refined everyday portrait to a more expressive look. Set the overall intensity and facial shaping independently, see the changes immediately, then adjust individual controls. The automatic edit considers the original lighting, skin, makeup and face rather than applying identical adjustments to every image.

- **Skin and features:** balance complexion, soften distracting marks, retain fine detail, refine facial contours, eyes and lips, or leave shaping off.
- **Hair:** local flyaway cleanup, hair-part filling, directional shine, smoothing and hair colour. Results vary with the source and the visibility of individual strands.
- **Light and colour:** RAW development, curves, HSL, colour grading, film looks and your own LUTs.

## From one portrait to an entire shoot

[![Silverlay desktop editor with a photo, colour controls and filmstrip](docs/media/editor.png)](docs/media/survey.png)

Open JPEGs or RAW photographs, pick your favourites, and keep the edit non-destructive. Synchronise light and colour across selected shots while keeping individual portrait adjustments separate. Export JPEG, PNG or TIFF. For client work, generate an offline proof gallery and bring the selection and notes back into the project.

[Workflow walkthrough](docs/WORKFLOW.md) · [Client proofing](docs/media/client.png) · [More presets](examples/README.md)

## Your photos, your computer

No subscription or cloud account is required for local editing. Silverlay's portrait models and image processing run on-device. For people who work with AI agents, an optional MCP interface lets an assistant edit a saved project and return editable parameters, rather than a flattened image. A connected cloud assistant may receive its tool responses or previews.

[Connect an AI assistant](docs/MCP.md) · [Privacy](SECURITY.md)

## Try the beta

Silverlay is in active development. The portraits above are results from the **0.7.1 development version**, not a claim that every photo gets the same result. The downloadable Windows package below is an earlier verified beta snapshot, while the latest portrait improvements are in source development.

[Windows beta package](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) · [Installation & checksums](docs/INSTALL.md) · [Build from source](docs/BUILD.md) · [Changes](CHANGELOG.md)

[Contribute](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
