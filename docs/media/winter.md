# Winter Light · 冬光

[Preset · 下载预设](winter.qypreset)　[Photograph · 摄影师原发布页](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/)　[English plate · 英文图版](winter-en.jpg)

![Rondell Melling 拍摄的白披肩人像。对照左侧发布照片和右侧调色结果，看白披肩的纹理、头发的暖色与天空的冷调。](winter-zh.jpg)

## 看披肩，再看脸

这张照片已经有摄影师自己的暖色调。想让它更像冬日的散射光，可以先让披肩的白回到偏冷的色调，再看肤色和发色是否还自然。这一版把阴影提亮，压低高光，用曲线拉开中间调，再单独降低黄色的饱和度。整张照片只动了光线与色彩。

1. 在 [Rondell Melling 的照片页](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/)下载 1280 × 853 的 JPEG。示例采用该尺寸的发布版本，并非相机 RAW。
2. 打开 [winter.qypreset](winter.qypreset)，点击 **Download raw file**，保留文件扩展名。预设单独提供，Windows 测试包内没有这张照片和预设。
3. 把照片拖进 Silverlay，按 `E`。在预设库导入「冬光 · Winter Light」，应用光线与色彩两组。按 `Y` 拖动分割线，对比针织纹理、发丝和人物面部。
4. 要保留更多暖色，把色温微调从 −48 往 0 拉。在其他照片上使用时先检查曝光，固定预设会替换所选组内的值。

## Start with the shawl, then check the skin

The photographer’s published JPEG already has a warm palette. For a winter light study, use the white knit as a reference. Cool the frame, lift the midtones and ease back yellow saturation. Check the warmth of the hair and the texture of the shawl against the cooler sky.

1. Get the 1280 × 853 JPEG from [Rondell Melling on Pixabay](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/). The starting point is the published photograph, not a camera RAW file.
2. Open [winter.qypreset](winter.qypreset) and choose **Download raw file**. Keep the extension. The source and preset are separate from the Windows beta package.
3. Drag the JPEG into Silverlay and press `E`. Import **冬光 · Winter Light** in the preset library, apply the light and colour groups, then press `Y` to compare the two versions.
4. Move temperature from −48 toward 0 for a warmer result. Check exposure on other photographs. This fixed preset replaces the values in the selected groups.

## The edit · 调色记录

| Control · 调整项 | Value · 数值 |
|---|---|
| Exposure · 曝光 | +0.18 EV |
| Shadows / highlights · 阴影 / 高光 | +27 / −44 |
| Highlight roll-off · 高光过渡 | 42 |
| Temperature / tint · 色温微调 / 色调 | −48 / +6 |
| Vibrance · 自然饱和度 | −7 |
| Shadow wheel · 阴影色轮 | 211° / 15 |
| Highlight wheel · 高光色轮 | 219° / 8 |
| RGB curve and HSL · 曲线与分色参数 | [Five control points and four colour bands · 五个控制点与四个色段](winter.qypreset) |

Silverlay 0.7.1 rendered the right frame locally via [MCP](../MCP.md). The session used `open_photo`, `set_parameters`, `export_photo` and `save_preset`. The export was an sRGB JPEG at quality 96. The comparison layout adds labels, settings and a curve plot. Skin, shape and hair tools were off.

右图来自 Silverlay 0.7.1 的本机 MCP 会话，输出为质量 96 的 sRGB JPEG。程序同时保存了光线与色彩预设。图版加入标题、设置与曲线图，未使用生成式改图、磨皮、塑形或头发处理。人像工具效果请看[肤质](skin-zh.png)与[发丝](hair-zh.png)实拍对照。

## Photography · 摄影与许可

**[Rondell Melling](https://pixabay.com/users/rondellmelling-57942/) · [Pixabay 837156](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/)**  
Canon EOS 5D Mark III · EF 85 mm f/1.2L II USM · f/5.6 · 1/80 s · ISO 100

The [Pixabay Content License](https://pixabay.com/service/license-summary/) and [terms](https://pixabay.com/service/terms/) apply to the photograph separately from the code license. The photographer states on her profile that model releases are on file. The photograph appears in an instructional comparison. Neither the photographer nor the subject is presented as endorsing Silverlay. Please obtain the source from the photographer’s page.

照片依照 Pixabay 的内容许可及条款用于调色教学，与软件源码的 GPL 许可分开。摄影师在个人主页声明其照片均有模特授权。这项展示不代表摄影师或模特为 Silverlay 代言。仓库仅附教程图版和预设，照片请从摄影师发布页获取。
