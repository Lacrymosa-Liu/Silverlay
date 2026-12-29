# Silverlay 0.8.0 · Beta 1

2026-12-29 · `0.8.0-beta.1` · [中文首页](README.md) · [English](README.en.md) · [安装与校验](docs/INSTALL.md) · [整合记录](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/validation/integration-0.8.md)

本次私有测试版把新版编辑器、人像精修、去碎发、发质与发缝、光色处理合到同一版本。Windows x64 安装包使用独立目录，首次安装需要联网。

| 更新 | What changed |
| --- | --- |
| 首页保留六卷自绘胶片，导入自己的照片即可试片。小窗口也能使用局部放大与前后对照。 | Six illustrated films on the start screen, photo-based previews after import and zoomed comparisons in compact windows. |
| 按可见五官限制自动塑形，保留手动眼部微调和原唇色选择。 | Visibility-aware portrait adjustments respect manual eye trims and the original lip colour setting. |
| 区分人物与背景的碎发，改进框选候选、发缝填充、发束柔顺与交叉处的颜色保护。 | Separate subject and background flyaway controls, refined candidate review, part fill and colour protection around crossing strands. |
| 更新 RAW 光色校正、六种自适应调色与可选胶片测光。 | RAW balance, six adaptive grades and optional film metering. |
| 支持只同步胶片、整批撤销与重做、同名文件预警和匿名序号。 | Film-only sync, batch undo and redo, duplicate-name checks and anonymous numbering. |

# Silverlay 0.7.1 · Beta 1

**First test release candidate · 首个测试候选版**  
2026-12-27 · `v0.7.1-beta.1` · [Screens and output](docs/media/README.md) · [Validation](docs/validation/README.md)

This is the first distribution under the Silverlay name in this repository. It brings together work from earlier development snapshots. Internal version numbers do not imply a sequence of public releases.

本仓库首次以 Silverlay 名义整理测试版本，包含历史研发成果。此前的内部版本号不表示已经公开发布。

## Included · 本版包含

- **Library** — multi-frame comparisons, ratings, flags, colour labels, RAW + JPEG pairing, XMP mark review and relinking by file content.  
  **图库**　多片对照、星级、旗标、色标、同拍配对、XMP 标记核对和原片重新关联。
- **Develop** — RAW temperature, exposure and tone, channel curves, colour grading, lens corrections for supported profiles, film tables and detail processing.  
  **显影**　RAW 色温、曝光与明暗、分通道曲线、色彩分级、受支持镜头校正、胶片响应和画质处理。
- **Retouch** — per-person controls for skin, light, shape and makeup. Local appearance suggestions can be overridden. Separate face and background flyaway sliders, hairline, part fill, crown and sides, hair surface controls, tint and local restoration.  
  **精修**　逐人控制皮肤、光影、比例和妆感，可覆盖本机风格建议。新增的头发调整包括人物与背景分区去碎发、发际线、发缝、颅顶与两侧发量、发质、染色和局部擦回。
- **Workflow** — keep the last rendered image visible during relevant updates, group sync, adaptive presets, queued export with recovery, single-file client proofs, selection review and local automation.  
  **工作流**　相关调整更新时保留之前的清晰画面。支持分组同步、适配预设、导出队列恢复、离线选片册、回传核对与本机自动化。

## Release preparation · 发行整理

- Identified changed external LUT inputs before using saved edits for delivery. Keep the original LUT with the project and review warnings. The earlier development package is superseded.
- Replaced redistribution-restricted test inputs with two metadata-free CC0 landscape derivatives. Adjusted the sample benchmark to expect no faces on landscapes. External portrait tests remain available when their fixtures are present.
- Kept the Windows runtime out of the archive. Setup fetches hash-locked inputs. The launcher and CPU library can be rebuilt from the included sources. Removed path-dependent preferred image bases from the CPU library build while retaining address randomization.
- Isolated the release tree from research materials, private project history, source photographs and unverified prototypes.

保存过的项目在交付前会核对外部 LUT 的变化。随包测试图改成两张无 EXIF 的 CC0 风景衍生图，对应测试允许正常的零人脸结果。外部肖像测试在样片可用时保留。安装包由本机获取锁定依赖，两个原生文件均可从随附源码构建。发行目录独立于内部研发历史、私人项目、原始人像和未验证原型。

## Known limits · 仍需验证

Automatic retouching needs human review. Dark or intersecting strands, veils, occlusions, strongly turned heads and sparse hair can produce no change or a partial result. Highlight texture can soften at high strength. Physical Windows, GPU performance, high-DPI displays and a wider range of camera files remain open. The manual and automatic steps included here are frozen. Automatic grey-hair correction is excluded.

自动调整需要人工确认。深色或交叉发丝、头纱、遮挡、大侧脸和稀疏发型可能只处理一部分或保持原样。大力度可能让高光处的纹理变软。实体 Windows、显卡性能、高分屏及更多相机文件仍需验证。本版冻结现有操作，未纳入自动白发修复。
