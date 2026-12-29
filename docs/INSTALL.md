# Silverlay 0.8.0 Beta 1 · Windows x64

[**下载 0.8.0 Beta 1 安装包**](https://github.com/Lacrymosa-Liu/Silverlay/archive/4a5d56456245a4edfcb50f9e3a318f0129e44f69.zip) · [English](#english) · [返回首页](../README.md) · [开发环境](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/BUILD.md)

## 安装与升级

请使用上方的 0.8 安装包或明确标注的 [0.8 源码](https://github.com/Lacrymosa-Liu/Silverlay/tree/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e)。这是公开测试版，无需 GitHub 账户即可下载。建议使用 Windows 10 或 11 x64、Windows PowerShell 5.1、16 GB 内存和至少 3 GB 安装余量。原片、项目、缓存和成片需要额外空间。安装包尚未签名。

1. **保留旧版。** 升级前关闭旧程序，备份项目、原片、外部 LUT 和个人工作目录。把新 ZIP 完整解压到一个新的短路径，例如 `D:\Photos\Silverlay-080`。不要覆盖原有的 `runtime`。
2. **确认版本。** 进入能看到 `Install.cmd` 的目录。安装包内应同时有 `Silverlay.exe`、`Start.cmd`、`app`、`SILVERLAY-BUILD.json` 和 `SHA256SUMS.txt`。在该目录打开 Windows PowerShell，按下方说明校验。若下载的是仓库源码，请改看[源码启动说明](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/BUILD.md)。
3. **安装依赖。** 阅读[第三方声明](../THIRD_PARTY_NOTICES.md)和[隐私说明](../SECURITY.md)，双击 `Install.cmd`。首次安装需联网下载约 231 MB 的依赖，安装程序会核对文件摘要、准备本地运行环境并自检。无需另装 Python。
4. **启动。** 双击 `Silverlay.exe` 或 `Start.cmd`，在「快捷键与本地组件」中确认版本为 `0.8.0-beta.1`。先用自己的照片副本试修并导出一张，再打开已有项目。软件和运行目录请一起保留。
5. **离线重装。** 编辑可离线进行。如需离线重装同一版本，请备份完整的 `.install-cache`，还原到新解压的同版目录后运行 `.\Install.cmd --offline`。

## 校验下载 · Verify the download

GitHub 自动生成的 ZIP 外层目录和压缩信息可能不同。请核对解压后的清单和每个文件。若信息不符，停止安装，重新确认下载来源。

Use the folder containing `Install.cmd`. Check the extracted manifest and each listed file. Stop if any comparison fails. GitHub can change the ZIP wrapper without changing the files inside it.

[安装包文件清单 · File manifest](https://github.com/Lacrymosa-Liu/Silverlay/blob/4a5d56456245a4edfcb50f9e3a318f0129e44f69/SHA256SUMS.txt) · [构建来源 · Build record](https://github.com/Lacrymosa-Liu/Silverlay/blob/4a5d56456245a4edfcb50f9e3a318f0129e44f69/SILVERLAY-BUILD.json)

| 核验项 · Check | 0.8.0 Beta 1 |
| --- | --- |
| 安装包提交 · Windows snapshot | `4a5d56456245a4edfcb50f9e3a318f0129e44f69` |
| 源码提交 · Source commit | `481ce209a2d4557e7587de06a593a97c5973f692` |
| 清单文件数 · Files listed | 511 |
| 清单 SHA-256 · Manifest digest | `14f44e8cfe0255c37083ac6941d93a6a27ce8d3fa0b8aa777477eb6ebb0185fe` |

```powershell
$ErrorActionPreference = 'Stop'
$manifest = '.\SHA256SUMS.txt'
$expected = '14f44e8cfe0255c37083ac6941d93a6a27ce8d3fa0b8aa777477eb6ebb0185fe'
if ($expected -notmatch '^[0-9a-f]{64}$') { throw 'Invalid SHA-256' }
if ((Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -ne $expected) { throw 'Wrong manifest' }
$rows = Get-Content -LiteralPath $manifest -Encoding UTF8
if ($rows.Count -ne 511) { throw 'Incomplete manifest' }
foreach ($row in $rows) {
    $hash, $path = $row -split '  ', 2
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $hash) { throw $path }
}
$build = Get-Content -LiteralPath '.\SILVERLAY-BUILD.json' -Raw -Encoding UTF8 | ConvertFrom-Json
if ($build.version -ne '0.8.0-beta.1' -or $build.variant -ne 'Windows-x64-Setup') { throw 'Wrong Windows build' }
if ($build.revision -ne '481ce209a2d4557e7587de06a593a97c5973f692') { throw 'Wrong source commit' }
"Silverlay $($build.version) verified, $($rows.Count) files"
```

## 如果遇到问题

| 现象 | 处理 |
| --- | --- |
| 下载中断 | 正常网络恢复后再运行。已完成下载会重新核验。若摘要不符，先确认来源与版本，将报错缓存文件隔离。不要绕过校验。 |
| 目标已有 `runtime` 或自检失败 | 用 `Diagnose.cmd` 取得本机报告。保留旧目录，另开短路径新目录安装。源码开发也可使用 `Setup.cmd`。 |
| GPU 出错或结果异常 | 关闭界面下方 GPU 开关，重新核对。可用 `.\Benchmark.cmd --cpu-only` 建立基准。 |
| 系统阻止脚本或无签名文件 | 请走经批准的源码构建或组织内软件审查流程。保留系统安全设置。 |
| 找不到项目或客户回传记录 | 核对工作目录。Windows 通常为 `%LOCALAPPDATA%\Silverlay\Studio`。旧版工作目录存在时会沿用。显式设置 `SILVERLAY_HOME` 可单独指定位置。 |

卸载前备份项目、原片、外部 LUT、预设和工作目录，特别是 `Proofs` 与 `Recovery`。本版不创建系统级安装项。关闭程序后可移走独立解压目录，个人工作目录另行保管。

## English

[**Download Silverlay 0.8.0 Beta 1 for Windows x64**](https://github.com/Lacrymosa-Liu/Silverlay/archive/4a5d56456245a4edfcb50f9e3a318f0129e44f69.zip) · [English overview](../README.en.md)

Use the Windows download above or the [0.8 source tree](https://github.com/Lacrymosa-Liu/Silverlay/tree/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e). This public, unsigned beta is available without a GitHub account and requires an Internet connection for initial setup. Editing then works offline. Plan for Windows 10 or 11 x64, Windows PowerShell 5.1, 16 GB RAM and 3 GB of setup space plus your work files.

1. Keep the previous installation. Close it and back up projects, originals, linked LUTs and work data. Extract the complete ZIP to a new short path such as `D:\Photos\Silverlay-080`.
2. Locate `Install.cmd`, `Silverlay.exe`, `Start.cmd`, `app`, `SILVERLAY-BUILD.json` and `SHA256SUMS.txt`. Run the PowerShell verification above from this folder. For a source checkout, use [the developer instructions](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/BUILD.md).
3. Read the [notices](../THIRD_PARTY_NOTICES.md) and [privacy notes](../SECURITY.md). Double-click `Install.cmd`. It downloads about 231 MB from Python, PyPI file hosting, Qt and LibRaw, checks the pinned files, creates the local runtime and runs diagnostics. You do not need system Python.
4. Start with `Silverlay.exe` or `Start.cmd`. Check for `0.8.0-beta.1` under **快捷键与本地组件**. Try an edit and export on a copy before opening existing projects.
5. Keep the app and runtime together. For offline installation of this same version, restore the entire `.install-cache` in a fresh copy, then run `.\Install.cmd --offline`.

For an interrupted download, retry after restoring connectivity. Investigate a checksum mismatch before replacing the named cached file. Never skip verification. Run `Diagnose.cmd` if initialization fails. Use a fresh directory for repairs, or the [developer setup](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/BUILD.md) in approved environments. Disable GPU processing inside the app to compare CPU results. `Benchmark.cmd --cpu-only` writes a local report.

Before removing an installation, back up originals, projects, LUTs, presets and work data, especially `Proofs` and `Recovery`. The default Windows location is usually `%LOCALAPPDATA%\Silverlay\Studio`. An existing legacy directory is reused. Set `SILVERLAY_HOME` to isolate a test session. Close the app before removing its extracted directory. Your work data is stored separately.

## 验证范围 · Verification scope

[0.8 整合记录](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/validation/integration-0.8.md)包含桌面与 MCP 的原尺寸导出核对，以及 RAW 解码线程差异。0.8 已在实体 Windows 上使用现有运行环境升级并启动，用户试修认可效果；本安装包的全新安装及 GPU 路径仍待验收。

See the [0.8 integration notes](https://github.com/Lacrymosa-Liu/Silverlay/blob/6a02f542a20fb1fab4b85cdedc30bbd6fa64244e/docs/validation/integration-0.8.md) for full-size desktop and MCP comparisons and the RAW threading limitation. An upgrade using an existing runtime has launched on physical Windows and the owner tested retouching. A clean installation of this package and the GPU path remain unverified.
