# Windows x64 · 安装与启动

[English instructions](#english) · [使用指南](WORKFLOW.md) · [Build from source](BUILD.md) · [隐私与授权](../SECURITY.md)

## 当前可用下载 · Current download

[**Windows x64 Beta 1 ZIP**](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) · [包内文件清单 / File checksums](https://github.com/Lacrymosa-Liu/Silverlay/blob/863f1801979b269aa0cf3c10aaa2b4468344f114/SHA256SUMS.txt)

请登录有权限的账户。当前下载是已核验的私有测试分支快照，Release 仍为草稿。建议 Windows 10 或 11 x64、16 GB 内存、3 GB 安装余量和 1366 × 768 或更大的桌面。以上为建议配置。首装用 Windows PowerShell 5.1，下载约 231 MB 依赖。应用未签名，尚未在实体 Windows 电脑完成首装测试。

1. 将 ZIP 完整解压到短路径的新目录。进入能看到 Install.cmd 的文件夹，在此目录打开 PowerShell 运行下方核验。GitHub 生成的 ZIP 外层和本地构建 ZIP 不同，请以解压后的文件清单为准。
2. 确认显示 371 files verified 后，阅读[第三方声明](../THIRD_PARTY_NOTICES.md)和[隐私说明](../SECURITY.md)，双击 Install.cmd。保持联网，等待下载和自检完成。
3. 双击 Silverlay.exe 或 Start.cmd。保留 app 和 runtime 目录。之后可离线编辑。若需在本机离线重装同一版本，保留完整的 .install-cache 文件夹，在全新副本恢复后运行 Install.cmd --offline。

Sign in with repository access. The download is a verified snapshot of the private test branch. The Release is still a draft. Plan for Windows 10/11 x64, 16 GB of RAM, a 1366 × 768 display and 3 GB of setup space plus your work files. These are estimates. The build is unsigned. Physical Windows installation remains unverified.

Extract to a short writable path. Run this check in PowerShell from the directory containing Install.cmd. GitHub can package the same files with different ZIP metadata. Verify the extracted files against the manifest.

```powershell
$manifest = '.\SHA256SUMS.txt'
$expected = 'f56c75b30ccf98344b4b4f3188f09923a554ded3c0c9b4a93fade23d6cf0786d'
if ((Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -ne $expected) { throw 'Wrong manifest' }
$rows = Get-Content -LiteralPath $manifest -Encoding UTF8
if ($rows.Count -ne 371) { throw 'Incomplete manifest' }
foreach ($row in $rows) {
    $hash, $path = $row -split '  ', 2
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hash) { throw $path }
}
'371 files verified'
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

This is an **online setup ZIP with local editing after installation**. Target Windows 10 or 11 x64 with Windows PowerShell 5.1 and a working HTTPS trust store. The beta is unsigned. An unpublished draft requires appropriate repository access.

1. Use the Windows x64 ZIP above. Check the source and run the verification commands after extraction.
2. Extract the entire folder to a short, writable path, such as `D:\Photos\Silverlay`. Use a separate directory per build.
3. Read the [notices](../THIRD_PARTY_NOTICES.md) and [privacy notes](../SECURITY.md). Double-click `Install.cmd`. It fetches about 231 MB from Python, PyPI file hosting, Qt and LibRaw, verifies the pinned files, assembles a local `runtime` and runs diagnostics. No system Python installation or elevation is required.
4. Start with `Silverlay.exe` or `Start.cmd`. Drag both files from `samples\photos` into the library. See [the walkthrough](WORKFLOW.md).
5. Keep the app and runtime together. Save a copy of `.install-cache` for offline reinstallation of this exact version. Restore its `downloads`, `wheels` and `licenses` directories in a fresh copy, then run `.\Install.cmd --offline`.

For an interrupted download, retry after restoring connectivity. Investigate a checksum mismatch before replacing the named cached file. Never skip verification. Run `Diagnose.cmd` if initialization fails. Use a fresh directory for repairs, or the [developer setup](BUILD.md) in approved environments. Disable GPU processing inside the app to compare CPU results. `Benchmark.cmd --cpu-only` writes a local report.

Before removing an installation, back up originals, projects, LUTs, presets and work data, especially `Proofs` and `Recovery`. The default Windows location is usually `%LOCALAPPDATA%\Silverlay\Studio`. An existing legacy directory is reused. Set `SILVERLAY_HOME` to isolate a test session. Close the app before removing its extracted directory. Your work data is stored separately.

**Verification scope · 实测范围**  
[The test record](validation/README.md) separates the downloaded input checks, Linux PowerShell test, Windows CPython assembly under Wine and the actual GUI checks. The full first-run path on a physical Windows PC is pending. 首次安装尚未在实体 Windows 上完整走通。
