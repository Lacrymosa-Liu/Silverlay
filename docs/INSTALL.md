# Windows x64 · 安装与启动

[English instructions](#english) · [使用指南](WORKFLOW.md) · [Build from source](BUILD.md) · [隐私与授权](../SECURITY.md)

## 首次安装

本版是**联网安装、日常本地使用**的 ZIP。面向 Windows 10 或 11 x64，依赖 Windows PowerShell 5.1 与系统 HTTPS 证书。安装包未签名。请从项目持有人提供的私有发行资产取得本版和同一版本的 `SHA256SUMS.txt`。未公开的草稿需要仓库相应权限。

1. 在下载目录打开 PowerShell，核对 SHA-256。应与摘要清单中相同文件名的 64 位十六进制值完全一致。摘要用于核对文件完整性。请同时确认下载来源。
2. 完整解压到路径短、可写的新目录，如 `D:\Photos\Silverlay`。请勿直接从压缩包运行，也不要与其他版本混装。
3. 阅读[第三方声明](../THIRD_PARTY_NOTICES.md)和[隐私说明](../SECURITY.md)，双击 `Install.cmd`。首次会从 Python、PyPI 文件站、Qt、LibRaw 获取约 231 MB 数据，按固定 SHA-256 核对后在同目录创建 `runtime`，然后做离线自检。无需预装 Python 或管理员权限。
4. 看到 `Silverlay is ready` 后双击 `Silverlay.exe`，或用 `Start.cmd` 保留终端信息。把 `samples\photos` 里的两张照片拖入图库试修。
5. 模型和图像处理都在本地。依赖装妥后可断网使用。若任务要求物理隔离，请先在合规的联网环境准备好经核验的本机依赖。

```powershell
Get-FileHash .\Silverlay-0.7.1-beta.1-Windows-x64-Setup.zip -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

**保留安装目录里的 `app`、`runtime` 以及根目录入口。** 依赖缓存 `.install-cache` 可在成功后移到安全的本机存储。完整缓存含 `downloads`、`wheels`、`licenses`，在相同版本的新目录按原结构放回即可尝试 `.\Install.cmd --offline`。仅复制一份 Python 可执行文件无法完成安装。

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

1. Get the Windows x64 Setup ZIP and matching checksum file from the maintainer. Run the PowerShell commands above in the download folder. Check both provenance and the matching SHA-256 value.
2. Extract the entire folder to a short, writable path, such as `D:\Photos\Silverlay`. Use a separate directory per build.
3. Read the [notices](../THIRD_PARTY_NOTICES.md) and [privacy notes](../SECURITY.md). Double-click `Install.cmd`. It fetches about 231 MB from Python, PyPI file hosting, Qt and LibRaw, verifies the pinned files, assembles a local `runtime` and runs diagnostics. No system Python installation or elevation is required.
4. Start with `Silverlay.exe` or `Start.cmd`. Drag both files from `samples\photos` into the library. See [the walkthrough](WORKFLOW.md).
5. Keep the app and runtime together. Save a copy of `.install-cache` for offline reinstallation of this exact version. Restore its `downloads`, `wheels` and `licenses` directories in a fresh copy, then run `.\Install.cmd --offline`.

For an interrupted download, retry after restoring connectivity. Investigate a checksum mismatch before replacing the named cached file. Never skip verification. Run `Diagnose.cmd` if initialization fails. Use a fresh directory for repairs, or the [developer setup](BUILD.md) in approved environments. Disable GPU processing inside the app to compare CPU results. `Benchmark.cmd --cpu-only` writes a local report.

Before removing an installation, back up originals, projects, LUTs, presets and work data, especially `Proofs` and `Recovery`. The default Windows location is usually `%LOCALAPPDATA%\Silverlay\Studio`. An existing legacy directory is reused. Set `SILVERLAY_HOME` to isolate a test session. Close the app before removing its extracted directory. Your work data is stored separately.

**Verification scope · 实测范围**  
[The test record](validation/README.md) separates the downloaded input checks, Linux PowerShell test, Windows CPython assembly under Wine and the actual GUI checks. The full first-run path on a physical Windows PC is pending. 首次安装尚未在实体 Windows 上完整走通。
