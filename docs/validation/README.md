# Beta 1 evidence · 首测记录

2026-12-27 UTC · Silverlay 0.7.1 · [Screens and output · 看实图](../media/README.md) · [Reproduction · 复测方法](../BUILD.md)

## Scope · 测试范围

| Check · 项目 | Observed · 实测结果 | Record · 记录 |
| --- | --- | --- |
| Frozen development tree · 内部冻结版 | 1,624 passed and 37 subtests passed in 346.12 s. Full internal fixtures present. 含外部样片的内部环境。 | [Test cases](regression.csv) · [Summary](checks.json) |
| Distribution · 可分发源码 | 1,614 passed, 37 subtests passed, 10 skipped in 344.34 s. The skips are nine hand tests and one portrait MCP test requiring excluded fixtures. 9 项手部和 1 项 MCP 肖像测试因不分发相应原片而跳过。 | [Test cases](distributed-tests.csv) |
| Setup checks · 安装检查 | Six offline packaging checks cover the archive pin, wheel set, mismatched runtime, damaged cache, practice inputs and batch counts. 另有 6 项打包检查。 | [Run the checks](../../packaging/check_setup.py) |
| Desktop · 桌面 | Qt 6.9.2, Python 3.12.14, CPU. Both sample photos imported. Nine work panels, independent undo/redo and unchanged file hashes checked. 九个面板、撤销重做与原片摘要检查通过。 | [Diagnostics](desktop.json) |
| Client workflow · 客户选片 | Three exports, two returned selections, one note. Undo, redo, save and reopen verified. 导出 3 张，回传 2 张与 1 条备注。 | [Desktop](workflow.json) · [Browser](browser.json) |
| Hair · 头发 | Nine photographs, 16 combinations, all replays equal to the first render. One veil case was unchanged. 9 张、16 组配方，回读一致，其中一张头纱样片保持原图。 | [Per-render record](hair.csv) |
| Batch · 批量 | 116 of 116 exported, 84 review warnings during development. No failed exports. 116 张均导出，调节阶段 84 张带提示。 | [Per-file results](batch.csv) |
| Installed Windows build · Windows 运行检查 | x64 application and Windows Python in Wine 11. Six diagnostic model calls, 37 tools discovered, selected MCP operations and two RAW deliveries verified. 在 Wine 上调用程序，未测实体电脑。 | [Windows results](wine/README.md) |

**Keep the denominators separate.** The first two test runs cover substantially the same cases. Counts are not additive. The two CSV files omit fixture parameters, paths and raw logs. Repeated case names represent parameterized runs. Subtests are counted separately. The compiled CPU library was present. Running without it can cause further skips. The application source and six local models were kept intact in the distributable tree.

**两轮回归有重叠，不能相加。** CSV 省略样片参数、文件路径和原始日志。重名行是不同参数的测试，子测试单独计数。上述环境均已编译 CPU 加速库。缺少此库时可能有更多跳过项。发行目录保留应用源码及六个本地模型。

## Timings · 性能

One Linux x86-64 cloud session with a CPU quota equivalent to four cores, OpenCL disabled and native CPU pixels enabled. These are individual wall-clock observations under shared load. They are not a median, a physical Windows estimate or a GPU benchmark.

以下为共享 Linux 云环境单次结果，CPU 配额相当于 4 核，关闭 OpenCL，启用 CPU 加速库。负载会波动，数值不代表实体 Windows 或显卡性能。

| Input · 输入 | Size · 尺寸 | Read + hash · 读取与校验 | Full render · 整图渲染 |
| --- | --- | ---: | ---: |
| Garden JPEG | 1600 × 1067 | 80 ms | 73 ms |
| City JPEG | 1600 × 1068 | 63 ms | 60 ms |
| X-T30 3068 RAF | 6246 × 4170 | 9.26 s | 4.19 s |
| EOS R50 6645 CR3, ISO 32000 | 6000 × 4000 | 1.79 s | 7.80 s |

[Device measurements](device.json) include separate preview, encoding and readback stages. The RAW workload requests lens adjustments where available. The high-ISO CR3 also requests luminance and chroma denoising. Do not compare these two render times as a camera ranking.

[设备记录](device.json)还包含预览、写盘和回读。RAW 测试请求适用的镜头校正，高 ISO 佳能样片还启用明度及色彩降噪。两张图的处理内容不同。

Run `Benchmark.cmd --cpu-only` with the bundled files. Optionally use `Benchmark.cmd --cpu-only D:\Trial` after obtaining the two matching files in `D:\Trial\RAW` with names and hashes from the [source register](../raw-sources.json). To measure a GPU, run without `--cpu-only` and inspect the device and actual call counters.

用 `Benchmark.cmd --cpu-only` 测随包 JPEG。要复核 RAW，请从清单取得对应文件并校验，放到 `D:\Trial\RAW`，再将 `D:\Trial` 作为额外参数。测试 GPU 时去掉 `--cpu-only`，核对实际设备及调用计数。

**Separate 116-file run.** Culling, per-photo development, export and checks took 454.40 s with other tests running. Four groups of 33, 33, 33 and 17 inputs, sRGB JPEG quality 95, 960 px long edge. Source files and the input project were unchanged. All 116 recipe matches, profiles and distinct filenames were checked. Missing neutral references, uncertain face placement and limited visible detail can lead to a warning. Successful export is a file check, not an aesthetic approval. Original photographs are excluded. Use your own list for this workload.

**另一次 116 张测试。** 与其他任务同时运行，分为 33、33、33、17 张，含筛片、逐张调整、导出和核验，共 454.40 秒。成片为 sRGB JPEG，质量 95，长边 960 像素。116 张原片和原项目未变，配方、ICC 和命名均已核对。中性色参照不足、定位不稳或细节不足等会产生提示。文件通过核验仍需人工审片。测试原片不分发，可用自己的清单复测。

```powershell
.\StudioBatch.cmd --out "..\Trial-Batch" --list ".\files.txt" --batch-size 33 --cull --look per_photo --max-edge 960 --quality 95
```

## Visual review · 目视复核

- [Skin](../media/skin.png) — with makeup disabled, small cheek marks soften in the men's example. The other example loses some texture in bright areas. The matching crop includes geometry changes.  
  [肤质](../media/skin-zh.png)　关闭妆容后，男士面颊的小斑点变浅，另一组高光的细纹也有损失。裁片包含塑形造成的位置变化。
- [Flyaways](../media/edge.png) — the grey arc is less prominent, while short hairs remain along the outline. The two slanted strands over the forehead fade. At high strength, crossing strands can break up.  
  [去碎发](../media/edge-zh.png)　浅灰背景中的长弧线减弱，边缘仍有短毛。额前两根发丝变淡。交叉发束在大力度下可能不连续。
- [Hair](../media/hair.png) — the upper bright point remains in the part. In separate checks, the part control acted on 18 of 30 files and left 12 unchanged. The automatic hairline acted on 14 of 23. These are observed decisions on selected examples. There is no labelled accuracy claim.  
  [发缝](../media/hair-zh.png)　顶部亮点仍在。独立检查中发缝填充对 30 张中的 18 张生效，另 12 张保留原片。自动发际线对 23 张中的 14 张生效。这是所选样片的实际响应情况，不能换算成准确率。
- A `checked` value of zero in [hair.csv](hair.csv) means the extra operation was not requested. A zero in the pixel-change column means no pixel exceeded the stated threshold.  
  头发表格中 `checked` 为 0 表示该附加动作未执行。变化像素数为 0 表示没有像素超过相应阈值。

## Platform boundaries · 平台边界

- All [60 pinned inputs](runtime-downloads.json) were newly fetched and verified by SHA-256 on Linux, 231,162,910 bytes. PowerShell 7 on Linux also exercised the command body for CPython download, hash, extraction and cleanup. Missing and corrupt cached archives and an occupied destination were rejected. The Windows interpreter invocation was tested separately under Wine using the verified offline cache.
- The [Wine report](wine/README.md) concerns the installed application. The Windows GUI, diagnostics, local automation and export ran with Windows DLLs. Wine used a separate serial LibRaw compatibility path. No physical Windows first-run check, RTX 4060 Laptop test, native Windows OpenMP measurement, monitor calibration assessment or code-signing verification was performed.
- The browser test loaded the unmodified generated HTML into an offline Chromium page. Selection, typing, download and desktop reconciliation were exercised. Direct `file:` navigation was restricted by the cloud browser environment. Opening the HTML from Explorer still requires a Windows check.

60 项上游文件均在 Linux 重新下载并核对摘要。Linux PowerShell 7 检查了安装命令中 Python 下载、摘要、解压与清理逻辑。缺失或损坏缓存、已有目标的情况均被拒绝。Windows Python 执行环节则在 Wine 使用已验证缓存单独完成。Wine 采用单独的串行 LibRaw 兼容路径。未实测实体 Windows 首次安装、原生 OpenMP、RTX 4060 Laptop、显示器校准或签名。

客户选片测试把未修改的 HTML 内容交给离线 Chromium 页面，完成点选、输入、下载和桌面回读。云环境限制 `file:` 导航，仍需在 Windows 资源管理器中确认双击打开体验。
