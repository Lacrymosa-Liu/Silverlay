<h1><img src="app/qingying/assets/silverlay.svg" width="38" alt=""> Silverlay</h1>

**面向摄影师和摄影工作室的本地优先开源摄影工作站。** 选出一组照片，精修一张，决定哪些调整适合同步。交给客户挑选后，原片、修图参数和客户备注仍能对得上。

[English](README.md) · [Windows 安装](docs/INSTALL.md) · [32.5 秒双语实录](docs/media/workflow.mp4) · [实测记录](docs/validation/README.md)

![Silverlay 真实精修界面。左边是原片，右边是调光调色后，分割线可拖动。](docs/media/compare.png)

*首个测试版 · 0.7.1 · 简体中文界面 · 面向 Windows x64*。上图来自 Linux 上的 Qt 桌面程序，另见 [Wine 11 下的 Windows 程序截图](docs/media/wine/compare.png)。

## 一组照片怎么交

| 环节 | 可以实际完成的操作 |
| --- | --- |
| [筛片](docs/media/library.png) | 星级、色标、留用与排除，多片对照。核对焦点、闭眼与相似片提示，检查 RAW 与 JPEG 同拍关系，复核 XMP 里的标记。 |
| [显影与调色](docs/media/editor.png) | 调整 RAW 色温、曝光、高光阴影、曲线、HSL、色彩分级、降噪和锐化。可用匹配的镜头校正、胶片响应与本地 LUT。 |
| [人像精修](docs/RETOUCH.md) | 按人物调整肤质、肤色、五官、脸型、妆容及身体。可以用滑杆处理碎发、发际线、发缝与发量，配合局部蒙版、修复、液化和擦回。 |
| [分组同步](docs/media/survey.png) | 挑选要同步的参数组。固定预设复用数值，适配预设根据目标人物重新估算可用的调整。批量交付前检查提示。 |
| [交付与回传](docs/media/client.png) | 输出 JPEG、PNG、TIFF，或制作单文件离线选片册。客户在浏览器选片并写备注，下载选片单，交回工作室[核对原片](docs/media/reply.png)。 |

项目只引用照片，调整参数和选片信息单独保存。请一起备份原片、项目、外部 LUT 和本机的选片册对应记录。

## 第一次打开

1. 在[发行页](https://github.com/Lacrymosa-Liu/Silverlay/releases)获取可用的 **Windows x64 Setup ZIP** 和 `SHA256SUMS.txt`。校验后完整解压到路径较短、可写的文件夹。本测试版未签名。
2. 运行 `Install.cmd`。首次安装联网下载约 231 MB 依赖并核对摘要。完成后双击 `Silverlay.exe` 或 `Start.cmd`。平时修图、批处理与制作选片册可以离线完成。
3. 把[两张随附样片](samples/photos/)拖入图库。按 `P` 留用，按 `E` 精修，在「光线」拖动曝光，然后用 `Y` 拖动分割线看变化。`Ctrl+S` 保存项目。[继续完成一组交付](docs/WORKFLOW.md)。

**设备建议**　面向 Windows 10 或 11 x64。处理 RAW 建议先按 16 GB 内存、1366 × 768 或更大桌面、3 GB 安装余量准备，另留照片和成片空间。这是使用建议，尚未测定最低配置。可用 CPU 完成修图，部分操作支持 OpenCL。

**从源码启动**　全新检出后可运行 `Install.cmd`，再运行 `Start.cmd`。已装 64 位 CPython 3.12 的开发者也可以走 `Setup.cmd`。启动器、CPU 加速库、Linux 测试和归档方法见[源码构建](docs/BUILD.md)。

## 放大看结果

[![同一张佳能 EOS R50 实拍的两种构图，左侧调整前，右侧同步光线和色彩后。](docs/media/summer.jpg)](docs/media/summer.jpg)

图中是佳能 EOS R50 同一张照片的两处构图。实录的 12 个画面来自两份 RAW 的不同裁切。[查看来源、滑杆数值和导出成片](docs/media/README.md)。

| [男士与女士肤质](docs/media/skin-zh.png) | [碎发、发缝和发色](docs/media/hair-zh.png) | [浅色背景发丝](docs/media/edge-zh.png) |
| --- | --- | --- |
| [![关闭妆容后的两组皮肤局部](docs/media/skin-zh.png)](docs/media/skin-zh.png) | [![头发三种局部调整](docs/media/hair-zh.png)](docs/media/hair-zh.png) | [![背景去碎发与真实控件](docs/media/edge-zh.png)](docs/media/edge-zh.png) |

建议点开原尺寸，看第二组脸颊的高光、发缝上端的小亮点，以及发型外沿的短发。大力度可能损失部分纹理，难以确定的区域也可能保持原样。局部对照只能说明对应区域的变化。

## 测到了什么

- Windows x64 程序在 **Linux 的 Wine 11** 下运行过，验证了含中文与空格的路径、富士 X-T30 RAF 和佳能 EOS R50 CR3。尚未在实体 Windows 电脑、校色显示器和 RTX 4060 Laptop 上验证。
- 另一轮 Linux CPU 测试导出了 116 张长边 960 像素的 JPEG，调节时有 **84 张带复核提示**。[实测记录](docs/validation/README.md)单列了 RAW 性能、回归测试与目视观察。
- 处理管线以 sRGB 为基础。导出 Display P3 或 Adobe RGB 无法恢复处理过程中已经裁掉的颜色。单张输入上限为 6000 万像素。自动定位、风格建议和头发边界可能判断错误。
- 接客户照片前请先读[隐私说明](SECURITY.md)。模型在本机处理图像。MediaPipe 上游声明提到使用和性能指标。接入的 MCP 客户端也可能按自身设置向外传输数据。

## 首测范围

本版已冻结功能。实体 Windows 与 GPU 测试、更多机型与人物的验证、复杂发丝边界处理，留到后续测试版继续。首测阶段建议先用备份照片走完一整单。

[更新记录](CHANGELOG.md) · [批处理与 MCP](docs/MCP.md) · [参与贡献](CONTRIBUTING.md) · [许可与致谢](THIRD_PARTY_NOTICES.md)

应用源码使用 [GPL-3.0-or-later](LICENSE)。模型、数据表、字体和照片各有许可。用本软件修图不会改变照片的权利归属。
