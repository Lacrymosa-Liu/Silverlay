# Silverlay 0.7.1 · 已安装版 Windows 验收

本次从已安装的 x64 目录制作独立副本，在中文和空格混合的路径中验证。应用代码和依赖保持不变。测试环境是 Linux、Wine 11.0、Xvfb 和 Qt 6.9.2 Windows 图形插件。没有实测在线下载安装、物理 Windows、真实显示器或 RTX 4060 Laptop。使用 CPU 运行，未调用 OpenCL。

仅使用 raw.pixls.us 已确认 CC0 1.0 的富士 X-T30 3069.RAF 和佳能 EOS R50 6646.CR3，两张均为非人像。[输入与目录校验](stage.json)记录了原片摘要、300 条应用清单与安装后整个目录的文件总数。安装后目录的 7,631 个文件已与隔离副本逐文件比对。[结束复查](summary.json)列出了回读和截图摘要。

## 真实窗口

建议先看[色温与前后对比](../../media/wine/compare.png)。打开项目后，在独立窗口点击[光线](../../media/wine/exposure.png)及[色彩](../../media/wine/color.png)，再切换分割线。左侧原片、右侧调整后和关闭对比后恢复的画面，在各自受检矩形内均与对应窗口逐像素相同。[观测记录](panels.json)保留窗口和变化数据。

| 入口 | 所见 |
|---|---|
| Silverlay.exe | [富士压缩 RAF，城市与远山](../../media/wine/launch-fuji.png) |
| Start.cmd | [佳能 C-RAW，庭院花草](../../media/wine/launch-canon.png) |
| Silverlay.exe 打开新项目 | [项目精修](../../media/wine/launch-raw.png)和[按 G 回图库](../../media/wine/gallery-raw.png) |

三个可见窗口均由安装副本自带的 Windows Python 进程创建。按 G 切回图库后，两个原片都在，只有佳能照片带调整标志。窗口关闭后启动入口均返回 0。[窗口记录](launchers.json)中出现时间与标题切换时间只描述启动阶段，不能代表图像全部加载完成的时间。

## 诊断、自动化和成片

- [Diagnose.cmd](diagnostic.json)核对 CPython 3.12.10 和 55 项已安装依赖。人脸、语义分割、姿态、手部、头发和人像方向六项本地推理使用诊断图运行。这只能确认推理调用可用。没有使用人像照片评定识别效果。DNG 全尺寸和半尺寸读回、镜头标板、显示器 ICC 转换、本地像素库、JPEG、PNG16 和 TIFF16 回读均通过。未强制修改 DLL 加载顺序，Wine 下由应用自动选择串行 LibRaw。
- [MCP.cmd](mcp.json)的本地标准输入输出发现 37 项工具。本轮执行了其中一部分，包含创建项目、读取、打开、参数修改、预览、导出、保存副本和拒绝过期修订。佳能原片的[零调整预览](../../media/wine/mcp-before.png)和[调整后预览](../../media/wine/mcp-preview.png)分别为 1100 × 733。指定 6500 K、曝光 +0.18 EV、明度降噪 12、色彩降噪 35 后，预览逐通道平均绝对变化 7.42 个 8 位色阶。实际导出的 1500 × 1000 Display P3 TIFF 为每通道 16 位，共 450 万个值，4,482,611 个落在 8 位等距网格之外。原文件仅保留在本地测试区。
- [StudioBatch.cmd](batch.json)使用 UTF-8 原片清单进行选片检查、逐张全局调整及导出。本轮约 56.14 秒，包含两个 RAW 的处理和核验。两张均提示未定位可靠人脸，已跳过人像调整。两份 sRGB JPEG 均完整解码、无 EXIF，配方的源片摘要匹配，原项目保持不变。可查看[佳能成片](../../media/wine/delivery-canon.jpg)与[富士成片](../../media/wine/delivery-fuji.jpg)。

目视复查时，佳能预览在调色后暖色更明显，树篱、草叶和白色花瓣仍可辨，天空原有小灰点仍在。富士照片远山保留雾感，近处楼体、窗格和屋顶边界可辨。没有看到整行空白、半幅缺失或画面错片。两张照片不足以代表其他机型、光照和全部编码。
