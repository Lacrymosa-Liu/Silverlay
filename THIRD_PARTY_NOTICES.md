# Licensing and credits · 许可与致谢

## Application · 应用源码

Silverlay continues the Qingying project. The original project explicitly offered its application source under the GNU General Public License, version 3 or any later version. Silverlay retains that grant, **GPL-3.0-or-later**. Read the [full license](LICENSE). There is no warranty, including for merchantability or fitness for a particular purpose.

Silverlay contributors modified the desktop workspace, image processing, batch and client workflows, automation, tests and Windows build. This notice covers the 0.7.1 Beta 1 changes of 2026-12-27 and the 0.8.0 Beta 1 integration of 2026-12-29. See [changes](CHANGELOG.md). The readable application code, the two native sources and the build scripts accompany the Windows setup distribution. Preserve copyright and license notices and provide the corresponding source when redistributing covered binaries.

Silverlay 延续原清影项目，保留其 GNU GPL 第 3 版或任何后续版本授权。2026 年 12 月 27 日的首测版本由 Silverlay 项目贡献者修改，涉及工作区、图像处理、批处理、客户选片、自动化、测试与 Windows 构建。2026 年 12 月 29 日的 0.8.0 Beta 1 整合了工作区、人像、头发和色彩处理更新。软件按现状提供，不提供担保。再分发时请保留声明，履行对应源码等许可义务。照片的权利归属不会因使用本程序而改变。

## Independent components in the repository · 随附独立资源

The application license does not relicense the following files. Preserve their own notices, terms, attribution and, for adapted share-alike material, the applicable share-alike license. The creators and upstream projects do not endorse this application.

下列文件按各自的许可提供。请保留原有许可、作者署名与修改说明，改编相同方式共享的数据时遵守相应许可。列出原作者仅为说明来源。

| Component · 资源 | Origin and modifications · 来源和修改 | Terms · 许可 |
| --- | --- | --- |
| [Face](app/qingying/models/manifest.json), [hand](app/qingying/models/hand_landmarker_manifest.json) and [pose](app/qingying/models/pose_landmarker_manifest.json) landmarkers | Google MediaPipe, original model archives. 人脸、手部与姿态定位，原文件未修改。 | [Apache-2.0](app/qingying/models/LICENSE-mediapipe.txt) · [hand license](app/qingying/models/LICENSE-hand-landmarker.txt) · [notices](app/qingying/models/NOTICE-mediapipe.txt) |
| [Multiclass](app/qingying/models/selfie_multiclass_manifest.json) and [hair](app/qingying/models/hair_segmenter_manifest.json) segmenters | Google MediaPipe, original model files. 人物语义和头发分割，原文件未修改。 | [Apache-2.0](app/qingying/models/LICENSE-mediapipe.txt) · [notices](app/qingying/models/NOTICE-mediapipe.txt) |
| [Portrait style suggestion model](app/qingying/models/style_router_manifest.json) | Intel Corporation, Open Model Zoo 0013. Silverlay removed the age branch and converted the remaining graph to variable-batch ONNX. 本地人像风格建议使用去掉年龄分支的转换版本。 | [Apache-2.0](app/qingying/models/LICENSE-open-model-zoo.txt) · [conversion](app/tools/build_style_router.py) |
| [Film response tables](app/qingying/film_data/CHANGELOG.txt) | Computed offline by Qingying contributors from Andrea Volpato’s [spektrafilm](https://github.com/andreavolpato/spektrafilm) at revision `3bb2c2d`. 由参考模型离线计算的胶片、相纸响应表。 | [CC BY-SA 4.0](app/qingying/film_data/SPEKTRAFILM_LICENSE.txt) for these adapted tables · [builder](app/tools/bake_film.py) |
| [Lens and camera tables](app/qingying/optics_data/README.md) | Lensfun Lens Database contributors. APS-C subset, converted and sampled. 筛选并转换过的机身和镜头校准表。 | [CC BY-SA 3.0 Unported](app/qingying/optics_data/COPYING.CC_BY-SA_3.0) for these adapted tables · [builder](app/tools/bake_optics.py) |
| [Silverlay Sans SC](app/qingying/assets/fonts/source.json) | Adobe, Noto Sans CJK SC Regular 2.004, © 2014–2021. Modified character set, mappings, layout tables and family name. 修改字符集、映射、排版表和字体名。 | [SIL OFL 1.1](app/qingying/assets/fonts/OFL.txt) · [builder](app/tools/build_ui_font.py) |
| Native launcher and optional pixel library | Silverlay sources built with MinGW-w64 and GCC. 包含编译器和运行库的适用声明。 | [MinGW-w64](app/windows/licenses/mingw-w64.txt) · [GCC notices and exceptions](app/windows/licenses/gcc-mingw-w64.txt) |
| [Practice photos](samples/credits.json), [screens, recording and editorial comparisons](docs/media/README.md) | CC0 camera samples from raw.pixls.us and credited, non-identifying details within original instructional material. 样片与教程使用范围分开说明。 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) applies to the listed camera sources. [Pexels terms](https://www.pexels.com/terms-of-service/) apply to the credited photographic details. |

The model manifests record download locations and hashes. Upstream documentation such as the hand model card is linked, not bundled. Names of cameras, films and lenses identify compatibility or reference data. No vendor certification or trademark license is claimed.

各模型清单保留原始下载地址和校验值。手部模型卡等上游文档仅保留链接。品牌、机型、胶片和镜头名称用于说明适配或数据来源，不表示获得厂商认证、背书或商标许可。

## Components fetched at installation · 安装时获取的组件

The setup ZIP excludes a preassembled Python or Qt runtime. [Install.cmd](Install.cmd) and the [runtime builder](app/tools/build_windows_runtime.py) fetch the [locked inputs](app/tools/runtime-win-amd64.json) from upstream on the user's computer. The installation retains package metadata, licenses and notices. Consult `runtime/licenses/index.json`, `runtime/LICENSE.txt`, [supplementary notices](app/tools/runtime-third-party.txt) and package-specific files before considering redistribution.

- CPython 3.12.10, PySide6 Essentials and Shiboken6 6.9.2, NumPy, Pillow, OpenCV contrib, rawpy, MediaPipe, tifffile, imagecodecs, MCP and optional PyOpenCL have independent licenses. [Qt for Python sources](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.9.2) and [Qt source modules](https://download.qt.io/archive/qt/6.9/6.9.2/submodules/) identify the matching versions. Qt components are loaded dynamically. License options vary by module and plugin.
- Native Windows uses rawpy's library. For Wine, setup also installs a separate unmodified LibRaw 0.22.2 archive with source and license files. Its serial DLL is copied under the import name required by rawpy, only for the Wine compatibility path.
- A personal runtime assembled from wheels may contain extra plugins, binaries, codecs and runtimes. Repackaging it requires a separate review of the terms for each component, including source availability, notices and applicable patent requirements. The setup archive makes no independent grant for those third-party files.
- See [privacy and proof data](SECURITY.md), particularly the upstream MediaPipe notice about performance and usage metrics.

安装包没有预装第三方 Python 或 Qt 运行环境。安装器按清单在本机下载、验证并保留依赖的许可和来源。Qt 动态加载，各模块和插件的许可可能不同。Windows 原生路径使用 rawpy 自带的库，Wine 兼容路径另用附有源码与许可的 LibRaw 0.22.2。请勿把在本机安装成功理解成已取得完整运行时的再分发许可。若需分发安装后的目录，应逐项复核插件、编解码器、系统运行库及对应源码条件。
