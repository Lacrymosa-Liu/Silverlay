<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**专注于人像的免费开源修图软件。好看的照片，自己说了算。**

从一键精修开始，调整肤质、五官、发丝和光影，再把喜欢的色调延续到整组照片。无需订阅，修图引擎在电脑本地运行。适合摄影爱好者、人像摄影师，以及希望更高效完成后期的小型工作室。

[English](README.md) · [Windows 安装说明](docs/INSTALL.md) · [人像精修指南](docs/RETOUCH.md)

![暖色窗边侧脸人像的原片与 Silverlay 自动精修对照](docs/media/portrait-window.jpg)

*窗边人像，摄影：[Hongwei FAN](https://unsplash.com/photos/q09L6bHRdYo)。同一原片的开发版实际输出，没有额外生图或手工 Photoshop 修饰。[实图参数与素材说明](docs/media/portrait-finishing.md)。*

## 六款胶片，一键切换

Portra 400、Pro 400H、Gold 200、Vision3 250D / 500T 与 Provia 100F。不是简单叠加色彩滤镜，而是独立胶卷响应及冲印方案。打开精修主界面即可选择，也可点击「胶片」直接看当前照片的六款即时预览，之后继续调整胶卷、相纸、颗粒与光晕。

![同一张原片的六套胶片实际输出](docs/media/film-six-looks.jpg)

*摄影：[Hongwei FAN](https://unsplash.com/photos/q09L6bHRdYo)。六张都是软件实际渲染，同一原片未额外精修。[实测说明](docs/validation/film-home-entry.md)。*

## 一键精修，而不只是磨皮

从清爽、精致到更鲜明的妆容和轮廓，选择自己想要的方向。精修和塑形力度可以分别调整；系统会结合照片本身的肤质、妆容、光线和脸部特征，而不是给所有人套用同一组参数。

- **肤质与五官**：均匀肤色、淡化局部瑕疵、保留细节，独立调整脸部轮廓、眉眼及唇妆；也可以关闭塑形。
- **头发精修**：局部去碎发、填发缝、柔顺、增强发丝光泽和调整发色。效果取决于原片以及发丝是否清晰可见。
- **光影与色彩**：RAW 后期、曲线、HSL、色彩分级、胶片模拟和自定义 LUT。

## 从一张人像到整组照片

[![Silverlay 桌面编辑器](docs/media/editor.png)](docs/media/survey.png)

导入照片、选片、精修、调色，再批量导出 JPEG、PNG 或 TIFF。同步同一场景的光线与色彩时，可以保留每个人独立的精修设置。需要客户选片，也能生成离线选片册，将对方的选择和备注导回项目。所有编辑保持非破坏性。

[完整修图流程](docs/WORKFLOW.md) · [客户选片](docs/media/client.png) · [更多预设](examples/README.md)

## 照片留在自己的电脑上

本地修图无需云端账户或订阅，精修模型和图像处理在本机运行。熟悉 AI 助手的用户可选用 MCP，让助手编辑已保存的项目，再到界面继续调整参数。连接云端助手时，其服务可能接收工具返回内容及预览。

[连接 AI 助手](docs/MCP.md) · [隐私说明](SECURITY.md)

## 获取测试版

Silverlay 仍在持续开发。上方是 **0.7.1 开发版**实测效果，不代表每一张原片都能得到相同结果。下面的 Windows 下载暂为此前已发布到私有仓库的测试快照，最新人像算法在开发源码中。

[Windows 测试包](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) · [安装与校验](docs/INSTALL.md) · [从源码构建](docs/BUILD.md) · [更新记录](CHANGELOG.md)

[参与贡献](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [第三方许可](THIRD_PARTY_NOTICES.md)
