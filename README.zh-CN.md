<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**开源的 AI 摄影后期软件**

在本机用 AI 精修人像、处理 RAW、给整组照片调色。你也可以让 Codex 先调一版，再回到 Silverlay 里亲手改曝光、曲线和色彩分级。

[**下载 Windows 测试版**](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip)　[安装说明](docs/INSTALL.md)　[连接 AI 助手](docs/MCP.md)　[English](README.md)

[![同一张实拍人像的两种光色。左边是摄影师发布的暖调照片，右边是 Silverlay 降低色温、提亮中间调后的效果，下方标出实际参数。](docs/media/winter-zh.jpg)](docs/media/winter.md)

摄影 [Rondell Melling](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/) · Canon EOS 5D Mark III，85 mm。右图由 Silverlay 通过 MCP 调色，未磨皮或塑形。[取用「冬光」预设](docs/media/winter.md)

## 从一张人像开始

拖入照片，按 `E` 进入精修。选中人物，按 `D` 放大看脸。想保留原来的脸型，可以把塑形力度设为零，单独处理肤质、眼下阴影或发丝。按 `Y` 拖动分割线，看看皮肤的细纹还在不在。

[实拍肤质对照](docs/media/skin-zh.png) · [碎发与发色](docs/media/hair-zh.png) · [人像精修指南](docs/RETOUCH.md) · [更多预设](examples/README.md)

## 一组照片，一种色调

从 RAW 白平衡开始，用曲线、HSL 和色彩分级调好第一张。也可以选用胶片模拟，或导入自己的 LUT。选中同一场景的其他照片，按 `Ctrl+Shift+S`，只勾选光线与色彩。整组沿用相同的调色参数，每个人的肤质和五官仍能分开修。

[![Silverlay 桌面编辑器，右侧为色彩曲线，底部为同组照片](docs/media/editor.png)](docs/media/survey.png)

[三张并排对照](docs/media/survey.png) · [32 秒风景组图实录](docs/media/workflow.mp4) · [RAW 样片与实测记录](docs/validation/README.md)

## 让 AI 先调一版，自己做最后的决定

接入支持 MCP 的助手后，可以这样交代一张照片的处理方式。

> 打开我刚保存的项目。第一张人像里，白披肩有点偏黄。让它偏冷一点，提亮阴影，保留针织纹理和人物原来的脸型。先给我看前后对比，等我确认再另存一份项目。

在桌面按 `Ctrl+S` 保存，把 `.qystudio` 文件的完整路径交给助手。它通过独立会话读取已保存的项目。打开它另存的副本，就能继续调滑杆，原项目和原片都保留。

Silverlay 的修图引擎和人像模型在本机运行，日常修图无需订阅或连接 AI 助手。接入云端助手后，预览图和工具返回的信息可能会发给相应服务。

[配置 MCP 与批处理](docs/MCP.md) · [照片隐私](SECURITY.md)

## 选片与交付

按 `P` 留用、`X` 排除。用星级和色标筛选，核对 RAW 与 JPEG 同拍关系，批量导出 JPEG、PNG 或 TIFF。需要客户挑片时，可以生成离线选片册，再导入对方发回的选片单，逐张核对备注。

[图库到交片的完整流程](docs/WORKFLOW.md) · [客户选片页面](docs/media/client.png)

## 安装与项目资料

**0.7.1 Beta 1** · Windows x64 · 简体中文界面 · 未签名

登录有仓库权限的 GitHub 账号下载测试包。[核验并完整解压](docs/INSTALL.md)后，首次联网运行 `Install.cmd`，完成后打开 `Silverlay.exe`。Windows 版本已有 Wine 11 运行记录，实体 Windows 设备仍待验证。

[从源码构建](docs/BUILD.md) · [更新记录](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [第三方许可](THIRD_PARTY_NOTICES.md)
