<h1><img src="app/qingying/assets/silverlay.svg" width="34" alt=""> Silverlay</h1>

**从选片到交片，把人像精修留在本机。**

[**下载 Windows x64 测试版**](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip) · [看 32 秒实录](docs/media/workflow.mp4) · [English](README.md)

[![两组实拍同位置对照。上图淡化额前碎发，下图将卷发从铜棕调成鸢尾蓝紫，发束的高光仍然可见。](docs/media/portrait-details.jpg)](docs/media/hair-zh.png)

*两张实拍的匿名局部，每组左右取自同一位置。摄影来自 Pexels 的 Pro5 vn 和 Jeremy Royan。[参数和署名](docs/media/README.md)*

Silverlay 是为独立人像摄影师和小型工作室做的开源修图软件。挑片、精修、同步和核对客户备注都在同一份项目里完成。个人试用也无需订阅修图服务。

## 整组统一光色，每个人分开修

**先看额前的两根碎发。** 人物和背景可以分开处理。上图人物区域开到 100，靠近发根仍有一点淡痕。下图把卷发改为鸢尾蓝紫，沿着发卷看，高光和深色发束依然分得开。[放大看肤质](docs/media/skin-zh.png) · [看发型边缘](docs/media/edge-zh.png)

**一张调好，挑着同步。** 只把光线和色彩带到整组，肤质、脸型和妆容留给每位人物单独调整。导出前可以[并排检查三张照片](docs/media/survey.png)。原片和编辑参数分开保存。

## 客户选了两张，备注跟着第二张回来

客户打开一个离线网页，挑中两张，在第二张写下「保留红色花朵，做一张横版」。下载选片单发回后，摄影师导入文件，就能看到备注对应的原片，核对后再确认。

[![真实回传核对窗口。两张照片匹配到原片，第二张保留客户的横版要求。](docs/media/reply.png)](docs/media/client.png)

[看客户看到的页面](docs/media/client.png) · [跟着走完一组交付](docs/WORKFLOW.md)

## 用一张副本试修

**首个测试版 · 简体中文界面 · Windows x64，未签名。** Windows 程序已在 Wine 11 下运行，实体 Windows 和 RTX 4060 Laptop 仍待实测。

1. 登录有私库权限的 GitHub 账号，[下载 Windows ZIP](https://github.com/Lacrymosa-Liu/Silverlay/archive/863f1801979b269aa0cf3c10aaa2b4468344f114.zip)。[核验并解压](docs/INSTALL.md)后，首次联网运行 `Install.cmd`，完成后双击 `Silverlay.exe`。
2. 拖入一张有权使用的人像副本。按 `E` 进入精修，打开「头发 → 去碎发」，拖动「人物区域」，按 `Y` 查看前后对比。随包两张风景样片可用于试同步和交付。
3. 多选同组照片，点「同步到选中」，只勾光线与色彩。导出前用 `Ctrl+S` 保存项目。

[安装和硬件](docs/INSTALL.md) · [人像精修](docs/RETOUCH.md) · [效果实测与局限](docs/validation/README.md) · [隐私说明](SECURITY.md)

[源码构建](docs/BUILD.md) · [批处理与 MCP](docs/MCP.md) · [更新记录](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [GPL-3.0-or-later](LICENSE) · [其他许可](THIRD_PARTY_NOTICES.md)
