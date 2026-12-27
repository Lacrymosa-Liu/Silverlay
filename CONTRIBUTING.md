
# Contributing · 参与贡献

Start with the [build instructions](docs/BUILD.md), [test evidence](docs/validation/README.md) and [privacy guide](SECURITY.md). Beta 1 is frozen for feature work. Keep new functionality on a branch intended for the next test cycle.

请先阅读[构建说明](docs/BUILD.md)、[实测记录](docs/validation/README.md)和[隐私说明](SECURITY.md)。首测不增加功能，新功能在面向下一版的分支开发。

## A useful report · 问题反馈

Give the release or commit, OS, display scaling, CPU or OpenCL mode, input format, expected result and exact steps. Describe the region you examined at 100% and whether the problem survives an export and reopen. For a crash include only the relevant sanitized error. Use a synthetic or clearly licensed example with no private metadata.

说明版本或提交、系统、显示缩放、CPU 或 OpenCL 模式、文件格式、预期和复现步骤。画质问题请说明 100% 视图中观察的位置，以及导出重开后是否仍然存在。崩溃请只附脱敏的必要错误。使用合成测试图或授权明确且不含隐私元数据的样例。

## A reviewable change · 提交修改

1. Scope each change to a single problem. Include a regression test. Preserve existing recipes or document a migration with reference renders. A neutral slider must not alter the image.
2. Check original-file hashes, undo, redo, reopening and export. For visual changes inspect a consistent crop at preview and output size. Record undesirable examples as well as improvements.
3. Keep photos, face caches, generated builds, credentials and environment files out of Git. Include attribution, license, source, hash and transformations for any new model or data.
4. Describe what you ran, any skips and where hardware verification is missing. Contributions to the application are under GPL-3.0-or-later. Only contribute material you can license.

每次只处理一个明确问题，附回归测试。保持旧配方可读，必要时提供迁移方案及效果对照。零档不得改变原图。检查原片摘要、撤销重做、重新打开和导出，按相同位置比较预览和成片，保留失败样例。不要提交个人照片、人脸缓存、编译产物或凭据。新模型与数据须附来源、许可、摘要和改动说明。说明实测环境和跳过项。应用贡献适用 GPL-3.0-or-later，请确认自己有权提供相关内容。
