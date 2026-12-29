
# Images and recording · 界面、样图与实拍资料

[**0.8 start screen · 0.8 启动页**](welcome-080.png)　Qt desktop capture at 175% with no photo loaded. All six film rolls are drawn in Silverlay. 启动页实测截图，六卷胶片由程序绘制，未加载照片。

[**Winter Light · 冬光**](winter.md)　A colour grade on a real portrait by [Rondell Melling](https://pixabay.com/photos/woman-portrait-model-hairstyle-837156/), with a preset exported by Silverlay. 这是早期版本的调色示例。查看光色参数、预设及照片许可。

[32.5 s workflow · 32.5 秒操作实录](workflow.mp4) · [Bilingual captions · 双语字幕](workflow.srt) · [Validation · 验证](../validation/README.md)

The silent video is cut from an actual Qt session and its generated client page. It condenses elapsed time. The bilingual strip is an editorial caption outside the application frame. No UI was redrawn. The twelve JPEG views are study crops of just two RAW files. They demonstrate the workflow, not twelve independent camera tests.

实录来自真实操作的桌面程序和它生成的客户选片页，经过加速、节选，无音轨。双语字幕位于应用画面外。图库中的十二个画面由两张 RAW 裁出，用于演示操作，不代表十二次独立拍摄。

| View · 查看 | What was captured · 内容 |
| --- | --- |
| [Library](library.png) · [Marks](ratings.png) | Test library and a separate set of six RAW files with five XMP mark matches. 练习图库，另有六张 RAW 的图库截图，五张读到 XMP 标记。 |
| [Editor](editor.png) · [Split](compare.png) · [Survey](survey.png) | Linux, Qt 6.9.2, 1600 × 900. 编辑、分割线和三张同步后对照。 |
| [Windows split](wine/compare.png) · [Windows RAW gallery](wine/gallery-raw.png) | Actual x64 app under Wine 11. Windows 程序在 Wine 下的真实窗口。 |
| [Flyaways](flyaways-panel.png) · [Shape](shape-panel.png) | Inspector crops from separate 1366 × 768 runs. 真实头发面板局部，发型页发际线 −38、发缝 74、整体 42、左右各 28。 |
| [Client page](client.png) · [Review](reply.png) | Two picks, one note, reconciled back in the desktop. 客户选两张、写一条备注，回桌面核对。 |

## From one camera frame · 同片对照

![Two crops, original and processed](summer.jpg)

The recording's first three outputs are [Willow](delivery/Summer_001.jpg), [Poppies](delivery/Summer_002.jpg) and [Garden](delivery/Summer_003.jpg). In the plate, the two right-hand images use the first two exports. Replaying their saved settings yielded identical decoded RGB. Independently encoded files can differ in ICC creation time. The same light and colour settings were transferred, with +0.95 EV, highlights −32, shadows +36 and vibrance +24.

实录前 3 张成片依次为[柳树](delivery/Summer_001.jpg)、[花丛](delivery/Summer_002.jpg)、[庭院](delivery/Summer_003.jpg)。上图右列使用前两张成片，同一配方重导后解码 RGB 完全一致。不同进程重新编码时，ICC 创建时间可能使文件摘要不同。同步参数为曝光 +0.95 EV、高光 −32、阴影 +36、自然饱和度 +24。

**Camera sources · 摄影来源**  
[raw.pixls.us](https://raw.pixls.us/) lists the six entries in [our source register](../raw-sources.json) under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The recording uses Canon EOS R50 6647 and Fujifilm X-T30 3069. The separate [Windows test archive](../validation/wine/README.md) uses 6646 and 3069. The [sample images and hashes](../../samples/credits.json) are metadata-free Silverlay exports with an sRGB profile. The original RAWs are not distributed here.

六张相机样片均登记为 CC0 1.0，清单包含来源和摘要。录屏使用 6647 与 3069，Windows 验收使用 6646 与 3069。随包样片为 Silverlay 输出的带 sRGB 配置、无相机 EXIF 的 JPEG，不含原始 RAW。

## Portrait field notes · 人像实修笔记

[Hair detail comparison · 发丝实拍对照](portrait-details.jpg) uses forehead detail by Pro5 vn and curl detail by Jeremy Royan, both via Pexels. The two rows are separate photos. Headline crops use the same two renders as the detailed hair plate. 额前碎发与发色两组局部来自下方头发讲义的同批输出。

| English | 中文 | Inspection · 核查点 |
| --- | --- | --- |
| [Skin](skin.png) | [肤质](skin-zh.png) | Look at the midtones, retained pores and lost highlight texture. 看中间调、毛孔和高光处的纹理损失。 |
| [Hair](hair.png) | [头发](hair-zh.png) | Skin flyaways 100, part fill 70, Iris tint 78. 人物区去碎发 100、发缝填充 70、鸢尾蓝紫 78。 |
| [Edge](edge.png) | [发型边缘](edge-zh.png) | Background 100 for the photo pair. Separate controls screenshot at 90 and 92. 照片只开背景区域 100，右侧界面是另一组 90 和 92 的联调。 |

The skin comparisons are enlarged details from 1440 px previews with retouch at 92 and shape at 74, makeup, scene grade and hair adjustment disabled. Corresponding crops use matching image coordinates. Shape changes can move texture inside the crop. Hair samples come from full-resolution renders. No additional retouching was used for the plates. A narrow crop cannot establish an overall aesthetic result.

肤质来自长边 1440 像素预览，美颜力度 92、比例 74，关闭妆容、场景调色和头发。对照使用相同坐标及倍率，塑形开启时局部纹理可能移动。头发来自原尺寸渲染。讲义未额外磨皮或加工画质，无法从匿名局部评价整张脸。

**Photography credits · 摄影署名**  
The instructional plates incorporate non-identifying details from photographs by SHVETS production, Đức Trung Đào, Pro5 vn, Ron Lach and Jeremy Royan on Pexels. See the [license](https://www.pexels.com/license/) and [terms](https://www.pexels.com/terms-of-service/). Original portraits, isolated source crops, face landmarks and photo-specific project files are excluded. These photographic details remain under their own terms. Do not extract or redistribute them as stock, training data or endorsements. No independent advertising release for identifiable faces is claimed.

教程采用以上摄影师作品中无法识别人物的局部。保留原片署名与摄影作品本身的许可。未附完整肖像、单独原始裁片、人脸定位或关联项目。请勿拆解用于素材分发、训练或广告背书。没有对可识别肖像取得独立广告授权的声明。
