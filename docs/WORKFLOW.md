# From a shoot to a client selection · 从导入到客户回传

[Watch the 32.5 s recording · 观看 32.5 秒实录](media/workflow.mp4) · [Bilingual captions · 双语字幕](media/workflow.srt)

## 01　Cull · 选片

Drop photographs into the gallery or use `Ctrl+Shift+O` for a folder. Use `G` for the library and `C` to compare two to four selected images. `Ctrl+Shift+K` opens assisted culling. Check the nearer eye and the moment of the expression yourself. A blink suggestion can also be a smile.

把照片拖入图库，或用 `Ctrl+Shift+O` 导入目录。按 `G` 回图库，多选两至四张后按 `C` 对照。`Ctrl+Shift+K` 启动智能选片。重点看离镜头更近的眼睛和表情瞬间，笑眯眼也可能被标成闭眼。

| Shortcut | Action | 操作 |
| --- | --- | --- |
| `P` / `X` / `U` | Keep, reject, clear the flag | 留用、排除、清除旗标 |
| `0–5` / `6–9` | Rating, colour label | 星级、色标 |
| `E` / `Y` | Editor, before/after divider | 精修、拖动分割线 |
| `Ctrl+S` / `Ctrl+Alt+S` | Save project, save individual recipe | 保存项目、另存单张配方 |
| `Ctrl+Shift+S` / `Ctrl+Shift+E` | Group sync, export | 同步参数、导出 |

[![Gallery with twelve study frames](media/library.png)](media/library.png)

## 02　Edit the first frame · 先修一张

Select a master. In **光线** set exposure, highlights and shadows. In **色彩** adjust white balance, vibrance and curves. The video uses +0.95 EV, highlights −32, shadows +36 and vibrance +24 on two crops of the R50 garden scene and a wider view. Watch the clipping indicators and judge skin and texture at full size. For portraits see [retouching](RETOUCH.md).

选择主图。在「光线」调整曝光、高光和阴影，再到「色彩」调整白平衡、自然饱和度和曲线。实录选用佳能花园照片的三种构图，设置为曝光 +0.95 EV、高光 −32、阴影 +36、自然饱和度 +24。留意剪切提示，放大检查皮肤与细节。人像请读[精修说明](RETOUCH.md)。

The last clear render can remain visible while another render is running. Check that processing has finished before judging a slider. A RAW proxy and final decode may differ, particularly in noise and fine hair. Recheck the export.

等待计算时，画布可能保留上一次的清晰结果。先等当前调整完成，再判断滑杆效果。RAW 预览与原尺寸显影可能在噪点和细发丝上不同，应核对导出文件。

## 03　Transfer only the intended groups · 只同步需要的组

Keep the master active while Ctrl-clicking additional thumbnails. Choose **同步到选中**. For a shared grade select light and colour, leaving local work on each photograph. A fixed preset can overwrite defaults in selected groups. An adaptive preset recomputes eligible controls on the target. Check the [examples](../examples/README.md).

保持主图为当前照片，按住 Ctrl 继续选择缩略图，点击「同步到选中」。只统一光色时勾选光线与色彩，保留每张图原有的局部处理。固定预设会覆盖所选组内的默认值，适配预设按目标人物重算适用项目。可试用[示例预设](../examples/README.md)。

![Three images in the comparison workspace](media/survey.png)

## 04　Deliver · 导出

Save the `.qystudio` project. Choose the range, new destination, filename template, ICC profile, depth, size and collision policy. JPEG is 8-bit. PNG and TIFF can be 8 or 16-bit. Check representative outputs before releasing a job. If a queued export fails, use the saved job to review unfinished items. Keep the originals and any linked LUTs available.

保存 `.qystudio` 项目，选择导出范围、新目录、命名规则、ICC、位深、尺寸和同名处理。JPEG 为 8 位，PNG 与 TIFF 可用 8 位或 16 位。发布前抽查代表性成片。中途中断时核对保存的队列，只重试未完成项。请保留原片及引用的 LUT。

## 05　Review a returned selection · 客户回传

1. In the library, open **客户选片** and create a proof book. A single HTML file contains the previews. Send it yourself through a channel appropriate to the job.  
   图库中点「客户选片」制作选片册。生成的单个 HTML 包含小样，由工作室自行发送。
2. The client opens the HTML in a browser, selects frames, adds notes and downloads the selection list. They send the `.slpick.json` file back. Nothing is submitted automatically.  
   客户在浏览器中打开 HTML，选图、写备注、下载选片单，再自行交回 `.slpick.json` 文件。
3. Return to the same work folder and project. Read the selection file, review mismatches, then choose whether to append notes and set keep flags. Save again.  
   回到原工作目录与项目，读取选片单。先核对原图和差异提示，再决定是否追加备注、标记留用。最后再保存项目。

[![Two returned selections ready for review](media/reply.png)](media/reply.png)

The local `Proofs` folder connects proof numbers to originals. Keep a copy. A person receiving the HTML can extract the included images. Send only the resolution and content appropriate for that client. [Privacy](../SECURITY.md)

本机 `Proofs` 目录用于把选片编号对应到原片，请备份。接收 HTML 的人可以提取内嵌图像，请只交付合适的内容和分辨率。[隐私说明](../SECURITY.md)
