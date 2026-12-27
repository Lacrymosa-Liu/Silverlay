# Portrait work · 人像精修

[Skin · 肤质](media/skin-zh.png) · [Hair · 头发](media/hair-zh.png) · [Flyaways · 去碎发](media/edge-zh.png) · [205 control entries · 参数表](portrait-controls.csv)

## Make a reference edit · 先试修一张

Select a detected face and press **D** to inspect it. Start with the desired direction in **智能**. Six looks in each of two portrait families can change the treatment of texture, light, face geometry and makeup. They are editable starting points. Try disabling makeup and scene grading to judge skin, shape and expression separately.

在精修页先选人物，按 **D** 查看脸部。「智能」中的女士与男士人像各有六个风格，区别包括肤质、光影、比例和妆感。比如商务精英会控制反光、保留眉骨和胡须，元气幼态和英气质感的结构取向不同。可以关掉妆容与全图调色，单独比较肤质和比例。

- The local style suggestion was designed for adult portraits. It can misread presentation, including on profiles or under unusual light. It cannot determine anyone's identity. Use the manual direction that fits the sitter or **通用 · 不分型** to skip automatic classification.  
  自动风格建议面向成人肖像。侧脸、特殊光线或造型可能让建议失准。请根据本人意愿和拍摄要求手动选择，或用「通用 · 不分型」跳过自动分型。
- **92** for retouch and **74** for shape are the settings used in the skin checks. They are strength inputs, not a percentage change in face size. Individual controls are limited by what can be located on that face. Set shape to zero if proportions should stay unchanged.  
  肤质对照使用美颜力度 **92**、塑形力度 **74**。它们表示请求力度，不能理解成脸部尺寸改变的百分比。可见区域、五官比例和遮挡都会影响结果。需要保持原有比例时请将塑形力度设为零。
- Compare the cheek to the neck and hands in the same light. Pay attention to the transition under the eyes and at the jaw. Check eyelids, teeth, spectacles, fingers and straight background lines at 100%.  
  结合相同光线下的脖颈与手部判断肤色。检查眼下和下颌的明暗过渡，在 100% 视图查看眼睑、牙齿、镜框、手指与背景直线是否自然。

[![Cheek texture with makeup off](media/skin.png)](media/skin-zh.png)

## Hair · 头发

The **头发** workspace is person-specific. Open [shape controls](media/shape-panel.png) or [flyaway controls](media/flyaways-panel.png). A zero slider preserves the corresponding step. Automatic correction may be withheld if the boundary is ambiguous. Change one group at a time.

头发面板按人物调整。点开[发型面板](media/shape-panel.png)或[去碎发面板](media/flyaways-panel.png)看实机控件。零档关闭对应调整。边界不可靠时可能保留原状，建议逐组试修。

| Control · 控件 | How to judge the result · 看哪里 |
| --- | --- |
| Hairline · 发际线 −100…100 | Negative lowers the visible line toward the brows. Positive raises it. Inspect the temples. 负值向眉毛降低，正值向头顶抬高。检查两侧额角，刘海盖住发际线时可能不处理。 |
| Crown and sides · 颅顶及两侧 −100…100 | Shape the full crown, the top alone or the sides. Inspect nearby walls and shoulders. 可分别调整颅顶整体、仅头顶及左右发量，注意背景和肩膀边缘。 |
| Part fill · 发缝填充 0…100 | Compare the part with neighbouring strands. Retain some visible scalp. 对照左右发束，别把分缝填成整块。 |
| Flyaways · 去碎发 0…100 | Treat skin and background separately. Use local restoration for an edge that looks too clean. 人物区域和背景区域分别控制，过度时用局部擦回恢复自然短发。 |
| Finish and tint · 发质与发色 | Check highlights, wisps and colour spill at the ends. Choose a shade before increasing its amount. 调整光泽、柔顺、发丝整理和发色统一。选好颜色再调染发程度，检查发梢渗色。 |

[![Before and after for flyaways, a part and a colour pass](media/hair.png)](media/hair-zh.png)

## When to back off · 哪些情况要减弱

Watch fine highlights on skin, dense crossing strands and areas next to a veil. Reduce the relevant slider when texture starts looking flat or an edge breaks into short pieces. A left-over strand is sometimes preferable to a gap in the outline. Reopen the delivered file and check it again.

皮肤高光变平、发束交叉处出现断点、靠近头纱的边缘变空时，优先调低对应项。少留一根散丝有时比破坏整体发型更合适。导出后请重新打开成片复查。首测没有自动白发修复。

[Visible limits and acceptance notes · 局限及验收记录](validation/README.md)
