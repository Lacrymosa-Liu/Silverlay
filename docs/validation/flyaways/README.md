# 去碎发实拍回归

## 样本和判读

[sources.csv](sources.csv) 单独列出每张原片的作者、原始文件页、许可、SHA-256 和分组。
34 张开发片、35 张保留片在调参前分组，原片哈希互异。均来自 Wikimedia Commons，含不同光线、肤色、
发色、短发、卷发、迎风造型、眼镜、饰品、格纹、手和砖墙等。来源页的摄影许可独立于代码许可，
不含肖像代言授权。原片及处理图均留在测试机仓库外。部分照片可能已由摄影师修饰。

[marks.json](marks.json) 记录按 EXIF 方向展开后的原图像素坐标。开发片的 16 段目标线和 63 个
保留框由开发助手逐图目视选取，沿手描路径在局部找峰、再看原片修点。没有独立人类修图师复核，
也没有将自动检测结果作为真值。欢迎修图师按同一格式另存、复核。标注稀疏，未标区域不能算负样本。

- `remove` 每项为名称、明暗极性、半径和折线。首选打断视线的离群单丝、跨过皮肤或外套的乱发。
- `keep` 每项为名称和左、上、右、下边界，右和下不含。保留自然发际线、刘海、卷曲、风吹方向、
  眉睫、皮肤纹理、表情、褶皱、首饰、缝线和背景结构。允许框内存在需要进一步判读的孤丝。
- 看全图、相同坐标的原大局部和开关前后。重点找断茬、黑白描边、皮肤发糊、重复纹理、砖缝错位。
  参考 [Digital Camera World 的发型修饰示例](https://www.digitalcameraworld.com/tutorials/portrait-photography-retouching-workshop-ii-retouch-hair-like-a-pro)
  和 [Aftershoot 的示例](https://aftershoot.com/blog/how-to-edit-flyaway-hair/)。

## 离线复测

按 [构建说明](../../BUILD.md) 配好依赖与本地模型，用文件页的**原始文件**在仓库外准备
`$PHOTOS/07.jpg` 等。每张处理前后都会核验摘要。命令从仓库根目录执行，输出目录必须尚不存在。
保留集用 `--split holdout`，开发时不要用它挑参数。可通过 `--ids` 只测试已备齐的同组样本。

```bash
git worktree add --detach "$BASE" b899d9abd5ae024f27b568a0deecf615eace9135
python "$BASE/app/tools/build_pixels.py" --target linux
python app/tools/build_pixels.py --target linux
export QINGYING_GPU=0
check=app/tools/check_flyaways.py
PYTHONPATH="$BASE/app" python "$check" "$PHOTOS" --out "$RUN/base" --edge 2200 --crops
PYTHONPATH="$PWD/app" python "$check" "$PHOTOS" --out "$RUN/new" --edge 2200 --crops --baseline "$RUN/base"
PYTHONPATH="$BASE/app" python "$check" "$PHOTOS" --out "$RUN/base-native" --crops --ids 07 10 23 27 44 46 50 75 80
PYTHONPATH="$PWD/app" python "$check" "$PHOTOS" --out "$RUN/new-native" --crops --ids 07 10 23 27 44 46 50 75 80 --baseline "$RUN/base-native"
```

核对启动时的 Engine 路径。基线和待测版需使用相同的输出边长、强度及构建方式。检测用批处理的人脸
入口，选择第一张脸并保护其余人。以 Silverlay 渲染器输出的浮点 sRGB 比较，关闭其他调整，
同时开启人物和背景去碎发，默认 100，可用 `--strength 65` 另跑中等强度。无脸列作跳过。
`--edge` 仅缩放输出，分析仍使用原片。日志包括每片状态和总计，`--crops` 另存私有的变化位置图、
无标记对照 PNG 和浮点数据。对照从左至右为原图、可选的旧自动结果、新自动结果、描线结果。

描线参考调用同一引擎的 `hair_cleanup_amount=100`。传入基线时锁定旧版描线参考，逐像素核对原图。
仅对当前笔触覆盖、手动版任一通道改动超过 2/255 的像素计算
`1 − L1(自动, 描线) / L1(原图, 描线)`，各笔等权。完全吻合为 1，未改为 0，负数表示偏离更远。
没有可计改动的笔触记为空。该值衡量与指定修饰的接近程度，不能说明被遮挡的实际纹理。
另计同一阈值下保留框、五官保护区的变动像素，框重叠时可能重复计数。框选候选取双极性，无默认选中，
超过 100 万像素的框跳过候选检查。框内改动和候选均需目视复核，不直接当成误删率。

## 基线 b899d9a

Linux x86-64，四核 CPU 配额，Python 3.12.14，依赖按 requirements-check.txt 固定，使用本地
CPU 像素库，MediaPipe 加载 Debian 13 的 libGLESv2。强度 100。

| 检查 | 2200 长边开发片 | 原尺寸有描线的开发片 |
| --- | ---: | ---: |
| 检出脸 / 输入 | 29 / 34 | 9 / 9 |
| 更接近描线的段数 | 9 / 16 | 9 / 16 |
| 平均接近度 | 0.2541 | 0.2540 |
| 有改动的保留框 / 计入框数 | 12 / 63 | 6 / 28 |
| 保留框内变动像素合计 | 2,898 | 5,121 |
| 保留框内提出的候选 | 52 | 37 |
| 可核验的五官区改动 | 0 | 0 |

09、63、64、66、69 无脸。67 的近距离截断脸缺少可靠五官保护，单列不计入五官像素。
原大检查见 07 砖缝和雀斑有误动，预览还见 56 额纹误动，07 深色衣物上的两条亮丝、50 肩头、80 颈部漏掉，
50 面颊仅修复部分。07 和 09 的基线重跑还覆盖了原片匹配、无脸和局部对照路径。

## 曲线定位检查

`stray_lines` 在短切线方向积累明暗响应，沿局部法线估计亚像素中心，把相互最匹配的两端连接成有序曲线。
短缺口两边方向必须相容，长缺口还需同极性证据。最后比较曲线内外的对比度、弯折和纹理起伏。
实现只用 NumPy 和现有 OpenCV，未增加权重或运行时下载。
参考 [Steger 的曲线中心定位研究](https://ieeexplore.ieee.org/document/659930/) 和
[SharpRazor 的不同明暗发丝处理讨论](https://pmc.ncbi.nlm.nih.gov/articles/PMC10234178/)。
[已有头发分割模型](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20-%20Hair%20Segmentation.pdf)
和[多类模型](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)
的粗概率图适合限定材质和保护范围，原图信号承担单根定位。

从 app 运行 `python -m pytest -q tests/test_stray_lines.py tests/test_stray_auto.py`，27 项通过。
带颗粒、振幅 7/255 的细弧在两种极性下第 95 百分位纵向偏差均小于 0.5 像素。交叉测试检出两条主线，
额外的相反极性旁瓣被拒绝。开发片逐段叠线检查中，07 亮丝、44 低反差弧线和 80 颈部均出现连续轨迹，
10 额头和 50 肩头仍有断点。此阶段只检查定位，不据此判定修复成功。

## 局部重建检查

细笔触在 16 个方向找同材质的成对可用像素，以两侧颜色、梯度和跨度筛选插值方向。
纹理明显时再比对原有采样带内的邻近块，解释力低时放弃复制。微细纹理取自同一可用带的完整邻域。
所有匹配排除笔触、保护区及不透明度不足的像素。大笔触及无法配对的位置沿用原有浮点 NS 修复。
局部块匹配思路参考 [Criminisi 等的纹理及结构延续研究](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/criminisi_cvpr2003.pdf)。

```bash
check=app/tools/check_flyaway_repair.py
PYTHONPATH="$BASE/app" python "$check" "$PHOTOS" --out "$RUN/repair-before" --crops
PYTHONPATH="$PWD/app" python "$check" "$PHOTOS" --out "$RUN/repair-after" --crops
```

在七块原片上分别叠加相同的明、暗模拟弧线，用已知中心线驱动实际描线修复。下表是两种极性的均值，
MAE 是弧线核心相对原片的 RGB 平均绝对误差，单位 1/255。细节比是修复后与原片的拉普拉斯 L2 范数比。
接近 1 表示高频总量接近，仍需看对照中的接缝和重复。它不证明被遮挡的毛孔或噪声逐像素恢复。

| 材质 | 原 MAE | 新 MAE | 原细节比 | 新细节比 |
| --- | ---: | ---: | ---: | ---: |
| 07 皮肤 | 3.51 | 3.16 | 0.48 | 0.55 |
| 07 砖墙 | 5.77 | 5.58 | 0.31 | 0.72 |
| 34 黑白颗粒 | 25.61 | 28.06 | 0.06 | 0.44 |
| 45 深色区域 | 1.90 | 1.90 | 0.12 | 0.56 |
| 50 面颊 | 4.78 | 4.56 | 0.37 | 0.47 |
| 80 颈部 | 5.15 | 5.28 | 0.12 | 0.57 |
| 80 针织 | 5.40 | 4.29 | 0.86 | 0.83 |

34 的随机颗粒和 80 颈部误差上升，细节比改善。黑白高颗粒区仍能看见修饰痕迹。
原大检查另见肩头阴影交界的浅印。局部匹配增加了计算量。
`test_stray_restore.py`、`test_hair.py`、`test_hair_masks.py`、`test_hair_protect_persist.py`
和 `test_hair_studio.py` 共 69 项通过，含相位、单侧遮挡、保护区供色及亮暗笔触测试。

## 人物区域接入

保留原有额头和脸侧的几何限制。肩颈只在可信的人体皮肤上检测，跨过阴影要有两端已确认的同向发丝。
衣物只接受靠近头发、两侧颜色与材质相容的孤丝。单根曲线带着明暗极性和测得的宽度投回输出坐标，
按材质从当前渲染的未选中像素重建。未新增参数。`hair_stray_face` 的现有提示仅提皮肤，
现在还可处理衣物上的发梢，后续可由界面维护者同步提示。

背景仍使用基线算法。沿用上面的基线描线参考，强度 100，原大 9 片的平均接近度从 0.2540 到
0.6135，16 段都有正值。保留框从 6/28 变为 3/28，变动像素从 5,121 到 4,663，
其中 4,658 个仍在 07 的砖墙框内。50 肩头从 0 到 0.8565，80 颈部从 0 到 0.6494。
07 衣物上的两根亮丝首轮修复后发根仍有残段，10 额头浅丝接近度仅 0.2497。

2200 长边开发集平均接近度 0.6154，保留框从 12/63 降至 8/63，框内变动像素却从 2,898
增至 3,511，其中 1,395 个落在 56 的项链框。原大对照可见颈部发丝穿入该框，浅蓝色珠子保留，
不能将整框改动都算作发丝命中或饰品误删。两种尺寸可核验的五官区变动均为 0。
在 app 运行以下检查，164 项通过。

```bash
python -m pytest -q tests/test_stray*.py tests/test_hair.py tests/test_hair_candidates.py \
  tests/test_hair_guided*.py tests/test_hair_studio.py tests/test_hair_guard_roundtrip.py \
  tests/test_hair_protect_persist.py tests/test_natural_finish.py
```

## 背景与外轮廓

在与头发连通的外侧搜索两种明暗的曲线，长发梢可以延伸到原横向搜索窗之外，仍需满足与发束的
距离限制。两侧缺少有效背景的端点先裁掉，再检查剩余曲线。接近直线的短段必须有已经确认的同向、
同极性连接。发丝交汇处一起求解，按输出分辨率分块取样，邻接块共享可见区域。

| 强度 100 | 2200 长边开发片 | 原尺寸有描线的开发片 |
| --- | ---: | ---: |
| 检出脸 / 输入 | 29 / 34 | 9 / 9 |
| 更接近描线的段数 | 16 / 16 | 16 / 16 |
| 平均接近度 | 0.6758 | 0.6772 |
| 有改动的保留框 / 计入框数 | 1 / 63 | 0 / 28 |
| 保留框内变动像素合计 | 1,394 | 0 |
| 可核验的五官区改动 | 0 | 0 |

原大 46 跨砖墙长弧从 0.1943 到 0.7578。首轮按像素筛掉颜色不合的供色点时，发根残留黑点，
改为沿法线确认两侧可用性后黑点消失。10 浅色背景前的亮丝从 0.7827 到 0.8544，
75 暗色背景的亮丝从 0.5974 到 0.8320。07 亮丝进入头发后仍有残留，接近度 0.4527。
预览唯一有变化的框是 56 项链。原大 9 片没有包含 56。另有 9 张检出脸的开发片没有产生可计改动，
其中有保守放弃的场景。保留框外的未标发丝仍可能去留有误。

分块优化前后 16 个原大对照区的浮点结果逐像素相同。以上测试命令共 176 项通过。
新增用例覆盖变反差的细线和直线、同色及异色交叉、墙面渐变和接缝、回卷、手部和只读透明通道。
两条模拟暗丝的交叉用例按两根核心的并集计分，残余 RGB 绝对误差是原始误差的 9.9%，
仍有靠近发束的短段未消除。高密度外缘处理较慢，不能据此推断 Windows 性能。

## 框选候选的正负对照

给实拍命令增加 `--review`，对目标线的外接框加长边 5.8% 的留白，每侧限制在 70 到 230 像素。
运行用户框选入口的双极性候选，统计落在同极性建议中心线两像素内的标线比例，另记覆盖过半的段数。
这是已知局部区域的查找能力。候选没有默认选中，也不进入上表的自动修复。
旧版原大 6/16 段覆盖过半，平均覆盖 0.3676，2200 长边分别为 3/16 和 0.1451。

另用 Sk Imran Hossain、Sudipta Singha Roy、Jocelyn De Goër De Herve、Robert E. Mercer
和 Engelbert Mephu Nguifo 的 [500 对影像和发丝掩码，v2](https://doi.org/10.17632/j5ywpd2p27.2)，
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原始 ISIC 2018 选片为 CC0。
[作者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10293994/) 说明初稿由模型生成，
三名标注者参与纠错。测试只读两组配对 PNG，未使用该数据集附带的代码和模型。
这组近距离皮肤影像用来检查遮挡、交叉和细线位置，无法评估人像发型去留或复原后的美感。

在仓库外准备 [Ahmed F. LAGHA 的同版镜像](https://www.kaggle.com/datasets/ahmedfouadlagha/a-skin-lesion-hair-mask-dataset/data)
的 ZIP 文件。脚本校验 1,000 个 PNG 的联合摘要，按 PNG 文件名的 SHA-256 首字节小于 52 分配
85 对开发样本，其余 415 对保留。输出在本地，附加 `--crops` 可检查候选叠线，绿线在标注内，
红线在标注外。保留组附加 `--split holdout`。

```bash
check=app/tools/check_flyaway_masks.py
PYTHONPATH="$BASE/app" python "$check" "$ZIP" --out "$RUN/masks-before" --crops
PYTHONPATH="$PWD/app" python "$check" "$ZIP" --out "$RUN/masks-after" --crops
```

固定 512 × 512 全框、双极性和默认候选上限。按像素并集累计，中心线精度为预测中心线中位于
标注内的比例，笔触精度为半透明度以上笔触中位于标注内的比例，覆盖为标注面积中被这些笔触覆盖的比例。
单条建议中心线至少 75% 落在标注内才计为该条匹配。旧版在 85 对上提出 720 条，其中 623 条匹配，
中心线精度 90.58%，笔触精度 72.83%，覆盖 10.88%。目视见刻度、反光处有误选，密集短线漏检。
