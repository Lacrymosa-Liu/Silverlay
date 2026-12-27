# Silverlay APS-C 校准表与来源

**aps-c.zip** 中的相机、镜头与系数表是对 Lensfun Lens Database 的筛选和转换，作者为 Lensfun 数据库贡献者。原数据库和这里修改后的数据均按 [Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/) 授权。随附 [许可全文](COPYING.CC_BY-SA_3.0)。分发这些表或其改编时，应保留来源、署名、许可和修改说明，并按相同许可分享改编数据。此处许可声明针对数据表。

[上游授权说明](https://github.com/lensfun/lensfun/blob/4305b30012fc9fff7fe167dafd140116837be698/README.md) 区分了数据库、函数库和应用程序。运行时仅含自行编写的映射实现和这份独立的数据，不捆绑 Lensfun 或 lensfunpy 的可执行代码。

## 固定的源版本

源项目 [Lensfun](https://github.com/lensfun/lensfun/tree/4305b30012fc9fff7fe167dafd140116837be698) 的提交为 `4305b30012fc9fff7fe167dafd140116837be698`。生成器对以下文件逐个核验 SHA-256。

- [富士微单机身和镜头](https://raw.githubusercontent.com/lensfun/lensfun/4305b30012fc9fff7fe167dafd140116837be698/data/db/mil-fujifilm.xml)
- [佳能微单机身和镜头](https://raw.githubusercontent.com/lensfun/lensfun/4305b30012fc9fff7fe167dafd140116837be698/data/db/mil-canon.xml)
- [佳能单反镜头](https://raw.githubusercontent.com/lensfun/lensfun/4305b30012fc9fff7fe167dafd140116837be698/data/db/slr-canon.xml)
- [原始许可](https://raw.githubusercontent.com/lensfun/lensfun/4305b30012fc9fff7fe167dafd140116837be698/data/COPYING.CC_BY-SA_3.0)

## 如何转换

- Silverlay 0.7 从上述版本选择与 X-T30 或 EOS R50 的卡口、传感器裁剪系数一致的 19 种机身。保留 36 支 XF/XC、56 支 RF/RF-S/EF-S 直线投影镜头。排除偏心、增距镜和不适用的 ACM 模型。同名镜头优先选择校准画幅与目标接近的记录。EF-S 以不含额外光学元件的转接为前提。
- 使用 [lensfunpy 1.18.0](https://letmaik.github.io/lensfunpy/api/lensfunpy.Modifier.html) 在离线开发环境生成逆向重采样坐标。载入上述 XML 时将带实际焦距的行转换成 v1 可读结构，并禁用系统和捆绑数据库。归一化半径 r 在画面中心为 0，四角为 1。畸变使用 Lensfun 自动缩放，按半径 0 至 3 次项拟合源坐标相对中心的缩放量减 1。横向色差按红、蓝顺序各保存 0 至 2 次项，绿色为基准。每条径向拟合残差上限为半对角线的百万分之一。
- 暗角在 [Lensfun 提供的插值模型](https://letmaik.github.io/lensfunpy/api/lensfunpy.Lens.html) 上按常用光圈和原始节点采样，按裁剪系数之比转换成半对角线归一化的 PA 系数。对焦距离统一取 10 米。增益为 `1 / (1 + ar² + br⁴ + cr⁶)`，运行时限在 1 至 4 倍。变焦镜头保留焦距标定节点和部分中间值。运行时在相邻节点内线性插值，超范围时停用该项。数据舍入、固定对焦距离、插值和增益上限会造成与直接调用 Lensfun 的差别。
- 表格只读，按镜头懒加载。每个镜头一份 JSON，只用数值和名称，不加载 Python 序列化对象。主程序缺少数据时停用校正并显示原因，未启用校正的配方仍可渲染。

在独立开发环境安装 NumPy 2.2.6 和 lensfunpy 1.18.0，将上列四个源文件按原名放入同一目录。在工程根目录运行 `python app/tools/bake_optics.py D:\lensfun-snapshot`。原始 XML 与生成脚本均无需用户在日常运行时安装。
