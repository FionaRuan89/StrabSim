"""离线查看器（viewer/StrabSim-viewer.html）的数据计算与导出（只读调用已冻结的 sim 包）。

- viz.cases：病例记录 -> 真实 / 拟合病人。
- viz.compute：九方位偏斜、Hess 图数据、剂量-效应、肌肉路径折线。
- viz.export：把数据嵌入 viz/viewer_template.html，生成单文件查看器（python scripts/export_viewer.py）。
"""
