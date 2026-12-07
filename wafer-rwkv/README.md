# RWKV 晶圆视觉推理与反事实评测

本作品公开一个可复现的视觉实验：在合成晶圆图上训练小型 WKV 模型，将同一背景上的异常移到不同象限，逐图核对预测是否随异常位置改变。另附六道可盲测的工程图问答，覆盖缺陷计数、象限和四邻关系。

- [查看作品报告（PDF）](VisualRWKV_Wafer_Lab.pdf)
- [下载离线交互演示（HTML）](VisualRWKV_Wafer_Lab.html?raw=true)；保存后用浏览器打开。
- [下载复现实验包（ZIP）](Wafer_RWKV_Source.zip?raw=true)，内含模型代码、权重、预测记录、数据生成器和评测材料。

已有的多模态应用代码可见 [RWKV 图像问答工程](https://github.com/Kaymue-commits/RWKV_surveillance_demo/tree/main/RWKV-v7.00)。报告中的指标按模型、数据和任务分别标注。
