# 鲜知 FreshMind · 冰箱食材视觉识别与决策原型（Demo）

> **「今晚吃什么，冰箱替你想好了。」**  
> 一套面向存量家庭冰箱的轻量化视觉识别与菜谱决策原型：无需更换整机，通过端侧抓拍 + 视觉识别 + 临期优先打分算法，自动打通「库存感知 → 临期预警 → 菜谱推荐 → 缺料补货」。

---

## 核心亮点

- **双阶段本地视觉流水线**：结合 **`YOLOv8s-seg` 实例分割** 与 **`ResNet50` 细粒度作物分类**，端侧单帧推理耗时 **< 0.8s**。
- **开箱支持 58 类常见家庭生鲜与调味品**：覆盖绿叶菜、瓜果、根茎、水果、乳品饮品、瓶装调味品及熟食剩菜，云端协同大模型可扩展至 **2000+ 长尾品类**。
- **临期优先菜谱决策公式**：自动将识别结果与保质期衰减权重代入打分公式：
  $$\text{最终得分} = \text{食材覆盖率} \times \text{临期因子} \times (1 + \lambda \times \text{菜系匹配度})$$
  输出 Top-3 今晚推荐菜谱并自动生成缺料购物清单。

---

## 快速运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行示例冰箱图像推理（自动使用 GPU / CPU）
python freshmind_demo.py

# 或指定自己的冰箱照片
python freshmind_demo.py --image path/to/your_fridge.jpg
```

运行后将在 `outputs/` 目录生成可视化结果图与结构化库存/菜谱 JSON。

---

## 目录结构

```text
FreshMind_Demo/
├── freshmind_demo.py          # 双阶段视觉识别 + 菜谱决策主程序（含 58 类食材映射表）
├── requirements.txt           # Python 依赖清单
├── weights/
│   └── yolov8s-seg.pt         # YOLOv8s 实例分割预训练权重（22.8 MB）
└── sample_images/
    └── fridge_test_cn.jpg     # 示例家用冰箱内景图
```
