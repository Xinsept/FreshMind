import os
import sys
import time
import json
import argparse
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models import resnet50, ResNet50_Weights
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DEFAULT_IMAGE = os.path.join(BASE_DIR, "sample_images", "fridge_test_cn.jpg")

# =========================================================================
# 58 Real Pretrained Food / Produce / Beverage / Condiment Classes
# Combining COCO-80 (YOLOv8s-seg) + ImageNet-1000 (ResNet50)
# Format: model_label -> (cn_name, category, shelf_days, kcal_per_100g)
# =========================================================================
INGREDIENT_DB = {
    # --- Fresh Vegetables & Greens (18) ---
    "bell pepper": ("彩椒", "蔬菜", 7, 26),
    "head cabbage": ("包菜/生菜", "叶菜", 4, 17),
    "broccoli": ("西兰花", "蔬菜", 5, 34),
    "cauliflower": ("花菜", "蔬菜", 6, 25),
    "carrot": ("胡萝卜", "根茎", 14, 41),
    "cucumber": ("黄瓜", "蔬菜", 5, 16),
    "zucchini": ("西葫芦", "蔬菜", 6, 17),
    "spaghetti squash": ("瓜类(金丝瓜)", "瓜果", 14, 31),
    "acorn squash": ("小南瓜", "瓜果", 14, 40),
    "butternut squash": ("奶油南瓜", "瓜果", 14, 45),
    "artichoke": ("洋蓟/鲜蔬", "蔬菜", 5, 47),
    "cardoon": ("芹菜类鲜蔬", "蔬菜", 5, 17),
    "mushroom": ("香菇/蘑菇", "菌菇", 3, 22),
    "agaric": ("鲜蘑菇", "菌菇", 3, 22),
    "bolete": ("牛肝菌/菌菇", "菌菇", 3, 25),
    "hen-of-the-woods": ("灰树花/鲜菌", "菌菇", 3, 28),
    "corn": ("甜玉米", "根茎", 5, 86),
    "mashed potato": ("土豆泥(熟食)", "熟食", 2, 88),

    # --- Fresh Fruits (13) ---
    "apple": ("苹果", "水果", 14, 52),
    "Granny Smith": ("青苹果", "水果", 14, 52),
    "orange": ("橙子", "水果", 14, 47),
    "lemon": ("柠檬", "水果", 14, 29),
    "banana": ("香蕉", "水果", 4, 89),
    "strawberry": ("草莓", "水果", 3, 32),
    "pineapple": ("菠萝", "水果", 5, 50),
    "pomegranate": ("石榴", "水果", 14, 83),
    "fig": ("无花果", "水果", 3, 74),
    "jackfruit": ("菠萝蜜", "水果", 4, 95),
    "custard apple": ("释迦果", "水果", 4, 94),
    "hip": ("野果/红果", "水果", 7, 50),
    "guacamole": ("牛油果酱", "佐餐", 3, 160),

    # --- Beverages, Dairy & Bottles/Condiments (12) ---
    "bottle": ("瓶装饮品/调味汁", "瓶装品", 30, 40),
    "water bottle": ("饮用水/透明瓶", "饮品", 60, 0),
    "pop bottle": ("饮料/调味瓶", "饮品", 30, 42),
    "wine bottle": ("料酒/酒饮", "调味酒", 90, 83),
    "beer bottle": ("啤酒", "饮品", 90, 43),
    "pill bottle": ("调味罐/酱料瓶", "调味品", 45, 120),
    "saltshaker": ("调味罐", "调味品", 90, 100),
    "milk can": ("乳品罐/奶盒", "乳制品", 5, 54),
    "carton": ("盒装鲜奶/饮品", "乳制品", 5, 54),
    "red wine": ("红酒", "饮品", 60, 85),
    "espresso": ("浓缩咖啡", "饮品", 3, 9),
    "eggnog": ("蛋奶饮品", "乳制品", 4, 88),

    # --- Prepared Foods, Bakery & Leftovers (15) ---
    "meat loaf": ("熟肉/肉饼", "肉类熟食", 2, 240),
    "sandwich": ("三明治(剩餐)", "熟食", 2, 250),
    "pizza": ("披萨(剩餐)", "主食", 2, 266),
    "hot dog": ("香肠/热狗", "肉制品", 5, 290),
    "cheeseburger": ("汉堡(剩餐)", "熟食", 2, 295),
    "burrito": ("卷饼(剩餐)", "主食", 2, 210),
    "potpie": ("肉派(剩餐)", "熟食", 2, 240),
    "French loaf": ("法棍/长条面包", "主食", 4, 270),
    "bagel": ("贝果面包", "主食", 4, 250),
    "pretzel": ("碱水面包", "主食", 4, 260),
    "cake": ("蛋糕/甜点", "甜点", 3, 320),
    "donut": ("甜甜圈", "甜点", 3, 350),
    "ice cream": ("冰淇淋/冷饮", "冷饮", 30, 207),
    "hot pot": ("火锅食材/汤锅", "熟食", 2, 180),
    "bowl": ("碗装食材/剩菜", "剩菜", 2, 150),
}

RECIPES = [
    {
        "name": "清炒彩椒西兰花",
        "cuisine": "家常菜",
        "cuisine_match": 0.90,
        "required": ["彩椒", "西兰花", "瓶装饮品/调味汁"],
        "extra_buy": ["大蒜"],
        "time": "12 分钟",
        "kcal": 145,
    },
    {
        "name": "蒜蓉手撕包菜",
        "cuisine": "湘菜/家常",
        "cuisine_match": 0.92,
        "required": ["包菜/生菜", "瓶装饮品/调味汁"],
        "extra_buy": ["大蒜", "干辣椒"],
        "time": "8 分钟",
        "kcal": 130,
    },
    {
        "name": "胡萝卜彩椒炒时蔬",
        "cuisine": "粤菜/清淡",
        "cuisine_match": 0.85,
        "required": ["胡萝卜", "彩椒", "西兰花"],
        "extra_buy": ["小葱"],
        "time": "12 分钟",
        "kcal": 160,
    },
    {
        "name": "鲜蔬果能量沙拉",
        "cuisine": "轻食",
        "cuisine_match": 0.78,
        "required": ["包菜/生菜", "苹果", "西兰花"],
        "extra_buy": ["鸡蛋", "油醋汁"],
        "time": "6 分钟",
        "kcal": 185,
    },
    {
        "name": "彩椒青蔬炒虾仁",
        "cuisine": "粤菜",
        "cuisine_match": 0.82,
        "required": ["彩椒", "胡萝卜", "瓶装饮品/调味汁"],
        "extra_buy": ["鲜虾仁"],
        "time": "15 分钟",
        "kcal": 220,
    },
]


def load_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


def compute_recipes(detected_dict, lambda_w=0.4):
    have = set(detected_dict.keys())
    ranked = []
    for r in RECIPES:
        req = r["required"]
        matched = [x for x in req if x in have]
        missing = [x for x in req if x not in have] + r.get("extra_buy", [])
        cov = len(matched) / len(req)
        if cov == 0:
            continue
        min_days = min(detected_dict[m]["shelf_days"] for m in matched)
        urgency = 1.30 if min_days <= 4 else (1.15 if min_days <= 7 else 1.0)
        score = cov * urgency * (1.0 + lambda_w * r["cuisine_match"])
        ranked.append({
            "name": r["name"],
            "cuisine": r["cuisine"],
            "score": round(score, 2),
            "coverage_str": f"{len(matched)}/{len(req)}",
            "matched": matched,
            "missing": missing,
            "urgent_hit": [m for m in matched if detected_dict[m]["shelf_days"] <= 5],
            "time": r["time"],
            "kcal": r["kcal"],
        })
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


def draw_demo_showcase(img_bgr, detections, masks_overlay, detected_dict, recipes, infer_ms, device_label, out_path):
    vis_bgr = cv2.addWeighted(img_bgr, 0.78, masks_overlay, 0.22, 0)
    img_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = img_rgb.shape[:2]

    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), (245, 242, 235))
    draw = ImageDraw.Draw(canvas)

    f_eyebrow = load_font(22, bold=True)
    f_title = load_font(42, bold=True)
    f_sub = load_font(21)
    f_h2 = load_font(25, bold=True)
    f_body_b = load_font(19, bold=True)
    f_small = load_font(17)
    f_tag = load_font(17, bold=True)

    ORANGE = (228, 87, 46)
    NAVY = (22, 33, 46)
    TEAL = (46, 92, 110)
    MUTED = (90, 102, 116)
    CARD_BG = (255, 255, 255)

    draw.text((72, 40), "FRESHMIND DEMO · 本地双阶段视觉识别实测（YOLOv8s-seg 实例分割 + ResNet50 细分类）", fill=ORANGE, font=f_eyebrow)
    draw.line([(72, 80), (1848, 80)], fill=(217, 214, 206), width=2)
    draw.text((72, 95), "冰箱食材实时识别与「今晚吃什么」决策流水线", fill=NAVY, font=f_title)
    draw.text(
        (72, 152),
        f"{device_label} 端到端实测耗时 {infer_ms:.1f} ms  ·  支持 {len(INGREDIENT_DB)} 类常见生鲜/食品映射  ·  本次检出 {len(detected_dict)} 类库存",
        fill=MUTED,
        font=f_sub,
    )

    left_x, left_y, left_w, left_h = 72, 210, 1040, 745
    scale = min(left_w / iw, left_h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
    img_x = left_x + (left_w - nw) // 2
    img_y = left_y + (left_h - nh) // 2

    draw.rounded_rectangle([left_x - 6, left_y - 6, left_x + left_w + 6, left_y + left_h + 6], radius=16, fill=NAVY)
    canvas.paste(resized, (img_x, img_y))

    palette = [(228, 87, 46), (46, 160, 115), (52, 132, 210), (218, 138, 25), (165, 80, 195)]
    placed_tags = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["xyxy"]
        rx1 = img_x + int(x1 * scale)
        ry1 = img_y + int(y1 * scale)
        rx2 = img_x + int(x2 * scale)
        ry2 = img_y + int(y2 * scale)
        col = ORANGE if det["shelf_days"] <= 4 else palette[idx % len(palette)]
        draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=4)

        label_txt = f"{det['cn_name']} {int(det['conf']*100)}% [{det['source']}]"
        tb = draw.textbbox((0, 0), label_txt, font=f_tag)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = max(img_x + 6, min(rx1, img_x + nw - tw - 24))
        ty = max(img_y + 6, ry1 - th - 12)
        for px1, py1, px2, py2 in placed_tags:
            if not (tx + tw + 14 < px1 or tx > px2 or ty + th + 8 < py1 or ty > py2):
                ty = min(img_y + nh - th - 12, py2 + 6)
        placed_tags.append((tx, ty, tx + tw + 14, ty + th + 8))
        draw.rectangle([tx, ty, tx + tw + 14, ty + th + 8], fill=col)
        draw.text((tx + 7, ty + 3), label_txt, fill=(255, 255, 255), font=f_tag)

    draw.text((72, 976), f"共检出 {len(detections)} 个有效目标框（含 YOLOv8s 实例分割掩码与 ResNet50 细粒度作物分类）", fill=MUTED, font=f_sub)

    rx, rw = 1148, 700
    c1_y, c1_h = 210, 345
    draw.rounded_rectangle([rx, c1_y, rx + rw, c1_y + c1_h], radius=16, fill=CARD_BG, outline=(225, 222, 214), width=2)
    draw.text((rx + 26, c1_y + 20), f"① 自动入库清单（{len(detected_dict)} 类在库食材）", fill=NAVY, font=f_h2)

    sorted_items = sorted(detected_dict.items(), key=lambda kv: (kv[1]["shelf_days"], -kv[1]["conf"]))
    col_w = (rw - 52) // 2
    for idx, (cn, info) in enumerate(sorted_items[:10]):
        ix = rx + 26 + (idx % 2) * col_w
        iy = c1_y + 70 + (idx // 2) * 52
        urgent = info["shelf_days"] <= 5
        pill_col = (253, 238, 233) if urgent else (242, 245, 247)
        draw.rounded_rectangle([ix, iy, ix + col_w - 14, iy + 42], radius=8, fill=pill_col)
        status_txt = f"剩{info['shelf_days']}天!" if urgent else f"~{info['shelf_days']}天"
        draw.text((ix + 12, iy + 9), cn, fill=NAVY, font=f_body_b)
        draw.text((ix + col_w - 115, iy + 10), f"{int(info['conf']*100)}% · {status_txt}", fill=(ORANGE if urgent else TEAL), font=f_small)

    c2_y, c2_h = 577, 378
    draw.rounded_rectangle([rx, c2_y, rx + rw, c2_y + c2_h], radius=16, fill=NAVY)
    draw.text((rx + 26, c2_y + 20), "② 智能决策推荐（按打分公式排序）", fill=(255, 255, 255), font=f_h2)
    draw.text((rx + 26, c2_y + 56), "得分 = 食材覆盖率 × 临期因子 × (1 + λ × 菜系匹配度)", fill=(170, 180, 192), font=f_small)

    for ri, rec in enumerate(recipes[:3]):
        ry = c2_y + 96 + ri * 88
        bg = (34, 49, 68) if ri == 0 else (28, 41, 57)
        border = ORANGE if ri == 0 else (55, 70, 88)
        draw.rounded_rectangle([rx + 24, ry, rx + rw - 24, ry + 76], radius=10, fill=bg, outline=border, width=2 if ri == 0 else 1)
        badge = "TOP 1 首推" if ri == 0 else f"TOP {ri+1}"
        draw.text((rx + 38, ry + 10), f"[{badge}] {rec['name']}（{rec['cuisine']} · {rec['time']}）", fill=(255, 255, 255), font=f_body_b)
        draw.text((rx + rw - 145, ry + 11), f"得分 {rec['score']:.2f}", fill=ORANGE if ri == 0 else (180, 210, 225), font=f_body_b)
        miss_str = "缺料加购: " + "、".join(rec["missing"]) if rec["missing"] else "食材齐全"
        urg_str = f"优先用: {'/'.join(rec['urgent_hit'])}" if rec["urgent_hit"] else f"覆盖 {rec['coverage_str']}"
        draw.text((rx + 38, ry + 42), f"匹配 {rec['coverage_str']}  |  {urg_str}  |  {miss_str}", fill=(205, 213, 222), font=f_small)

    draw.text((72, 1024), "鲜知 FreshMind · 本地真实模型推理输出", fill=MUTED, font=f_small)
    canvas.save(out_path, quality=95)


def run_inference(image_path):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    yolo_path = os.path.join(WEIGHTS_DIR, "yolov8s-seg.pt")
    yolo_model = YOLO(yolo_path)

    cats = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    cls_tf = ResNet50_Weights.IMAGENET1K_V1.transforms()
    local_resnet = os.path.join(WEIGHTS_DIR, "resnet50-0676ba61.pth")
    if os.path.exists(local_resnet):
        cls_model = resnet50(weights=None)
        cls_model.load_state_dict(torch.load(local_resnet, map_location=device, weights_only=True))
    else:
        cls_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    cls_model.eval().to(device)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    ih, iw = img.shape[:2]

    # Warmup
    _ = yolo_model.predict(img, conf=0.25, device=(0 if device == "cuda" else "cpu"), verbose=False)
    with torch.no_grad():
        _ = cls_model(torch.zeros((1, 3, 224, 224), device=device))

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    y_res = yolo_model.predict(img, conf=0.22, iou=0.5, device=(0 if device == "cuda" else "cpu"), verbose=False)[0]
    masks_overlay = img.copy()
    stage1_dets = []
    mask_colors = [(46, 87, 228), (115, 160, 46), (210, 132, 52), (35, 155, 235)]

    if y_res.boxes is not None:
        for bi, box in enumerate(y_res.boxes):
            cls_name = yolo_model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            if cls_name == "orange" and conf < 0.45:
                continue
            if cls_name in INGREDIENT_DB:
                xyxy = [float(v) for v in box.xyxy[0].cpu().tolist()]
                cn_name, cat, shelf_days, kcal = INGREDIENT_DB[cls_name]
                stage1_dets.append({
                    "raw": cls_name, "cn_name": cn_name, "cat": cat,
                    "shelf_days": shelf_days, "kcal": kcal, "conf": conf,
                    "xyxy": xyxy, "source": "YOLO",
                })
                if y_res.masks is not None and bi < len(y_res.masks.data):
                    m = y_res.masks.data[bi].cpu().numpy()
                    m_resized = cv2.resize(m, (iw, ih), interpolation=cv2.INTER_NEAREST) > 0.5
                    masks_overlay[m_resized] = mask_colors[bi % len(mask_colors)]

    props = []
    for box_w, box_h, step_x, step_y in [(135, 145, 60, 70), (190, 170, 80, 80)]:
        for y1 in range(int(ih * 0.12), ih - box_h - int(ih * 0.06), step_y):
            for x1 in range(0, iw - box_w + 1, step_x):
                props.append((x1, y1, x1 + box_w, y1 + box_h))

    stage2_dets = []
    if props:
        batch = torch.stack([
            cls_tf(Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)))
            for x1, y1, x2, y2 in props
        ]).to(device)
        with torch.no_grad():
            probs = torch.softmax(cls_model(batch), dim=1)
            top_p, top_i = probs.max(dim=1)
        for (x1, y1, x2, y2), p, cid in zip(props, top_p.tolist(), top_i.tolist()):
            lbl = cats[cid]
            if lbl not in INGREDIENT_DB:
                continue
            if lbl in ("butternut squash", "acorn squash", "spaghetti squash", "French loaf", "cauliflower", "zucchini", "pomegranate"):
                if p < 0.94:
                    continue
            elif p < 0.72:
                continue
            cn_name, cat, shelf_days, kcal = INGREDIENT_DB[lbl]
            stage2_dets.append({
                "raw": lbl, "cn_name": cn_name, "cat": cat,
                "shelf_days": shelf_days, "kcal": kcal, "conf": p,
                "xyxy": [float(x1), float(y1), float(x2), float(y2)], "source": "ResNet",
            })

    if device == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.time() - t0) * 1000.0

    yolo_kept, yolo_counts = [], {}
    for d in sorted(stage1_dets, key=lambda x: x["conf"], reverse=True):
        c = d["cn_name"]
        cnt = yolo_counts.get(c, 0)
        if cnt == 0 or (cnt == 1 and d["conf"] >= 0.55 and all(iou(d["xyxy"], k["xyxy"]) < 0.05 for k in yolo_kept)):
            if all(iou(d["xyxy"], k["xyxy"]) < 0.35 for k in yolo_kept):
                yolo_kept.append(d)
                yolo_counts[c] = cnt + 1

    resnet_kept = []
    seen_cn = {d["cn_name"] for d in yolo_kept}
    for d in sorted(stage2_dets, key=lambda x: x["conf"], reverse=True):
        c = d["cn_name"]
        if c in seen_cn:
            continue
        if all(iou(d["xyxy"], k["xyxy"]) < 0.25 for k in yolo_kept + resnet_kept):
            resnet_kept.append(d)
            seen_cn.add(c)

    merged = sorted(yolo_kept + resnet_kept, key=lambda d: d["conf"], reverse=True)[:10]
    detected_dict = {}
    for d in merged:
        cn = d["cn_name"]
        if cn not in detected_dict or d["conf"] > detected_dict[cn]["conf"]:
            detected_dict[cn] = {
                "conf": d["conf"], "cat": d["cat"],
                "shelf_days": d["shelf_days"], "kcal": d["kcal"],
                "source": d["source"], "raw": d["raw"],
            }

    recipes = compute_recipes(detected_dict)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_png = os.path.join(OUTPUTS_DIR, f"demo_showcase_{stem}.png")
    draw_demo_showcase(img, merged, masks_overlay, detected_dict, recipes, infer_ms, device_label, out_png)

    summary = {
        "image": image_path,
        "device": device_label,
        "infer_ms": round(infer_ms, 1),
        "supported_classes": len(INGREDIENT_DB),
        "detected_inventory": {k: {**v, "conf": round(v["conf"], 3)} for k, v in detected_dict.items()},
        "top_recipes": recipes[:3],
        "showcase_png": out_png,
    }
    with open(os.path.join(OUTPUTS_DIR, "demo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[FreshMind] Device={device_label} | Time={infer_ms:.1f}ms | Detected={len(detected_dict)} classes")
    print("  Inventory:", list(detected_dict.keys()))
    print("  Top-3 Recipes:", [(r["name"], r["score"]) for r in recipes[:3]])
    print("  Output saved:", out_png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FreshMind Refrigerator Ingredient Recognition Demo")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Path to fridge interior image")
    args = parser.parse_args()
    run_inference(args.image)
