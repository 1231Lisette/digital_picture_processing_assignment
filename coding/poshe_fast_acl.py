# poshe_fast_acl.py
"""
POSHE + POSHE-ACL 批处理脚本
- 默认搜索脚本同目录下的 images/
- 同时输出：POSHE 原版结果 与 POSHE-ACL（自适应 CLAHE per-patch）
用法示例：
    python poshe_fast_acl.py
    python poshe_fast_acl.py --images ".\\images" --out ".\\output\\poshe_acl" --s 2 --k 16 --clip_min 1.0 --clip_max 6.0 --clip_std_norm 18.0 --metric std
"""
import os, glob, argparse, csv, time, math
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

def script_dir():
    return os.path.dirname(os.path.abspath(__file__))

def find_chinese_font():
    cand = [
        "C:/Windows/Fonts/simhei.ttf","C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc","/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    ]
    for p in cand:
        if os.path.exists(p): return p
    return None

def add_chinese_text_bgr(bgr_img, text, font_size=22, pos=(16,24)):
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb); draw = ImageDraw.Draw(pil)
    font_path = find_chinese_font()
    try: font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except: font = ImageFont.load_default()
    x,y = pos
    for dx,dy in [(-1,-1),(-1,1),(1,-1),(1,1)]: draw.text((x+dx,y+dy), text, font=font, fill=(0,0,0))
    draw.text((x,y), text, font=font, fill=(255,255,255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def collect_image_paths(images_dir):
    exts = ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff")
    paths=[]
    for e in exts: paths.extend(glob.glob(os.path.join(images_dir, e)))
    return sorted(paths)

def image_entropy_gray(img_gray):
    hist = cv2.calcHist([img_gray],[0],None,[256],[0,256]).ravel()
    p = hist / (hist.sum() + 1e-12); p = p[p>0]
    return -np.sum(p * np.log2(p))

def plot_and_save_hist(y_before, y_after, savepath):
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1); plt.hist(y_before.ravel(), bins=256, range=(0,255)); plt.title("Y before"); plt.xlim([0,255])
    plt.subplot(1,2,2); plt.hist(y_after.ravel(), bins=256, range=(0,255)); plt.title("Y after"); plt.xlim([0,255])
    plt.tight_layout(); plt.savefig(savepath, dpi=150); plt.close()

def save_compose_two(orig_bgr, proc1_bgr, proc2_bgr, savepath, tag1="POSHE", tag2="POSHE-ACL"):
    p1 = add_chinese_text_bgr(proc1_bgr.copy(), tag1)
    p2 = add_chinese_text_bgr(proc2_bgr.copy(), tag2)
    a = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(p1, cv2.COLOR_BGR2RGB)
    c = cv2.cvtColor(p2, cv2.COLOR_BGR2RGB)
    h = max(a.shape[0], b.shape[0], c.shape[0])
    w = a.shape[1] + b.shape[1] + c.shape[1]
    canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1]:a.shape[1]+b.shape[1]] = b
    canvas[:c.shape[0], a.shape[1]+b.shape[1]:a.shape[1]+b.shape[1]+c.shape[1]] = c
    Image.fromarray(canvas).save(savepath)

# ---------------- POSHE 原版实现（每 patch 用普通 HE） ----------------
def poshe_core_on_gray(src_gray, s=2, k=16, use_median_post=False):
    nr, nc = src_gray.shape[:2]
    sub_block_r = math.ceil(nr / s)
    sub_block_c = math.ceil(nc / s)
    step_r = max(1, int(sub_block_r / k))
    step_c = max(1, int(sub_block_c / k))
    dst = np.zeros((nr, nc), dtype=np.float32)
    freq = np.zeros((nr, nc), dtype=np.float32)

    y_starts = list(range(0, max(1, nr - sub_block_r + 1), step_r))
    x_starts = list(range(0, max(1, nc - sub_block_c + 1), step_c))
    if y_starts[-1] != nr - sub_block_r: y_starts.append(nr - sub_block_r)
    if x_starts[-1] != nc - sub_block_c: x_starts.append(nc - sub_block_c)

    for y in y_starts:
        for x in x_starts:
            patch = src_gray[y:y+sub_block_r, x:x+sub_block_c]
            he = cv2.equalizeHist(patch)
            dst[y:y+sub_block_r, x:x+sub_block_c] += he.astype(np.float32)
            freq[y:y+sub_block_r, x:x+sub_block_c] += 1

    mask = freq > 0
    dst[mask] = dst[mask] / freq[mask]
    dst = np.clip(dst, 0, 255).astype(np.uint8)
    if use_median_post:
        dst = cv2.medianBlur(dst, 3)
    return dst

# ---------------- POSHE-ACL（自适应 CLAHE per patch） ----------------
def compute_contrast_metric(patch, metric='std'):
    if metric == 'std':
        return float(patch.std())
    elif metric == 'sobel':
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx*gx + gy*gy)
        return float(np.mean(np.abs(mag)))
    else:
        return float(patch.std())

def map_contrast_to_clip(contrast, clip_min=1.0, clip_max=6.0, clip_std_norm=18.0):
    """
    将 contrast（例如 std）映射到 clip_limit（CLAHE 的 clipLimit）。
    我们采用简单线性映射：contrast 越大 -> clip 越小（越严格）
    clip = clip_min + (clip_max - clip_min) * (1 - min(contrast / clip_std_norm, 1.0))
    说明：
      - contrast = 0 -> clip = clip_max（大增强）
      - contrast >= clip_std_norm -> clip = clip_min（小增强）
    """
    r = min(contrast / (clip_std_norm + 1e-12), 1.0)
    return float(clip_min + (clip_max - clip_min) * (1.0 - r))

def poshe_acl_core_on_gray(src_gray, s=2, k=16, clip_min=1.0, clip_max=6.0, clip_std_norm=18.0, metric='std', use_median_post=False):
    nr, nc = src_gray.shape[:2]
    sub_block_r = math.ceil(nr / s)
    sub_block_c = math.ceil(nc / s)
    step_r = max(1, int(sub_block_r / k))
    step_c = max(1, int(sub_block_c / k))
    dst = np.zeros((nr, nc), dtype=np.float32)
    freq = np.zeros((nr, nc), dtype=np.float32)

    y_starts = list(range(0, max(1, nr - sub_block_r + 1), step_r))
    x_starts = list(range(0, max(1, nc - sub_block_c + 1), step_c))
    if y_starts[-1] != nr - sub_block_r: y_starts.append(nr - sub_block_r)
    if x_starts[-1] != nc - sub_block_c: x_starts.append(nc - sub_block_c)

    for y in y_starts:
        for x in x_starts:
            patch = src_gray[y:y+sub_block_r, x:x+sub_block_c]
            contrast = compute_contrast_metric(patch, metric=metric)
            clip = map_contrast_to_clip(contrast, clip_min=clip_min, clip_max=clip_max, clip_std_norm=clip_std_norm)
            # tileGridSize: make it reasonable relative to patch size
            tgx = max(1, patch.shape[1] // 8)
            tgy = max(1, patch.shape[0] // 8)
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tgx, tgy))
            sub_eq = clahe.apply(patch)
            dst[y:y+sub_block_r, x:x+sub_block_c] += sub_eq.astype(np.float32)
            freq[y:y+sub_block_r, x:x+sub_block_c] += 1

    mask = freq > 0
    dst[mask] = dst[mask] / freq[mask]
    dst = np.clip(dst, 0, 255).astype(np.uint8)
    if use_median_post:
        dst = cv2.medianBlur(dst, 3)
    return dst

# ----------------- 主处理流程 -----------------
def save_comparison(orig_bgr, poshe_bgr, acl_bgr, out_dir, base):
    cv2.imwrite(os.path.join(out_dir, base + "_poshe.jpg"), poshe_bgr)
    cv2.imwrite(os.path.join(out_dir, base + "_poshe_acl.jpg"), acl_bgr)
    plot_and_save_hist(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(poshe_bgr, cv2.COLOR_BGR2GRAY), os.path.join(out_dir, base + "_hist_poshe.jpg"))
    plot_and_save_hist(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(acl_bgr, cv2.COLOR_BGR2GRAY), os.path.join(out_dir, base + "_hist_poshe_acl.jpg"))
    save_compose_two(orig_bgr, poshe_bgr, acl_bgr, os.path.join(out_dir, base + "_compare_all.jpg"))

def process_all(images_dir, out_dir, s, k, clip_min, clip_max, clip_std_norm, metric, use_median_post):
    os.makedirs(out_dir, exist_ok=True)
    img_paths = collect_image_paths(images_dir)
    if not img_paths:
        print("未找到图片：", images_dir); return
    csv1 = os.path.join(out_dir, "metrics_poshe.csv")
    csv2 = os.path.join(out_dir, "metrics_poshe_acl.csv")
    with open(csv1, "w", newline="", encoding="utf-8") as f1, open(csv2, "w", newline="", encoding="utf-8") as f2:
        w1 = csv.writer(f1); w2 = csv.writer(f2)
        header = ["filename","entropy_before","entropy_after","mean_before","mean_after","time_sec"]
        w1.writerow(header); w2.writerow(header)
        for p in img_paths:
            print("处理：", p)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                print("  无法读取，跳过：", p); continue
            base = os.path.splitext(os.path.basename(p))[0]
            ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            y = ycrcb[:,:,0]
            t0 = time.time()
            poshe_y = poshe_core_on_gray(y, s=s, k=k, use_median_post=use_median_post)
            t_poshe = time.time()
            ycrcb_poshe = ycrcb.copy(); ycrcb_poshe[:,:,0] = poshe_y
            poshe_bgr = cv2.cvtColor(ycrcb_poshe, cv2.COLOR_YCrCb2BGR)
            t1 = time.time()
            poshe_acl_y = poshe_acl_core_on_gray(y, s=s, k=k, clip_min=clip_min, clip_max=clip_max, clip_std_norm=clip_std_norm, metric=metric, use_median_post=use_median_post)
            t_acl = time.time()
            ycrcb_acl = ycrcb.copy(); ycrcb_acl[:,:,0] = poshe_acl_y
            poshe_acl_bgr = cv2.cvtColor(ycrcb_acl, cv2.COLOR_YCrCb2BGR)
            t2 = time.time()
            # 保存并写指标
            save_comparison(img, poshe_bgr, poshe_acl_bgr, out_dir, base)
            # metrics poshe
            ent_b = image_entropy_gray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            ent_poshe = image_entropy_gray(cv2.cvtColor(poshe_bgr, cv2.COLOR_BGR2GRAY))
            w1.writerow([os.path.basename(p), f"{ent_b:.4f}", f"{ent_poshe:.4f}", f"{img.mean():.2f}", f"{poshe_bgr.mean():.2f}", f"{t1-t0:.3f}"])
            # metrics acl
            ent_acl = image_entropy_gray(cv2.cvtColor(poshe_acl_bgr, cv2.COLOR_BGR2GRAY))
            w2.writerow([os.path.basename(p), f"{ent_b:.4f}", f"{ent_acl:.4f}", f"{img.mean():.2f}", f"{poshe_acl_bgr.mean():.2f}", f"{t2-t0:.3f}"])
            print(f"  done: poshe_time={t1-t0:.3f}s, acl_time={t2-t1:.3f}s")
    print("全部完成，输出目录：", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_images = os.path.join(script_dir(), "images")
    default_out = os.path.join(script_dir(), "output", "poshe_acl")
    ap.add_argument("--images", default=default_images)
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--s", type=int, default=2)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--clip_min", type=float, default=1.0)
    ap.add_argument("--clip_max", type=float, default=6.0)
    ap.add_argument("--clip_std_norm", type=float, default=18.0, help="对比度归一化阈值（std 或 sobel）")
    ap.add_argument("--metric", choices=["std","sobel"], default="std", help="用于测量局部对比度的度量")
    ap.add_argument("--median", action="store_true", help="对输出做小中值滤波以减少边界伪影")
    args = ap.parse_args()
    print("images:", args.images, "out:", args.out, "s:", args.s, "k:", args.k, "clip_min:", args.clip_min, "clip_max:", args.clip_max, "clip_std_norm:", args.clip_std_norm, "metric:", args.metric)
    process_all(args.images, args.out, args.s, args.k, args.clip_min, args.clip_max, args.clip_std_norm, args.metric, args.median)
