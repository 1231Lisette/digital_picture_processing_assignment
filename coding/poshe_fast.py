# poshe_fast.py
"""
POSHE 批处理脚本（更鲁棒的路径处理）。
用法：
    python poshe_fast.py
    python poshe_fast.py --images ".\images" --out ".\output\poshe"
可调参数：--s (sub-split), --k (step divisor)
"""
import os, glob, argparse, csv, time, math
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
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

def add_chinese_text_bgr(bgr_img, text, font_size=28, pos=(20,30)):
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb); draw = ImageDraw.Draw(pil)
    font_path = find_chinese_font()
    try: font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except: font = ImageFont.load_default()
    x,y = pos
    for dx,dy in [(-1,-1),(-1,1),(1,-1),(1,1)]: draw.text((x+dx,y+dy), text, font=font, fill=(0,0,0))
    draw.text((x,y), text, font=font, fill=(255,255,255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def image_entropy_gray(img_gray):
    hist = cv2.calcHist([img_gray],[0],None,[256],[0,256]).ravel()
    p = hist / (hist.sum() + 1e-12); p = p[p>0]
    return -np.sum(p * np.log2(p))

def plot_and_save_hist(y_before, y_after, savepath):
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1); plt.hist(y_before.ravel(), bins=256, range=(0,255)); plt.title("Y before"); plt.xlim([0,255])
    plt.subplot(1,2,2); plt.hist(y_after.ravel(), bins=256, range=(0,255)); plt.title("Y after"); plt.xlim([0,255])
    plt.tight_layout(); plt.savefig(savepath, dpi=150); plt.close()

def collect_image_paths(images_dir):
    exts = ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff")
    paths=[]
    for e in exts: paths.extend(glob.glob(os.path.join(images_dir, e)))
    return sorted(paths)

# ---------- POSHE 核心（简洁实现） ----------
def poshe_core_on_gray(src_gray, s=2, k=16, use_berf=False):
    nr, nc = src_gray.shape[:2]
    sub_block_r = math.ceil(nr / s)
    sub_block_c = math.ceil(nc / s)
    step_r = max(1, int(sub_block_r / k))
    step_c = max(1, int(sub_block_c / k))
    dst = np.zeros((nr, nc), dtype=np.float32)
    freq = np.zeros((nr, nc), dtype=np.float32)

    # 遍历滑窗（确保覆盖右/下边界）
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
    # （可选）简单平滑以减少边界伪影
    if use_berf:
        dst = cv2.medianBlur(dst, 3)
    return dst

def save_comparison_image(orig_bgr, proc_bgr, savepath, tag="POSHE"):
    proc_tag = add_chinese_text_bgr(proc_bgr.copy(), tag)
    a = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB); b = cv2.cvtColor(proc_tag, cv2.COLOR_BGR2RGB)
    h = max(a.shape[0], b.shape[0]); w = a.shape[1] + b.shape[1]
    canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1]:a.shape[1]+b.shape[1]] = b
    Image.fromarray(canvas).save(savepath)

def process_all(images_dir, out_dir, s, k, use_berf):
    os.makedirs(out_dir, exist_ok=True)
    img_paths = collect_image_paths(images_dir)
    if not img_paths:
        print("未找到图片：", images_dir); return
    csv_path = os.path.join(out_dir, "metrics_poshe.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["filename","entropy_before","entropy_after","mean_before","mean_after","time_sec"])
        for p in img_paths:
            print("处理：", p)
            t0 = time.time()
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                print("  无法读取（cv2.imread 返回 None），跳过：", p); continue
            ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            y = ycrcb[:,:,0]
            dst_y = poshe_core_on_gray(y, s=s, k=k, use_berf=use_berf)
            ycrcb_out = ycrcb.copy(); ycrcb_out[:,:,0] = dst_y
            img_out = cv2.cvtColor(ycrcb_out, cv2.COLOR_YCrCb2BGR)
            t1 = time.time()
            base = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(out_dir, base + "_poshe.jpg"), img_out)
            plot_and_save_hist(y, dst_y, os.path.join(out_dir, base + "_hist_poshe.jpg"))
            save_comparison_image(img, img_out, os.path.join(out_dir, base + "_compare_poshe.jpg"), tag="POSHE")
            ent_b = image_entropy_gray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            ent_a = image_entropy_gray(cv2.cvtColor(img_out, cv2.COLOR_BGR2GRAY))
            writer.writerow([os.path.basename(p), f"{ent_b:.4f}", f"{ent_a:.4f}", f"{img.mean():.2f}", f"{img_out.mean():.2f}", f"{t1-t0:.3f}"])
    print("全部完成，输出目录：", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_images = os.path.join(script_dir(), "images")
    default_out = os.path.join(script_dir(), "output", "poshe_fast")
    ap.add_argument("--images", default=default_images)
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--s", type=int, default=2, help="分割因子 s（子块数约为 s x s）")
    ap.add_argument("--k", type=int, default=16, help="步长分母 k（步长 ≈ 子块/k）")
    ap.add_argument("--berf", action="store_true", help="是否启用简单边界平滑")
    args = ap.parse_args()
    print("images dir:", args.images)
    process_all(args.images, args.out, args.s, args.k, args.berf)
