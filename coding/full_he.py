# full_he.py
"""
批处理 images/ 下所有图片，做 Y 通道全局直方图均衡化并输出结果与直方图对比、metrics。
用法示例：
    python full_he.py
    python full_he.py --images "E:/notes/md/notes/dpp/coding/images" --out "E:/notes/md/notes/dpp/coding/output/full_he"
"""
import os, glob, argparse, csv
import cv2, numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
def script_dir():
    # 返回脚本所在目录（兼容被当作模块或从其他目录运行）
    return os.path.dirname(os.path.abspath(__file__))

def find_chinese_font():
    candidates = [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def add_chinese_text_bgr(bgr_img, text, font_size=28, pos=(20,30)):
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font_path = find_chinese_font()
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    x,y = pos
    for dx,dy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        draw.text((x+dx,y+dy), text, font=font, fill=(0,0,0))
    draw.text((x,y), text, font=font, fill=(255,255,255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def image_entropy_gray(img_gray):
    hist = cv2.calcHist([img_gray],[0],None,[256],[0,256]).ravel()
    p = hist / (hist.sum() + 1e-12); p = p[p>0]
    return -np.sum(p * np.log2(p))

def global_hist_equalize_y_channel(img_bgr):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = cv2.merge([y_eq, cr, cb])
    img_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
    return img_eq, y, y_eq

def plot_and_save_hist(y_before, y_after, savepath):
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1); plt.hist(y_before.ravel(), bins=256, range=(0,255)); plt.title("Y before"); plt.xlim([0,255])
    plt.subplot(1,2,2); plt.hist(y_after.ravel(), bins=256, range=(0,255)); plt.title("Y after"); plt.xlim([0,255])
    plt.tight_layout(); plt.savefig(savepath, dpi=150); plt.close()

def save_comparison_image(orig_bgr, proc_bgr, savepath, tag="GlobalHE"):
    proc_tag = add_chinese_text_bgr(proc_bgr.copy(), tag)
    a = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB); b = cv2.cvtColor(proc_tag, cv2.COLOR_BGR2RGB)
    h = max(a.shape[0], b.shape[0]); w = a.shape[1] + b.shape[1]
    canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1]:a.shape[1]+b.shape[1]] = b
    Image.fromarray(canvas).save(savepath)

def collect_image_paths(images_dir):
    exts = ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(images_dir, e)))
    paths = sorted(paths)
    return paths

def process_all(images_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    img_paths = collect_image_paths(images_dir)
    if not img_paths:
        print("未找到图片：", images_dir); return
    csv_path = os.path.join(out_dir, "metrics_full_he.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["filename","entropy_before","entropy_after","mean_before","mean_after"])
        for p in img_paths:
            print("处理：", p)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                print("  无法读取（cv2.imread 返回 None），跳过：", p); continue
            img_eq, y_before, y_after = global_hist_equalize_y_channel(img)
            base = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(out_dir, base + "_global_eq.jpg"), img_eq)
            plot_and_save_hist(y_before, y_after, os.path.join(out_dir, base + "_hist.jpg"))
            save_comparison_image(img, img_eq, os.path.join(out_dir, base + "_compare.jpg"), tag="全局HE")
            ent_b = image_entropy_gray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            ent_a = image_entropy_gray(cv2.cvtColor(img_eq, cv2.COLOR_BGR2GRAY))
            writer.writerow([os.path.basename(p), f"{ent_b:.4f}", f"{ent_a:.4f}", f"{img.mean():.2f}", f"{img_eq.mean():.2f}"])
    print("全部完成，输出目录：", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_images = os.path.join(script_dir(), "images")
    default_out = os.path.join(script_dir(), "output", "full_he")
    ap.add_argument("--images", default=default_images, help="图片目录（默认为脚本同级的 images/）")
    ap.add_argument("--out", default=default_out, help="输出目录")
    args = ap.parse_args()
    print("images dir:", args.images)
    process_all(args.images, args.out)

