#!/usr/bin/env python3

import os
import sys
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.getcwd()
RUNES_DIR = os.path.join(BASE_DIR, "runes")

PALETTES = [
    ["#E6E6E6"], ["#8FE3D1"], ["#8FC7FF"],
    ["#F6C1F3"], ["#FFF38A"], ["#FFB08A"],
    ["#B6D98A"], ["#9AA6FF"]
]

RUNE_CHARS = [
    'ク','ケ','タ','チ','ツ','テ','ト','ヌ','ネ','ノ',
    'ム','メ','モ','ル','ロ','ワ','ヲ','ン',
    'キ','サ','シ','ス','セ','ソ','フ','ヘ','ホ',
    'イ','カ','コ','ナ','ハ','マ','ヤ','ラ'
]

HANDWRITING_FONT_PATH = os.path.join(BASE_DIR, "fonts", "hizumin-kana.otf")

RUNE_RENDER_PX = 512

_RUNE_IMG_CACHE = {}

def generate_rune_images(outdir=RUNES_DIR, size_px=RUNE_RENDER_PX, font_path=HANDWRITING_FONT_PATH):
    os.makedirs(outdir, exist_ok=True)

    font_used = None
    if font_path:
        try:
            _ = ImageFont.truetype(font_path, 10)
            font_used = font_path
        except Exception as e:
            print("警告：无法加载指定字体路径 ->", font_path, "；错误：", e)
            font_used = None

    if font_used is None:
        print("未加载手写字体，尝试系统字体或回退。")
    else:
        print("使用字体:", font_used, "进行符文渲染。")

    for ch in RUNE_CHARS:
        fn = os.path.join(outdir, f"rune_{ord(ch):04x}.png")
        if os.path.exists(fn):
            continue

        img = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        if font_used:
            try:
                font = ImageFont.truetype(font_used, int(size_px * 0.72))
            except Exception:
                font = ImageFont.load_default()
        else:
            try:
                font = ImageFont.truetype("msgothic.ttc", int(size_px * 0.7))
            except Exception:
                font = ImageFont.load_default()

        try:
            bbox = draw.textbbox((0, 0), ch, font=font)
            left, top, right, bottom = bbox
            w, h = right - left, bottom - top
            offset_x, offset_y = -left, -top
        except Exception:
            try:
                w, h = font.getsize(ch)
                offset_x, offset_y = 0, 0
            except Exception:
                w, h = draw.textsize(ch, font=font)
                offset_x, offset_y = 0, 0

        x = (size_px - w) / 2 + offset_x
        y = (size_px - h) / 2 + offset_y - size_px * 0.02

        stroke_w = max(1, int(size_px * 0.02))
        try:
            draw.text((x, y), ch, font=font, fill=(255, 255, 255, 255),
                      stroke_width=stroke_w, stroke_fill=(255,255,255,255))
        except TypeError:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    draw.text((x+dx, y+dy), ch, font=font, fill=(255,255,255,255))

        img.save(fn, format="PNG")

    print("符文预渲染完成，保存在：", outdir)
    return outdir

if not os.path.exists(RUNES_DIR) or len([n for n in os.listdir(RUNES_DIR) if n.endswith(".png")]) < len(RUNE_CHARS):
    generate_rune_images()

def load_rune_image(char):
    key = ord(char)
    if key in _RUNE_IMG_CACHE:
        return _RUNE_IMG_CACHE[key]
    fn = os.path.join(RUNES_DIR, f"rune_{ord(char):04x}.png")
    try:
        img = Image.open(fn).convert("RGBA")
        _RUNE_IMG_CACHE[key] = img
        return img
    except Exception as e:
        print("无法加载符文", fn, e)
        return None

def polar_to_cart_array(r, thetas):
    return r * np.cos(thetas), r * np.sin(thetas)

def segment_circle_intersections(p1, p2, R):
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    a = dx*dx + dy*dy
    if abs(a) < 1e-12:
        return []
    b = 2*(dx*x1 + dy*y1)
    c = x1*x1 + y1*y1 - R*R
    disc = b*b - 4*a*c
    if disc < 0:
        return []
    sqrt_d = math.sqrt(max(0.0, disc))
    t1 = (-b - sqrt_d) / (2*a)
    t2 = (-b + sqrt_d) / (2*a)
    sols = []
    for t in (t1, t2):
        if -1e-9 <= t <= 1+1e-9:
            sols.append(max(0.0, min(1.0, t)))
    sols = sorted(set([round(t, 10) for t in sols]))
    return sols

def draw_segment_avoid_annulus(ax, p1, p2, inner_r, outer_r, **plot_kwargs):
    inner = min(inner_r, outer_r)
    outer = max(inner_r, outer_r)

    t_breaks = [0.0, 1.0]
    for R in (inner, outer):
        ts = segment_circle_intersections(p1, p2, R)
        for t in ts:
            if 0.0 < t < 1.0:
                t_breaks.append(t)
    t_breaks = sorted(set(t_breaks))

    for i in range(len(t_breaks)-1):
        ta = t_breaks[i]
        tb = t_breaks[i+1]
        tm = (ta + tb) / 2.0
        xm = p1[0] + (p2[0] - p1[0]) * tm
        ym = p1[1] + (p2[1] - p1[1]) * tm
        rmid = math.hypot(xm, ym)
        if inner + 1e-9 < rmid < outer - 1e-9:
            continue
        xa = p1[0] + (p2[0] - p1[0]) * ta
        ya = p1[1] + (p2[1] - p1[1]) * ta
        xb = p1[0] + (p2[0] - p1[0]) * tb
        yb = p1[1] + (p2[1] - p1[1]) * tb
        ax.plot([xa, xb], [ya, yb], **plot_kwargs)

def polar_to_cart(r, theta):
    return r * np.cos(theta), r * np.sin(theta)

def regular_polygon(n, radius=1.0, rotation=0.0):
    thetas = np.linspace(0, 2*np.pi, n, endpoint=False) + rotation
    return np.stack([radius*np.cos(thetas), radius*np.sin(thetas)], axis=1)

def create_rune(ax, x, y, size, rotation_deg, color, alpha=0.95, char=None):
    if char is None:
        char = random.choice(RUNE_CHARS)
    img = load_rune_image(char) if 'load_rune_image' in globals() else None
    if img is None:
        try:
            img = Image.open(os.path.join(RUNES_DIR, f"rune_{ord(char):04x}.png")).convert("RGBA")
        except Exception:
            return

    img_r = img.rotate(-rotation_deg, resample=Image.BICUBIC, expand=True)

    if color and color.lower() not in ("white", "#ffffff"):
        try:
            rgb = tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        except Exception:
            rgb = (255, 255, 255)
        arr = np.array(img_r)
        alpha_mask = arr[:, :, 3:4] / 255.0
        color_layer = np.zeros_like(arr)
        color_layer[:, :, :3] = rgb
        color_layer[:, :, 3] = (alpha_mask[:, :, 0] * 255).astype(np.uint8)
        arr = color_layer
        img_r = Image.fromarray(arr, mode="RGBA")

    arr = np.asarray(img_r) / 255.0
    half = size / 2.0
    extent = [x - half, x + half, y - half, y + half]
    ax.imshow(arr, extent=extent, origin='upper', zorder=5, alpha=alpha, interpolation='bilinear', transform=ax.transData)

def draw_arc(ax, r, start, end, linewidth=1.0, color="#fff", alpha=1.0):
    ts = np.linspace(start, end, 512)
    xs, ys = polar_to_cart(r, ts)
    ax.plot(xs, ys, lw=linewidth, color=color, alpha=alpha, solid_capstyle='round')

def generate_magic_circle(ax, scale=1.0, palette=None, complexity=5, seed=None, complex_style=False, line_width_factor=1.0, rune_size_factor=1.0):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    if palette is None:
        palette = random.choice(PALETTES)
    color = random.choice(palette)
    accent = palette[0]

    ax.set_aspect('equal')
    ax.axis('off')
    base_r = 0.9 * scale

    n_layers = random.randint(3, 6)
    circle_radii = []
    for i in range(n_layers):
        r = base_r * (0.2 + 0.8 * (i + 1) / n_layers)
        circle_radii.append(r)

    if complex_style and len(circle_radii) >= 2:
        idx = random.randint(0, len(circle_radii)-2)
        outer_r = circle_radii[idx]
        inner_r = circle_radii[idx+1]
    else:
        outer_r = -1.0
        inner_r = -2.0

    char_positions = []
    if complex_style:
        avg_r = (outer_r + inner_r) / 2.0
        annulus_thickness = max(abs(outer_r - inner_r), abs(outer_r) * 0.06)
        est_circum = 2 * np.pi * avg_r

        DENSITY_FACTOR = 0.50
        approx_char_w = max(annulus_thickness * DENSITY_FACTOR, base_r * 0.008)

        rune_count = int(max(8, min(128, est_circum / max(approx_char_w, 1e-6))))
        rune_count = max(8, rune_count)

        base_angles = np.linspace(0, 2*np.pi, rune_count, endpoint=False)
        for theta in base_angles:
            rpos = avg_r
            x, y = polar_to_cart(rpos, theta)
            rotation = np.degrees(theta) + 90
            arc_len = (2 * np.pi * avg_r) / max(1, rune_count)
            char_w = min(annulus_thickness * 0.85, arc_len * 0.75) * rune_size_factor
            char_w = max(char_w, base_r * 0.01)
            char_positions.append((x, y, char_w, rotation))
    else:
        inner_r = 1.0
        outer_r = 0.0

    for r in circle_radii:
        if complex_style and (min(inner_r, outer_r) < r < max(inner_r, outer_r)):
            continue
        lw = (0.5 + 1.4 * random.random()) * line_width_factor
        ls = '-' if random.random() < 0.85 else '--'
        ts = np.linspace(0, 2*np.pi, 512)
        xs, ys = polar_to_cart_array(r, ts)
        ax.plot(xs, ys, lw=lw, color=color, ls=ls, alpha=0.95)

    n_pts = random.randint(5, 12)
    rot = random.random() * 2*np.pi
    poly = regular_polygon(n_pts, radius=base_r * (0.82 + 0.06*random.random()), rotation=rot)
    for i in range(n_pts):
        p1 = (poly[i,0], poly[i,1])
        p2 = (poly[(i+1)%n_pts,0], poly[(i+1)%n_pts,1])
        draw_segment_avoid_annulus(ax, p1, p2, min(inner_r, outer_r), max(inner_r, outer_r),
                                   color=color, lw=1.1 * line_width_factor, alpha=0.95)

    if random.random() < 0.75:
        step = random.randint(2, max(2, n_pts // 2))
        for i in range(n_pts):
            j = (i + step) % n_pts
            p1 = (poly[i,0], poly[i,1])
            p2 = (poly[j,0], poly[j,1])
            draw_segment_avoid_annulus(ax, p1, p2, min(inner_r, outer_r), max(inner_r, outer_r),
                                       color=color, lw=0.7 * line_width_factor, alpha=0.75)

    if random.random() < 0.9:
        m = random.randint(6, n_pts*2)
        angles = np.linspace(0, 2*np.pi, m, endpoint=False)
        for theta in angles:
            r_in = base_r * random.uniform(0.12, 0.35)
            r_out = base_r * random.uniform(0.7, 0.98)
            p1 = polar_to_cart(r_in, theta)
            p2 = polar_to_cart(r_out, theta)
            draw_segment_avoid_annulus(ax, p1, p2, min(inner_r, outer_r), max(inner_r, outer_r),
                                       color=color, lw=(0.4 + 0.5*random.random()) * line_width_factor, alpha=0.85)

    if complex_style:
        for (x, y, char_w, rotation) in char_positions:
            create_rune(ax, x, y, size=char_w, rotation_deg=rotation, color=color, alpha=0.98)

        k = random.randint(8, 20)
        angles = np.linspace(0, 2*np.pi, k, endpoint=False)
        for theta in angles:
            candidates = [r for r in circle_radii if not (min(inner_r, outer_r) < r < max(inner_r, outer_r))]
            if not candidates:
                rr = base_r * random.uniform(0.18, 0.6)
            else:
                rr = random.choice(candidates)
            cx, cy = polar_to_cart(rr, theta)
            t = random.random()
            if t < 0.3:
                circle_size = base_r * 0.008 * random.uniform(0.8, 1.6)
                ax.add_artist(plt.Circle((cx,cy), circle_size, color=color, fill=True, alpha=0.85, zorder=6))
            elif t < 0.65:
                sz = base_r * 0.02
                pts = regular_polygon(5, radius=sz, rotation=theta)
                pts = pts + np.array([cx,cy])
                ax.plot(np.append(pts[:,0], pts[0,0]), np.append(pts[:,1], pts[0,1]), lw=0.35, color=color, alpha=0.6)
            else:
                s = base_r * 0.015
                ax.plot([cx - s, cx + s], [cy, cy], lw=0.3, color=color, alpha=0.6)

    else:
        idx = random.randint(0, len(circle_radii)-1)
        rr = circle_radii[idx]
        k = random.randint(6, 12)
        angles = np.linspace(0, 2*np.pi, k, endpoint=False)
        for theta in angles:
            cx,cy = polar_to_cart(rr, theta)
            circle_size = base_r * 0.03
            circ = plt.Circle((cx,cy), circle_size, fill=False, lw=0.9, ec=accent, alpha=0.95)
            ax.add_artist(circ)
            if random.random() < 0.3 and idx < len(circle_radii) - 1:
                nr = circle_radii[idx+1]
                ex,ey = polar_to_cart(nr, theta)
                ax.plot([cx,ex],[cy,ey], lw=0.6, color=color, alpha=0.8)

    if random.random() < 0.9:
        inner_n = random.randint(3, 7)
        inner_poly = regular_polygon(inner_n, radius=base_r * random.uniform(0.08, 0.22),
                                     rotation=random.random() * 2 * np.pi)
        ax.plot(np.append(inner_poly[:,0], inner_poly[0,0]), np.append(inner_poly[:,1], inner_poly[0,1]),
                lw=0.9 * line_width_factor, color=color, alpha=0.95)
        if random.random() < 0.8:
            r = base_r * random.uniform(0.04, 0.1)
            ax.plot(*polar_to_cart(r, np.linspace(0, 2*np.pi, 256)), lw=1.0 * line_width_factor, color=accent, alpha=0.95)

    return ax

def save_single(filename, figsize=6, palette=None, complexity=5, seed=None, complex_style=False, transparent_bg=True, bgcolor="#111111", line_width_factor=1.0, rune_size_factor=1.0):
    fig = plt.figure(figsize=(figsize, figsize), dpi=200)
    ax = fig.add_subplot(111)

    if transparent_bg:
        fig.patch.set_alpha(0.0)
        ax.set_facecolor('none')
    else:
        fig.patch.set_facecolor(bgcolor)
        ax.set_facecolor(bgcolor)

    generate_magic_circle(ax, scale=1.0, palette=palette, complexity=complexity, seed=seed, complex_style=complex_style, line_width_factor=line_width_factor, rune_size_factor=rune_size_factor)

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.axis('off')

    plt.savefig(filename, transparent=transparent_bg, bbox_inches='tight', pad_inches=0.04, dpi=300)
    plt.close(fig)

def save_grid(outname="out/grid.png", cols=6, rows=4, cell_size=1.8):
    fig_w = cols * cell_size
    fig_h = rows * cell_size
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#111111")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        ax.set_facecolor("#111111")
        generate_magic_circle(ax, scale=1.0, palette=random.choice(PALETTES), complexity=random.randint(3,8),
                              seed=random.randint(0,999999), complex_style=random.random() < 0.6)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.axis('off')
    plt.subplots_adjust(wspace=0.2, hspace=0.2)
    plt.savefig(outname, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.02, dpi=200)
    plt.close(fig)

def get_user_choice(prompt, options, default=None):
    print(prompt)
    for i, option in enumerate(options, 1):
        print(f"{i}. {option}")
    while True:
        choice = input(f"请选择 (1-{len(options)}): ").strip()
        if not choice and default is not None:
            return default
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(options):
                return options[idx]
        except ValueError:
            pass
        print(f"无效选择，请输入 1-{len(options)} 之间的数字")

def get_float_input(prompt, default=None, min_val=None, max_val=None):
    while True:
        value = input(prompt).strip()
        if not value and default is not None:
            return default
        try:
            num = float(value)
            if min_val is not None and num < min_val:
                print(f"数值不能小于 {min_val}")
                continue
            if max_val is not None and num > max_val:
                print(f"数值不能大于 {max_val}")
                continue
            return num
        except ValueError:
            print("请输入有效的数字")

def get_yes_no(prompt, default=True):
    while True:
        response = input(f"{prompt} (y/n): ").strip().lower()
        if not response:
            return default
        if response in ['y', 'yes', '是']:
            return True
        if response in ['n', 'no', '否']:
            return False
        print("请输入 y/n 或 是/否")

def interactive_magic_circle_generator():
    print("=== 魔法阵生成器 ===")
    print("1. 生成单张魔法阵")
    print("2. 批量生成魔法阵")
    print("3. 生成网格展示")
    print("4. 退出")
    
    choice = input("请选择模式 (1-4): ").strip()
    
    output_dir = "out"
    os.makedirs(output_dir, exist_ok=True)
    
    if choice == "1":
        generate_single_magic_circle(output_dir)
    elif choice == "2":
        generate_batch_magic_circles(output_dir)
    elif choice == "3":
        generate_grid_magic_circles(output_dir)
    elif choice == "4":
        print("再见！")
        return
    else:
        print("无效选择")

def generate_single_magic_circle(output_dir):
    palette_choice = get_user_choice("选择颜色主题:", ["随机", "单色", "自定义"], "随机")
    if palette_choice == "自定义":
        color = input("输入颜色代码 (如 #FF0000): ").strip()
        palette = [color]
    else:
        palette = None
    
    complexity = get_float_input("输入复杂度 (1-10, 默认5): ", 5, 1, 10)
    complex_style = get_yes_no("使用复杂样式?", True)
    transparent_bg = get_yes_no("使用透明背景?", True)
    line_width = get_float_input("线条粗细因子 (0.5-2.0, 默认1.0): ", 1.0, 0.5, 2.0)
    rune_size = get_float_input("符文大小因子 (0.5-2.0, 默认1.0): ", 1.0, 0.5, 2.0)
    
    filename = os.path.join(output_dir, "magic_circle_single.png")
    save_single(filename, palette=palette, complexity=complexity, 
                complex_style=complex_style, transparent_bg=transparent_bg,
                line_width_factor=line_width, rune_size_factor=rune_size)
    print(f"魔法阵已保存到: {filename}")

def generate_batch_magic_circles(output_dir):
    count = get_float_input("生成数量 (1-50): ", 10, 1, 50)
    complex_ratio = get_float_input("复杂样式比例 (0-1, 默认0.5): ", 0.5, 0, 1)
    
    for i in range(int(count)):
        is_complex = random.random() < complex_ratio
        filename = os.path.join(output_dir, f"magic_circle_{i:03d}.png")
        save_single(filename, complex_style=is_complex)
        print(f"生成第 {i+1}/{count} 张: {filename}")

def generate_grid_magic_circles(output_dir):
    cols = get_float_input("列数 (2-8): ", 4, 2, 8)
    rows = get_float_input("行数 (2-6): ", 3, 2, 6)
    
    filename = os.path.join(output_dir, "magic_circle_grid.png")
    save_grid(filename, cols=int(cols), rows=int(rows))
    print(f"网格魔法阵已保存到: {filename}")

if __name__ == "__main__":
    interactive_magic_circle_generator()
