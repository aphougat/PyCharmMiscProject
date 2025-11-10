
#!/usr/bin/env python3
"""
Synthetic 1D Barcode Dataset Generator
- Creates YOLO-format dataset with images/labels
- Renders generic 1D barcodes, applies perspective, glare, blur, noise
- Paste onto provided backgrounds or auto-generated gradients
"""
import os, random, io, math, shutil, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

def jpeg_artifact(im, quality=None):
    if quality is None:
        quality = random.randint(35, 90)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def render_barcode_patch(code_text=None, height=140, quiet_zone=16):
    if code_text is None:
        alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        code_text = "".join(random.choice(alphabet) for _ in range(random.randint(10, 14)))
    num_bars = random.randint(30, 65)
    widths = np.clip(np.random.exponential(scale=3.0, size=num_bars).astype(int) + 1, 1, 9)
    bar_w = int(widths.sum()); W = bar_w + quiet_zone * 2; H = height
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    x = quiet_zone; black = True
    for w in widths:
        if black: dr.rectangle([x,0,x+w-1,H-1], fill=0)
        x += w; black = not black
    sticker = Image.new("L", (W, H + 40), 255); sticker.paste(im, (0,0))
    font = ImageFont.load_default()
    dr = ImageDraw.Draw(sticker)
    ttop = code_text[:3]; tbottom = code_text[-4:]
    dr.text((6, 6), ttop, fill=0, font=font)
    tw = dr.textlength(tbottom, font=font)
    dr.text((W - tw - 6, H + 8), tbottom, fill=0, font=font)
    sticker_rgb = Image.merge("RGB", (sticker, sticker, sticker))
    if random.random() < 0.4:
        sticker_rgb = sticker_rgb.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2,1.2)))
    return sticker_rgb

def find_perspective_coeffs(pa, pb):
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p2[0], p2[1], 1, 0, 0, 0, -p1[0]*p2[0], -p1[0]*p2[1]])
        matrix.append([0, 0, 0, p2[0], p2[1], 1, -p1[1]*p2[0], -p1[1]*p2[1]])
    A = np.matrix(matrix, dtype=float)
    B = np.array(pa).reshape(8)
    res = np.dot(np.linalg.pinv(A), B)
    return np.array(res).reshape(8)

def paste_with_perspective(bg, patch, box_quad):
    patch_rgba = patch.convert("RGBA")
    coeffs = find_perspective_coeffs(box_quad, [(0,0),(patch.size[0],0),(patch.size[0],patch.size[1]),(0,patch.size[1])])
    transformed = patch_rgba.transform(bg.size, Image.PERSPECTIVE, coeffs, resample=Image.BILINEAR)
    out = Image.alpha_composite(bg.convert("RGBA"), transformed)
    return out.convert("RGB")

def add_glare(im):
    im = im.convert("RGBA")
    W,H = im.size; overlay = Image.new("RGBA", (W,H), (0,0,0,0)); dr = ImageDraw.Draw(overlay)
    x0 = random.randint(-W//3, W//3); x1 = x0 + random.randint(W//3, int(0.8*W)); alpha = random.randint(20,60)
    for i in range(-3,3):
        dr.line([(x0+i,0),(x1+i,H)], fill=(255,255,255,alpha), width=random.randint(3,7))
    return Image.alpha_composite(im, overlay).convert("RGB")

def add_noise(im, sigma=6):
    arr = np.array(im).astype(np.int16); noise = np.random.normal(0, sigma, arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def place_barcode_on_bg(bg):
    bg = bg.convert("RGB"); max_side=1400; scale = min(max_side/max(bg.size),1.0)
    if scale<1.0: bg = bg.resize((int(bg.size[0]*scale), int(bg.size[1]*scale)), Image.BILINEAR)
    W,H = bg.size
    patch = render_barcode_patch(height=random.randint(80,180), quiet_zone=random.randint(8,22))
    s = random.uniform(0.5,1.6)
    patch = patch.resize((int(patch.size[0]*s), int(patch.size[1]*s)), Image.BICUBIC)
    px,py = patch.size; margin=40
    cx = random.randint(margin, W-margin); cy = random.randint(margin, H-margin)
    w = random.randint(int(px*0.6), int(px*1.2)); h = random.randint(int(py*0.7), int(py*1.1))
    tilt = random.uniform(-0.5,0.5); arc = random.uniform(-0.15,0.15)
    tl = (cx - w//2, cy - h//2)
    tr = (cx + w//2, cy - int(h//2*(1+tilt)))
    br = (cx + w//2, cy + h//2)
    bl = (cx - w//2, cy + int(h//2*(1-tilt)))
    tr = (tr[0], tr[1] + int(arc*w)); bl = (bl[0], bl[1] - int(arc*w))
    quad = [tl,tr,br,bl]
    im = paste_with_perspective(bg, patch, quad)
    if random.random()<0.5: im = add_glare(im)
    if random.random()<0.7: im = jpeg_artifact(im, quality=random.randint(45,85))
    if random.random()<0.6: im = add_noise(im, sigma=random.randint(2,8))
    if random.random()<0.4: im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3,1.0)))
    xs=[p[0] for p in quad]; ys=[p[1] for p in quad]
    x1,y1,x2,y2 = max(0,min(xs)), max(0,min(ys)), min(W-1,max(xs)), min(H-1,max(ys))
    xc=(x1+x2)/2/W; yc=(y1+y2)/2/H; bw=(x2-x1)/W; bh=(y2-y1)/H
    return im, (0,xc,yc,bw,bh)

def generate(output_dir="barcode_synth", backgrounds=None, n_train=1000, n_val=200):
    out = Path(output_dir)
    if out.exists(): shutil.rmtree(out)
    (out/"images/train").mkdir(parents=True, exist_ok=True)
    (out/"images/val").mkdir(parents=True, exist_ok=True)
    (out/"labels/train").mkdir(parents=True, exist_ok=True)
    (out/"labels/val").mkdir(parents=True, exist_ok=True)
    def pick_bg():
        if backgrounds:
            p = random.choice(backgrounds)
            bg = Image.open(p).convert("RGB")
            W,H = bg.size
            if min(W,H)>600 and random.random()<0.7:
                w = random.randint(int(W*0.6), W); h = random.randint(int(H*0.6), H)
                x0 = random.randint(0, W-w); y0 = random.randint(0, H-h)
                bg = bg.crop((x0,y0,x0+w,y0+h))
            return bg
        else:
            arr = np.zeros((720,1280,3), dtype=np.uint8)
            for y in range(720): arr[y,:,:] = 20+int(40*(y/720))
            return Image.fromarray(arr, "RGB")
    def save_example(split, idx, im, yolo_label):
        img_name=f"synthetic_{idx:06d}.jpg"; label_name=img_name.replace(".jpg",".txt")
        im.save(out/f"images/{split}"/img_name, quality=92)
        cls,xc,yc,bw,bh = yolo_label
        with open(out/f"labels/{split}"/label_name, "w") as f:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
    for i in range(n_train):
        im,lab = place_barcode_on_bg(pick_bg()); save_example("train", i, im, lab)
    for i in range(n_val):
        im,lab = place_barcode_on_bg(pick_bg()); save_example("val", i, im, lab)
    with open(out/"data.yaml","w") as f:
        f.write(textwrap.dedent(f"""\
        path: {out}
        train: images/train
        val: images/val
        nc: 1
        names: ['barcode']
        """))

if __name__ == "__main__":
    # Example usage: python make_barcode_dataset.py -- will write to ./barcode_synth
    generate()
