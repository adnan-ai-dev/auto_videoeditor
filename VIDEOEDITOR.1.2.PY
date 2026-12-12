!apt-get update -qq && apt-get install -y -qq ffmpeg
!pip install -q faster-whisper auto-editor gradio torch torchvision pillow scipy nvidia-cublas-cu12 nvidia-cudnn-cu12

import os, random, ctypes, glob, traceback, subprocess, math, torch
import numpy as np
import scipy.io.wavfile as wavfile
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torchvision.transforms.functional as TF
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
import gradio as gr
from faster_whisper import WhisperModel

for pat in ["*cublas*.so*", "*cudnn*.so*"]:
    for p in glob.glob(f"/usr/local/lib/python*/dist-packages/nvidia/**/lib/{pat}", recursive=True):
        try: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError: pass

device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    whisper_model = WhisperModel("base", device=device, compute_type="float16" if device == "cuda" else "int8")
except Exception:
    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

seg_model = None
def get_seg_model():
    global seg_model
    if seg_model is None:
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        seg_model = deeplabv3_resnet50(weights=weights).to(device).eval()
    return seg_model

ANIMALS_10 = ["Lion", "Wolf", "Fox", "Elephant", "Tiger", "Bear", "Deer", "Panther", "Panda", "Horse"]
BIRDS_10 = ["Eagle", "Owl", "Falcon", "Flamingo", "Peacock", "Parrot", "Swan", "Toucan", "Hawk", "Crow"]
PLANTS_10 = ["Monstera", "Fern", "Palm", "Bamboo", "Cactus", "Rose", "Sunflower", "Bonsai", "Ivy", "Lavender"]

WALL_COLORS = {
    "Studio Slate": (42, 48, 58),
    "Warm Cream": (236, 226, 208),
    "Midnight Navy": (18, 28, 54),
    "Sage Green": (78, 108, 92),
    "Terracotta": (168, 86, 66),
    "Charcoal": (26, 26, 30),
    "Soft Blush": (228, 194, 198),
    "Ocean Teal": (28, 92, 106),
}

def list_local_videos():
    exts = ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.webm")
    found = []
    for root_dir in ["/content", "."]:
        if os.path.exists(root_dir):
            for ext in exts:
                found.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    clean = []
    for p in sorted(set(os.path.abspath(x) for x in found)):
        bn = os.path.basename(p)
        if not bn.startswith(("s1", "s2", "s_bg", "s_xfade", "final_edit", "seg1", "seg2", "seg3", "bg_no_audio")):
            clean.append(p)
    return clean

def refresh_videos():
    vids = list_local_videos()
    return gr.update(choices=vids, value=vids[0] if vids else None)

def fmt_time(s):
    return f"{int(s//3600)}:{int((s%3600)//60):02d}:{s%60:05.2f}"

def get_dims(path):
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    try: return map(int, res.stdout.strip().split(","))
    except Exception: return 1080, 1920

def get_duration(path):
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path], capture_output=True, text=True)
    try: return max(1.0, float(res.stdout.strip()))
    except Exception: return 10.0

def random_safe_pos(w, h, fs_main):
    pad_x = max(int(w * 0.22), fs_main * 3)
    pad_y = max(int(h * 0.14), fs_main * 2)
    x_min, x_max = pad_x, max(pad_x + 10, w - pad_x)
    y_min, y_max = pad_y, max(pad_y + 10, h - pad_y)
    preset = random.choice(["tl", "tr", "bl", "br", "mid", "any"])
    if preset == "tl":
        return random.randint(x_min, int(w * 0.42)), random.randint(y_min, int(h * 0.32))
    if preset == "tr":
        return random.randint(int(w * 0.58), x_max), random.randint(y_min, int(h * 0.32))
    if preset == "bl":
        return random.randint(x_min, int(w * 0.42)), random.randint(int(h * 0.68), y_max)
    if preset == "br":
        return random.randint(int(w * 0.58), x_max), random.randint(int(h * 0.68), y_max)
    if preset == "mid":
        return random.randint(int(w * 0.32), int(w * 0.68)), random.randint(int(h * 0.40), int(h * 0.60))
    return random.randint(x_min, x_max), random.randint(y_min, y_max)

def draw_3d_motif_shape(draw, motif, cx, cy, size, base_rgb):
    r, g, b = base_rgb
    shadow_col = (max(0, r - 65), max(0, g - 65), max(0, b - 65), 160)
    hi_col = (min(255, r + 65), min(255, g + 65), min(255, b + 65), 220)
    mid_col = (r, g, b, 215)
    s = size
    dx, dy = max(4, int(s * 0.06)), max(4, int(s * 0.06))

    def draw_emblem(ox, oy, col):
        if motif in ANIMALS_10:
            draw.ellipse([ox - s, oy - s, ox + s, oy + s], fill=col)
            draw.polygon([(ox - int(s*0.75), oy - int(s*0.35)), (ox - int(s*0.95), oy - int(s*1.15)), (ox - int(s*0.25), oy - int(s*0.75))], fill=col)
            draw.polygon([(ox + int(s*0.75), oy - int(s*0.35)), (ox + int(s*0.95), oy - int(s*1.15)), (ox + int(s*0.25), oy - int(s*0.75))], fill=col)
        elif motif in BIRDS_10:
            draw.polygon([(ox - s, oy + int(s*0.2)), (ox, oy - int(s*0.95)), (ox + s, oy + int(s*0.2)), (ox + int(s*0.25), oy + int(s*0.65)), (ox - int(s*0.25), oy + int(s*0.65))], fill=col)
            draw.polygon([(ox, oy - int(s*0.2)), (ox + int(s*1.25), oy - int(s*0.55)), (ox + int(s*0.45), oy + int(s*0.25))], fill=col)
        else:
            draw.line([(ox, oy + s), (ox, oy - int(s*0.85))], fill=col, width=max(4, int(s*0.12)))
            for ang in (-0.7, 0.7, -1.25, 1.25):
                lx = ox + int(math.sin(ang) * s * 0.85)
                ly = oy - int(math.cos(ang) * s * 0.55)
                draw.ellipse([min(ox, lx) - int(s*0.25), min(oy, ly) - int(s*0.25), max(ox, lx) + int(s*0.25), max(oy, ly) + int(s*0.25)], fill=col)

    draw_emblem(cx + dx, cy + dy, shadow_col)
    draw_emblem(cx, cy, mid_col)
    draw_emblem(cx - dx // 2, cy - dy // 2, hi_col)

def build_wall_backdrop(w, h, wall_color_name, motif_choice):
    base = WALL_COLORS.get(wall_color_name, (42, 48, 58))
    wall = Image.new("RGBA", (w, h), (*base, 255))

    rng = np.random.default_rng(42)
    arr = np.array(wall, dtype=np.float32)
    yy = np.linspace(0.88, 1.08, h)[:, None, None]
    arr[:, :, :3] = np.clip(arr[:, :, :3] * yy + rng.normal(0, 3.0, (h, w, 1)), 0, 255)
    wall = Image.fromarray(arr.astype(np.uint8), "RGBA")
    draw = ImageDraw.Draw(wall, "RGBA")

    if motif_choice and motif_choice != "None":
        if motif_choice == "Random Animal (10)":
            chosen_list = [random.choice(ANIMALS_10) for _ in range(3)]
        elif motif_choice == "Random Bird (10)":
            chosen_list = [random.choice(BIRDS_10) for _ in range(3)]
        elif motif_choice == "Random Plant (10)":
            chosen_list = [random.choice(PLANTS_10) for _ in range(3)]
        else:
            chosen_list = [motif_choice]

        spots = [(int(w * 0.18), int(h * 0.34)), (int(w * 0.82), int(h * 0.34)), (int(w * 0.50), int(h * 0.20))]
        motif_size = max(42, int(min(w, h) * 0.085))
        accent_palette = [(218, 178, 92), (120, 205, 190), (235, 130, 105), (175, 195, 235)]

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(18, int(h * 0.024)))
        except Exception:
            font = ImageFont.load_default()

        for idx, (sx, sy) in enumerate(spots[:max(1, len(chosen_list))]):
            m_name = chosen_list[idx % len(chosen_list)]
            m_col = accent_palette[idx % len(accent_palette)]
            draw_3d_motif_shape(draw, m_name, sx, sy, motif_size, m_col)
            label = m_name.upper()
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx, ty = sx - tw // 2, sy + motif_size + max(8, int(h * 0.012))
            draw.text((tx + 2, ty + 2), label, fill=(0, 0, 0, 150), font=font)
            draw.text((tx, ty), label, fill=(250, 250, 250, 225), font=font)

    return wall.convert("RGB")

def remove_video_background(in_path, out_path, wall_color_name, motif_choice):
    model = get_seg_model()
    w, h = get_dims(in_path)
    wall_rgb = build_wall_backdrop(w, h, wall_color_name, motif_choice)
    wall_f32 = np.array(wall_rgb, dtype=np.float32)

    seg_w = max(256, (w // 2) - ((w // 2) % 2))
    seg_h = max(256, (h // 2) - ((h // 2) % 2))

    fps_out = 24
    raw_audio = "workspace/bg_orig_audio.aac"
    has_audio = subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-vn", "-c:a", "aac", "-b:a", "192k", raw_audio],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0

    decode_cmd = [
        "ffmpeg", "-y", "-i", in_path,
        "-vf", f"fps={fps_out},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    temp_vid = "workspace/bg_no_audio.mp4"
    encode_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps_out),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        temp_vid
    ]

    dec = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    fg_classes = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], device=device)
    frame_bytes = w * h * 3
    batch_size = 16 if device == "cuda" else 4

    try:
        while True:
            batch_frames = []
            for _ in range(batch_size):
                buf = dec.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                batch_frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)))

            if not batch_frames:
                break

            small_tensors = []
            for fr in batch_frames:
                im_small = Image.fromarray(fr).resize((seg_w, seg_h), Image.BILINEAR)
                small_tensors.append(TF.normalize(TF.to_tensor(im_small), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))

            inp = torch.stack(small_tensors).to(device)
            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast("cuda"):
                        preds = model(inp)["out"].argmax(1)
                else:
                    preds = model(inp)["out"].argmax(1)
                fg_mask = torch.isin(preds, fg_classes).float().unsqueeze(1)
                full_mask = torch.nn.functional.interpolate(fg_mask, size=(h, w), mode="bilinear", align_corners=False)
                masks_np = full_mask.squeeze(1).cpu().numpy()

            for fr, m_np in zip(batch_frames, masks_np):
                a_img = Image.fromarray((np.clip(m_np, 0.0, 1.0) * 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.5))
                a_f = np.array(a_img, dtype=np.float32)[:, :, None] / 255.0
                comp = (fr.astype(np.float32) * a_f + wall_f32 * (1.0 - a_f)).astype(np.uint8)
                enc.stdin.write(comp.tobytes())
    finally:
        dec.stdout.close()
        dec.wait()
        enc.stdin.close()
        enc.wait()

    if has_audio and os.path.exists(raw_audio) and os.path.exists(temp_vid):
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", temp_vid, "-i", raw_audio, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_path],
            capture_output=True, text=True
        )
        return out_path if r.returncode == 0 else temp_vid
    return temp_vid if os.path.exists(temp_vid) else in_path

def build_captions(video_path, ass_path, color_name, style_name, popups_on, random_pos=False, angled_caps=True, zoom_out_caps=True):
    wav_path = "workspace/whisper.wav"
    subprocess.run(["ffmpeg", "-y", "-i", video_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, data = wavfile.read(wav_path)
    audio = data.astype(np.float32) / 32768.0
    global whisper_model
    try:
        segs, _ = whisper_model.transcribe(audio, word_timestamps=True)
        segs = list(segs)
    except RuntimeError:
        whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        segs, _ = whisper_model.transcribe(audio, word_timestamps=True)
        segs = list(segs)
    w, h = get_dims(video_path)
    fs_main = max(44, int(h * 0.054)) if zoom_out_caps else max(36, int(h * 0.042))
    fs_pop = max(34, int(h * 0.038))
    colors = {"Yellow": "&H0000FFFF", "Cyan": "&H00FFFF00", "Neon Green": "&H0000FF00", "Hot Pink": "&H00B469FF", "White": "&H00FFFFFF"}
    hi = colors.get(color_name, "&H0000FFFF")
    main_align = 5 if random_pos else 2
    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\n\n"
        f"[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Main,Arial,{fs_main},{hi},&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,5,2,{main_align},40,40,{int(h*0.12)},1\n"
        f"Style: Pop,Arial,{fs_pop},&H00000000,&H000000FF,{hi},&H00000000,-1,0,0,0,100,100,1,0,1,10,0,5,30,30,30,1\n\n"
        f"[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    badges = ["&H0000FFFF", "&H00FFFF00", "&H0000FF00", "&H00FF99FF"]
    angles = [-8, -5, -3, 0, 3, 5, 8]
    last_pop = -5.0
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        for seg in segs:
            words = seg.words or []
            if not words:
                pos_tag = f"\\pos{random_safe_pos(w, h, fs_main)}" if random_pos else ""
                ang_tag = f"\\frz{random.choice(angles)}" if angled_caps else ""
                anim_tag = "\\fscx122\\fscy122\\t(0,140,\\fscx100\\fscy100)" if zoom_out_caps else ""
                prefix = f"{{{pos_tag}{ang_tag}{anim_tag}}}" if (pos_tag or ang_tag or anim_tag) else ""
                f.write(f"Dialogue: 0,{fmt_time(seg.start)},{fmt_time(seg.end)},Main,,0,0,0,,{prefix}{seg.text.strip().upper()}\n")
                continue
            for i in range(0, len(words), 3):
                chunk = words[i:i+3]
                chunk_pos = f"\\pos{random_safe_pos(w, h, fs_main)}" if random_pos else ""
                chunk_ang = f"\\frz{random.choice(angles)}" if angled_caps else ""
                if style_name == "Word-by-Word Karaoke Highlight":
                    for ai, aw in enumerate(chunk):
                        parts = [
                            f"{{\\c{hi}\\fscx124\\fscy124\\t(0,110,\\fscx100\\fscy100)}}{wo.word.strip().upper()}{{\\r}}"
                            if idx == ai else f"{{\\c&H00FFFFFF}}{wo.word.strip().upper()}{{\\r}}"
                            for idx, wo in enumerate(chunk)
                        ]
                        lead_tags = f"{chunk_pos}{chunk_ang}"
                        lead = f"{{{lead_tags}}}" if lead_tags else ""
                        f.write(f"Dialogue: 0,{fmt_time(aw.start)},{fmt_time(aw.end)},Main,,0,0,0,,{lead}{' '.join(parts)}\n")
                else:
                    txt = " ".join(wo.word.strip().upper() for wo in chunk)
                    start_scale = "\\fscx122\\fscy122\\t(0,140,\\fscx100\\fscy100)" if zoom_out_caps else "\\fscx80\\fscy80\\t(0,90,\\fscx100\\fscy100)"
                    f.write(f"Dialogue: 0,{fmt_time(chunk[0].start)},{fmt_time(chunk[-1].end)},Main,,0,0,0,,{{{start_scale}{chunk_pos}{chunk_ang}}}{txt}\n")
                if popups_on and (chunk[0].start - last_pop) > 4.5:
                    long_w = [wo.word.strip().upper().strip(".,!?") for wo in chunk if len(wo.word.strip()) >= 5]
                    if long_w and random.random() < 0.65:
                        kw, px, py = random.choice(long_w), random.choice([int(w*0.25), int(w*0.75)]), random.randint(int(h*0.16), int(h*0.35))
                        tilt, bg = random.choice([-7, -4, 4, 7]), random.choice(badges)
                        tag = f"{{\\pos({px},{py})\\frz{tilt}\\3c{bg}\\4c&H00000000&\\fscx125\\fscy125\\alpha&HFF&\\t(0,120,\\fscx104\\fscy104\\alpha&H00&)\\t(120,200,\\fscx100\\fscy100)\\t(1200,1500,\\alpha&HFF&)}}{kw}!"
                        f.write(f"Dialogue: 1,{fmt_time(chunk[0].start)},{fmt_time(min(chunk[-1].end+0.8, chunk[0].start+1.8))},Pop,,0,0,0,,{tag}\n")
                        last_pop = chunk[0].start

def build_momentary_tv_glitch(w, h, dur):
    count = max(4, min(6, int(dur // 5) + 3))
    filters = []
    used_t = []
    bar_h = max(24, int(h * 0.06))
    span_y = max(100, h - bar_h)
    speed_y = max(260, int(h * 1.25))
    for _ in range(count):
        t0 = round(random.uniform(0.5, max(0.9, dur - 1.5)), 2)
        if any(abs(t0 - u) < 1.8 for u in used_t):
            continue
        used_t.append(t0)
        t1 = round(min(dur, t0 + random.uniform(0.28, 0.58)), 2)
        bar_y = f"mod((t-{t0})*{speed_y},{span_y})"
        en_win = f"between(t,{t0},{t1})"
        filters.append(f"drawbox=x=0:y='{bar_y}':w={w}:h={bar_h}:color=white@0.26:t=fill:enable='{en_win}'")
        filters.append(f"drawbox=x=0:y='{bar_y}':w={w}:h=3:color=white@0.55:t=fill:enable='{en_win}'")
        for _ in range(3):
            g_start = round(random.uniform(t0, max(t0 + 0.03, t1 - 0.08)), 2)
            g_end = round(min(t1, g_start + random.uniform(0.06, 0.14)), 2)
            gy = random.randint(int(h * 0.08), max(int(h * 0.10), int(h * 0.90)))
            gh = random.randint(3, max(6, int(h * 0.011)))
            g_col = random.choice(["white@0.55", "cyan@0.42", "red@0.42"])
            filters.append(f"drawbox=x=0:y={gy}:w={w}:h={gh}:color={g_col}:t=fill:enable='between(t,{g_start},{g_end})'")
    return filters

def apply_xfade_cuts(cur_path, dur, trans_name):
    if trans_name == "None (Direct Cuts)" or dur < 4.0:
        return cur_path
    seg_dur = round(dur / 3.0, 2)
    if seg_dur < 1.5:
        return cur_path
    xf_dur = 0.45
    t_map = {
        "Smooth Dissolve": "dissolve",
        "Wipe Left": "wipeleft",
        "Slide Up": "slideup",
        "Circle Open": "circleopen",
        "Random Mix": random.choice(["dissolve", "wipeleft", "slideup", "circleopen"])
    }
    tr = t_map.get(trans_name, "dissolve")
    out_xf = "workspace/s_xfade.mp4"
    c1 = "workspace/seg1.mp4"
    c2 = "workspace/seg2.mp4"
    c3 = "workspace/seg3.mp4"
    subprocess.run(["ffmpeg", "-y", "-i", cur_path, "-t", str(seg_dur), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-c:a", "aac", c1], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-i", cur_path, "-ss", str(seg_dur), "-t", str(seg_dur), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-c:a", "aac", c2], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-i", cur_path, "-ss", str(seg_dur * 2), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-c:a", "aac", c3], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    off1 = max(0.2, round(seg_dur - xf_dur, 2))
    off2 = max(off1 + 0.5, round(seg_dur * 2 - xf_dur * 2, 2))
    fc = (
        f"[0:v]fps=30,format=yuv420p[v0];[1:v]fps=30,format=yuv420p[v1];[2:v]fps=30,format=yuv420p[v2];"
        f"[v0][v1]xfade=transition={tr}:duration={xf_dur}:offset={off1}[vx1];"
        f"[vx1][v2]xfade=transition={tr}:duration={xf_dur}:offset={off2}[vout];"
        f"[0:a][1:a]acrossfade=d={xf_dur}[ax1];[ax1][2:a]acrossfade=d={xf_dur}[aout]"
    )
    r = subprocess.run(["ffmpeg", "-y", "-i", c1, "-i", c2, "-i", c3, "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-c:a", "aac", "-b:a", "192k", out_xf], capture_output=True, text=True)
    return out_xf if r.returncode == 0 else cur_path

def auto_edit(local_vid_choice, uploaded_file, music, noise, silence, rem_bg, wall_col, wall_motif, enhance_vid, tv_glitch, flip_cuts, cinema_bars, xfade_style, grade, col_trans, zoom, shake, caps, cap_style, cap_col, rand_pos, angled_caps, zoom_out_caps, popups, m_vol):
    src_vid = (local_vid_choice.strip() if isinstance(local_vid_choice, str) and local_vid_choice.strip() else "") or uploaded_file
    if not src_vid or not os.path.exists(src_vid):
        return None, "No video found. Pick your file from '1A. Local Colab Video' or upload a file."
    try:
        os.makedirs("workspace", exist_ok=True)
        cur = src_vid
        if noise:
            out1 = "workspace/s1.mp4"
            r = subprocess.run(["ffmpeg", "-y", "-i", cur, "-af", "afftdn=nf=-25,highpass=f=85,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,loudnorm", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", out1], capture_output=True, text=True)
            if r.returncode != 0: return None, f"Audio Error:\n{r.stderr[-350:]}"
            cur = out1
        if silence:
            out2 = "workspace/s2.mp4"
            r = subprocess.run(["auto-editor", cur, "--margin", "0.18s", "-o", out2], capture_output=True, text=True)
            if r.returncode != 0: return None, f"Auto-Editor Error:\n{r.stderr[-350:]}"
            cur = out2
        if rem_bg:
            out_bg = "workspace/s_bg_removed.mp4"
            cur = remove_video_background(cur, out_bg, wall_col, wall_motif)

        dur = get_duration(cur)
        cur = apply_xfade_cuts(cur, dur, xfade_style)
        dur = get_duration(cur)
        w, h = get_dims(cur)

        vf = ["setsar=1"]
        if enhance_vid:
            vf.append("hqdn3d=1.5:1.2:6:4.5,cas=0.35")
        if flip_cuts and dur > 3.0:
            f_start = round(dur * 0.35, 2)
            f_end = round(min(dur - 0.3, f_start + min(1.4, dur * 0.14)), 2)
            if f_end > f_start:
                vf.append(f"hflip=enable='between(t,{f_start},{f_end})'")
        grades = {"Vibrant & Crisp": "eq=contrast=1.10:saturation=1.22:brightness=0.02", "Cinematic Moody": "eq=contrast=1.18:saturation=0.85:gamma=0.95,vignette=PI/4", "Warm Golden Hour": "colorbalance=rs=0.08:gs=0.03:bs=-0.08,eq=contrast=1.08:saturation=1.15", "Cyberpunk Neon": "colorbalance=rs=0.06:bs=0.12,eq=contrast=1.20:saturation=1.35", "Black & White Classic": "hue=s=0,eq=contrast=1.28"}
        if grade in grades: vf.append(grades[grade])
        if col_trans:
            vf.append("hue=h='14*sin(t*0.8)':s='1+0.18*sin(t*1.2)'")
            vf.append("eq=brightness='if(lt(mod(t,6),0.18), 0.14*(1-mod(t,6)/0.18), 0)':eval=frame")
        if zoom and shake:
            vf.append("scale=iw*1.16:ih*1.16,crop=iw/1.16:ih/1.16:'if(lt(mod(t,7),2.8), (iw-ow)/2 + if(lt(mod(t,7),0.25), 14*sin(t*65), 0), (iw-ow)*0.1)':'if(lt(mod(t,7),2.8), (ih-oh)/2 + if(lt(mod(t,7),0.25), 14*cos(t*65), 0), (ih-oh)*0.1)'")
        elif zoom:
            vf.append("scale=iw*1.14:ih*1.14,crop=iw/1.14:ih/1.14:'if(lt(mod(t,7),2.8), (iw-ow)/2, 0)':'if(lt(mod(t,7),2.8), (ih-oh)/2, 0)'")
        elif shake:
            vf.append("scale=iw*1.06:ih*1.06,crop=iw/1.06:ih/1.06:'(iw-ow)/2 + 8*sin(t*12)':'(ih-oh)/2 + 8*cos(t*10)'")
        if tv_glitch:
            vf.extend(build_momentary_tv_glitch(w, h, dur))
        if cinema_bars:
            bar_px = max(24, int(h * 0.07))
            vf.append(f"drawbox=x=0:y=0:w={w}:h={bar_px}:color=black:t=fill")
            vf.append(f"drawbox=x=0:y={h - bar_px}:w={w}:h={bar_px}:color=black:t=fill")
        if caps or popups:
            ass_p = "workspace/caps.ass"
            build_captions(cur, ass_p, cap_col, cap_style, popups, random_pos=rand_pos, angled_caps=angled_caps, zoom_out_caps=zoom_out_caps)
            ass_esc = ass_p.replace("\\", "/").replace(":", "\\:")
            vf.append(f"ass='{ass_esc}'")
        final_p = "workspace/final_edit.mp4"
        if music:
            cmd = ["ffmpeg", "-y", "-i", cur, "-stream_loop", "-1", "-i", music]
            if vf: cmd.extend(["-vf", ",".join(vf)])
            af = f"[1:a]volume={m_vol}[bg];[0:a]asplit=2[v][sc];[bg][sc]sidechaincompress=threshold=0.03:ratio=8:attack=15:release=250[db];[v][db]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            cmd.extend(["-filter_complex", af, "-map", "0:v", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", final_p])
        else:
            cmd = ["ffmpeg", "-y", "-i", cur]
            if vf: cmd.extend(["-vf", ",".join(vf)])
            cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", final_p])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0: return None, f"Render Error:\n{r.stderr[-450:]}"
        return final_p, f"Done! Rendered {os.path.basename(src_vid)} -> {final_p}"
    except Exception:
        return None, f"Error:\n{traceback.format_exc()[-450:]}"

motif_options = (
    ["None", "Random Animal (10)", "Random Bird (10)", "Random Plant (10)"]
    + ANIMALS_10 + BIRDS_10 + PLANTS_10
)

initial_vids = list_local_videos()

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("# Pro Automated Offline AI Video Editor")
    with gr.Row():
        with gr.Column():
            with gr.Row():
                d_local_vid = gr.Dropdown(
                    choices=initial_vids,
                    value=initial_vids[0] if initial_vids else None,
                    label="1A. Local Colab Video (Instant — No Upload Needed)",
                    allow_custom_value=True
                )
                btn_ref = gr.Button("Refresh List", scale=0)
            f_in = gr.File(label="1B. Or Upload Raw Video File", file_types=["video"], type="filepath")
            m_in = gr.Audio(label="Optional: Background Music (Auto-Ducks)", type="filepath")
            m_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.01, label="Music Volume")
            c_noise = gr.Checkbox(label="Noise Reduction + Studio Voice Compression", value=True)
            c_sil = gr.Checkbox(label="Auto-Cut Dead Air & Pauses", value=True)
            c_bg = gr.Checkbox(label="Remove Video Background & Place on Wall", value=False)
            d_wall = gr.Dropdown(list(WALL_COLORS.keys()), value="Studio Slate", label="Background Wall Color")
            d_motif = gr.Dropdown(motif_options, value="Lion", label="3D / Printed Wall Motif (10 Animals, 10 Birds, 10 Plants)")
            c_enh = gr.Checkbox(label="Enhance Video (Denoise + Clarity/Sharpen)", value=True)
            c_tv = gr.Checkbox(label="Momentary Old-TV Antenna Scan-Bar & Lines", value=True)
            c_flip = gr.Checkbox(label="Brief Horizontal Flip Cut Moment", value=False)
            c_bars = gr.Checkbox(label="Cinematic Letterbox Bars", value=False)
            d_xfade = gr.Dropdown(["None (Direct Cuts)", "Random Mix", "Smooth Dissolve", "Wipe Left", "Slide Up", "Circle Open"], value="None (Direct Cuts)", label="Segment Cut Transition")
            d_grade = gr.Dropdown(["Original", "Vibrant & Crisp", "Cinematic Moody", "Warm Golden Hour", "Cyberpunk Neon", "Black & White Classic"], value="Vibrant & Crisp", label="Color Grade")
            c_trans = gr.Checkbox(label="Dynamic Color Transitioning & Flash Cuts", value=True)
            c_zoom = gr.Checkbox(label="Periodic Punch-In Zooms", value=True)
            c_shake = gr.Checkbox(label="Impact Shake & Motion Drift", value=True)
            c_caps = gr.Checkbox(label="Dynamic Captions", value=True)
            d_cstyle = gr.Dropdown(["Word-by-Word Karaoke Highlight", "3-Word Pop-Up Chunks"], value="Word-by-Word Karaoke Highlight", label="Caption Style")
            d_ccol = gr.Dropdown(["Yellow", "Cyan", "Neon Green", "Hot Pink", "White"], value="Yellow", label="Highlight & Badge Color")
            c_rand_pos = gr.Checkbox(label="Random Subtitle Positions (Corners / Center / Anywhere)", value=True)
            c_angled = gr.Checkbox(label="Random Subtitle Angles (Tilted Lines)", value=True)
            c_zoom_out = gr.Checkbox(label="Bold Larger Captions with Zoom-Out (No Box Behind Text)", value=True)
            c_pop = gr.Checkbox(label="Random Screen Keyword Pop-Up Badges", value=True)
            btn = gr.Button("Render Full Pro Edit", variant="primary")
        with gr.Column():
            v_out = gr.Video(label="2. Final Edited Video")
            status = gr.Textbox(label="Status", lines=5, interactive=False)
    btn_ref.click(refresh_videos, outputs=[d_local_vid])
    btn.click(
        auto_edit,
        [d_local_vid, f_in, m_in, c_noise, c_sil, c_bg, d_wall, d_motif, c_enh, c_tv, c_flip, c_bars, d_xfade, d_grade, c_trans, c_zoom, c_shake, c_caps, d_cstyle, d_ccol, c_rand_pos, c_angled, c_zoom_out, c_pop, m_vol],
        [v_out, status]
    )
    app.launch(share=True, debug=True, max_file_size="500mb")
