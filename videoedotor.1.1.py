!apt-get update -qq && apt-get install -y -qq ffmpeg
!pip install -q faster-whisper auto-editor gradio torch scipy nvidia-cublas-cu12 nvidia-cudnn-cu12

import os, random, ctypes, glob, traceback, subprocess, torch
import numpy as np
import scipy.io.wavfile as wavfile
import gradio as gr
from faster_whisper import WhisperModel

for pat in ["*cublas*.so*", "*cudnn*.so*"]:
    for p in glob.glob(f"/usr/local/lib/python*/dist-packages/nvidia/**/lib/{pat}", recursive=True):
        try: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError: pass

try:
    whisper_model = WhisperModel("base", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
except Exception:
    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

def fmt_time(s):
    return f"{int(s//3600)}:{int((s%3600)//60):02d}:{s%60:05.2f}"

def get_dims(path):
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    try: return map(int, res.stdout.strip().split(","))
    except Exception: return 1080, 1920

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

def build_captions(video_path, ass_path, color_name, style_name, popups_on, random_pos=False):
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
    fs_main, fs_pop = max(36, int(h * 0.042)), max(32, int(h * 0.036))
    colors = {"Yellow": "&H0000FFFF", "Cyan": "&H00FFFF00", "Neon Green": "&H0000FF00", "Hot Pink": "&H00B469FF", "White": "&H00FFFFFF"}
    hi = colors.get(color_name, "&H0000FFFF")
    main_align = 5 if random_pos else 2
    header = f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Main,Arial,{fs_main},{hi},&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,1,0,1,4,2,{main_align},40,40,{int(h*0.12)},1\nStyle: Pop,Arial,{fs_pop},&H00000000,&H000000FF,{hi},{hi},-1,0,0,0,100,100,1,0,3,12,0,5,30,30,30,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    badges = ["&H0000FFFF", "&H00FFFF00", "&H0000FF00", "&H00FF99FF"]
    last_pop = -5.0
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        for seg in segs:
            words = seg.words or []
            if not words:
                pos_tag = f"{{\\pos{random_safe_pos(w, h, fs_main)}}}" if random_pos else ""
                f.write(f"Dialogue: 0,{fmt_time(seg.start)},{fmt_time(seg.end)},Main,,0,0,0,,{pos_tag}{seg.text.strip().upper()}\n")
                continue
            for i in range(0, len(words), 3):
                chunk = words[i:i+3]
                chunk_pos = f"\\pos{random_safe_pos(w, h, fs_main)}" if random_pos else ""
                if style_name == "Word-by-Word Karaoke Highlight":
                    for ai, aw in enumerate(chunk):
                        parts = [f"{{\\c{hi}\\fscx115\\fscy115\\t(0,90,\\fscx105\\fscy105)}}{wo.word.strip().upper()}{{\\r}}" if idx == ai else f"{{\\c&H00FFFFFF}}{wo.word.strip().upper()}{{\\r}}" for idx, wo in enumerate(chunk)]
                        lead = f"{{{chunk_pos}}}" if chunk_pos else ""
                        f.write(f"Dialogue: 0,{fmt_time(aw.start)},{fmt_time(aw.end)},Main,,0,0,0,,{lead}{' '.join(parts)}\n")
                else:
                    txt = " ".join(wo.word.strip().upper() for wo in chunk)
                    f.write(f"Dialogue: 0,{fmt_time(chunk[0].start)},{fmt_time(chunk[-1].end)},Main,,0,0,0,,{{\\fscx80\\fscy80{chunk_pos}\\t(0,90,\\fscx100\\fscy100)}}{txt}\n")
                if popups_on and (chunk[0].start - last_pop) > 4.5:
                    long_w = [wo.word.strip().upper().strip(".,!?") for wo in chunk if len(wo.word.strip()) >= 5]
                    if long_w and random.random() < 0.65:
                        kw, px, py = random.choice(long_w), random.choice([int(w*0.25), int(w*0.75)]), random.randint(int(h*0.16), int(h*0.35))
                        tilt, bg = random.choice([-6, -4, 4, 6]), random.choice(badges)
                        tag = f"{{\\pos({px},{py})\\frz{tilt}\\3c{bg}\\4c{bg}\\fscx40\\fscy40\\alpha&HFF&\\t(0,120,\\fscx108\\fscy108\\alpha&H00&)\\t(120,200,\\fscx100\\fscy100)\\t(1200,1500,\\alpha&HFF&)}}{kw}!"
                        f.write(f"Dialogue: 1,{fmt_time(chunk[0].start)},{fmt_time(min(chunk[-1].end+0.8, chunk[0].start+1.8))},Pop,,0,0,0,,{tag}\n")
                        last_pop = chunk[0].start

def auto_edit(vid, music, noise, silence, enhance_vid, grade, col_trans, zoom, shake, caps, cap_style, cap_col, rand_pos, popups, m_vol):
    if not vid: return None, "Please upload a video first."
    try:
        os.makedirs("workspace", exist_ok=True)
        cur = vid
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
        vf = []
        if enhance_vid:
            vf.append("hqdn3d=1.5:1.2:6:4.5,cas=0.35")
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
        if caps or popups:
            ass_p = "workspace/caps.ass"
            build_captions(cur, ass_p, cap_col, cap_style, popups, random_pos=rand_pos)
            vf.append(f"ass={ass_p}")
        final_p = "workspace/final_edit.mp4"
        if music:
            cmd = ["ffmpeg", "-y", "-i", cur, "-stream_loop", "-1", "-i", music]
            if vf: cmd.extend(["-vf", ",".join(vf)])
            af = f"[1:a]volume={m_vol}[bg];[0:a]asplit=2[v][sc];[bg][sc]sidechaincompress=threshold=0.03:ratio=8:attack=15:release=250[db];[v][db]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            cmd.extend(["-filter_complex", af, "-map", "0:v", "-map", "[aout]", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", final_p])
        else:
            cmd = ["ffmpeg", "-y", "-i", cur]
            if vf: cmd.extend(["-vf", ",".join(vf)])
            cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", final_p])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0: return None, f"Render Error:\n{r.stderr[-350:]}"
        return final_p, "Done! All enhancements, transitions, zooms, pop-ups, and captions applied."
    except Exception:
        return None, f"Error:\n{traceback.format_exc()[-450:]}"

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("# Pro Automated Offline AI Video Editor")
    with gr.Row():
        with gr.Column():
            v_in = gr.Video(label="1. Upload Raw Video")
            m_in = gr.Audio(label="Optional: Background Music (Auto-Ducks)", type="filepath")
            m_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.01, label="Music Volume")
            c_noise = gr.Checkbox(label="Noise Reduction + Studio Voice Compression", value=True)
            c_sil = gr.Checkbox(label="Auto-Cut Dead Air & Pauses", value=True)
            c_enh = gr.Checkbox(label="Enhance Video (Denoise + Clarity/Sharpen)", value=True)
            d_grade = gr.Dropdown(["Original", "Vibrant & Crisp", "Cinematic Moody", "Warm Golden Hour", "Cyberpunk Neon", "Black & White Classic"], value="Vibrant & Crisp", label="Color Grade")
            c_trans = gr.Checkbox(label="Dynamic Color Transitioning & Flash Cuts", value=True)
            c_zoom = gr.Checkbox(label="Periodic Punch-In Zooms", value=True)
            c_shake = gr.Checkbox(label="Impact Shake & Motion Drift", value=True)
            c_caps = gr.Checkbox(label="Dynamic Captions", value=True)
            d_cstyle = gr.Dropdown(["Word-by-Word Karaoke Highlight", "3-Word Pop-Up Chunks"], value="Word-by-Word Karaoke Highlight", label="Caption Style")
            d_ccol = gr.Dropdown(["Yellow", "Cyan", "Neon Green", "Hot Pink", "White"], value="Yellow", label="Highlight & Badge Color")
            c_rand_pos = gr.Checkbox(label="Random Subtitle Positions (Corners / Center / Anywhere)", value=True)
            c_pop = gr.Checkbox(label="Random Screen Keyword Pop-Up Badges", value=True)
            btn = gr.Button("Render Full Pro Edit", variant="primary")
        with gr.Column():
            v_out = gr.Video(label="2. Final Edited Video")
            status = gr.Textbox(label="Status", lines=5, interactive=False)
    btn.click(auto_edit, [v_in, m_in, c_noise, c_sil, c_enh, d_grade, c_trans, c_zoom, c_shake, c_caps, d_cstyle, d_ccol, c_rand_pos, c_pop, m_vol], [v_out, status])
    app.launch(share=True, debug=True)
