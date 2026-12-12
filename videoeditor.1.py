!apt-get update -qq && apt-get install -y -qq ffmpeg
!pip install -q faster-whisper auto-editor gradio torch scipy nvidia-cublas-cu12 nvidia-cudnn-cu12

import os
import ctypes
import glob
import traceback
import subprocess
import torch
import numpy as np
import scipy.io.wavfile as wavfile
import gradio as gr
from faster_whisper import WhisperModel

# Preload CUDA 12 libraries for faster-whisper / ctranslate2 on newer Colab runtimes
for lib_pattern in ["*cublas*.so*", "*cudnn*.so*"]:
    for lib_path in glob.glob(f"/usr/local/lib/python*/dist-packages/nvidia/**/lib/{lib_pattern}", recursive=True):
        try:
            ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

# Load Whisper on GPU if CUDA 12 works, otherwise automatically fall back to fast CPU int8
try:
    if torch.cuda.is_available():
        whisper_model = WhisperModel("base", device="cuda", compute_type="float16")
        print("Loaded Whisper model on GPU (CUDA).")
    else:
        raise RuntimeError("No GPU")
except Exception as e:
    print(f"Using CPU mode for Whisper ({e})...")
    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

def format_ass_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs}:{mins:02d}:{secs:05.2f}"

def create_styled_captions(video_path, ass_path, caption_color):
    temp_wav = "workspace/whisper_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", temp_wav
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    _, audio_data = wavfile.read(temp_wav)
    audio_float = audio_data.astype(np.float32) / 32768.0

    # Safely transcribe with automatic CPU fallback if runtime CUDA error occurs
    global whisper_model
    try:
        segments, _ = whisper_model.transcribe(audio_float, word_timestamps=True)
        segments = list(segments)
    except RuntimeError:
        whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = whisper_model.transcribe(audio_float, word_timestamps=True)
        segments = list(segments)
    
    color_map = {
        "Yellow": "&H0000FFFF",
        "Cyan": "&H00FFFF00",
        "White": "&H00FFFFFF",
        "Neon Green": "&H0000FF00"
    }
    primary_color = color_map.get(caption_color, "&H0000FFFF")

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,70,{primary_color},&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,50,50,200,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header)
        for segment in segments:
            if segment.words:
                words = segment.words
                for i in range(0, len(words), 3):
                    chunk = words[i:i+3]
                    start = format_ass_time(chunk[0].start)
                    end = format_ass_time(chunk[-1].end)
                    text = " ".join([w.word.strip() for w in chunk]).upper()
                    styled_text = f"{{\\fscx85\\fscy85\\t(0,80,\\fscx100\\fscy100)}}{text}"
                    f.write(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{styled_text}\n")
            else:
                start = format_ass_time(segment.start)
                end = format_ass_time(segment.end)
                text = segment.text.strip().upper()
                f.write(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")

def auto_edit_video(input_video, remove_noise, cut_silences, add_captions, visual_style, caption_color, punch_zoom):
    if not input_video:
        return None, "Please upload a video first."

    try:
        os.makedirs("workspace", exist_ok=True)
        current_video = input_video
        
        # Step 1: Audio Noise Reduction & Normalization
        if remove_noise:
            step1_out = "workspace/step1_clean.mp4"
            res = subprocess.run([
                "ffmpeg", "-y", "-i", current_video,
                "-af", "afftdn=nf=-25,highpass=f=80,loudnorm",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                step1_out
            ], capture_output=True, text=True)
            if res.returncode != 0:
                return None, f"FFmpeg Audio Error:\n{res.stderr[-400:]}"
            current_video = step1_out

        # Step 2: Remove Dead Air & Pauses
        if cut_silences:
            step2_out = "workspace/step2_trimmed.mp4"
            res = subprocess.run([
                "auto-editor", current_video,
                "--margin", "0.2s",
                "-o", step2_out
            ], capture_output=True, text=True)
            if res.returncode != 0:
                return None, f"Auto-Editor Error:\n{res.stderr[-400:]}"
            current_video = step2_out

        # Step 3: Build Visual Effects & Filters Chain
        filters = []
        
        if visual_style == "Vibrant & Crisp":
            filters.append("eq=contrast=1.10:saturation=1.20:brightness=0.02")
        elif visual_style == "Cinematic Moody":
            filters.append("eq=contrast=1.18:saturation=0.85:gamma=0.95,vignette=PI/4")
        elif visual_style == "Black & White Classic":
            filters.append("hue=s=0,eq=contrast=1.25")

        if punch_zoom:
            filters.append("scale=iw*1.12:ih*1.12,crop=iw/1.12:ih/1.12:'if(lt(mod(t,8),3), (iw-ow)/2, 0)':'if(lt(mod(t,8),3), (ih-oh)/2, 0)'")

        # Step 4: Generate & Burn Animated Captions
        if add_captions:
            ass_path = "workspace/captions.ass"
            create_styled_captions(current_video, ass_path, caption_color)
            filters.append(f"ass={ass_path}")

        # Step 5: Render Final Output
        final_output = "workspace/final_edited_video.mp4"
        cmd = ["ffmpeg", "-y", "-i", current_video]
        if filters:
            cmd.extend(["-vf", ",".join(filters)])
        cmd.extend([
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", final_output
        ])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None, f"Final Render Error:\n{res.stderr[-400:]}"

        return final_output, "Editing complete! Preview or download your video."

    except Exception:
        return None, f"Error Details:\n{traceback.format_exc()[-500:]}"

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("# Automated Offline-Ready AI Video Editor")
    gr.Markdown("Upload any raw video, select your automated effects and style presets, and generate a polished edit.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="1. Upload Raw Video")
            
            gr.Markdown("### 2. Automated Editing Controls")
            remove_noise = gr.Checkbox(label="Reduce Background Noise & Normalize Voice", value=True)
            cut_silences = gr.Checkbox(label="Auto-Cut Dead Air & Silent Pauses", value=True)
            punch_zoom = gr.Checkbox(label="Add Dynamic Periodic Punch-In Zooms", value=True)
            
            visual_style = gr.Dropdown(
                choices=["Original", "Vibrant & Crisp", "Cinematic Moody", "Black & White Classic"],
                value="Vibrant & Crisp",
                label="Color Grade / Visual Style"
            )
            
            add_captions = gr.Checkbox(label="Generate Animated Pop-Up Captions", value=True)
            caption_color = gr.Dropdown(
                choices=["Yellow", "Cyan", "White", "Neon Green"],
                value="Yellow",
                label="Caption Highlight Color"
            )
            
            run_btn = gr.Button("Auto-Edit Video", variant="primary")
            
        with gr.Column():
            video_output = gr.Video(label="3. Final Edited Video")
            status_text = gr.Textbox(label="Status", lines=6, interactive=False)

    run_btn.click(
        fn=auto_edit_video,
        inputs=[video_input, remove_noise, cut_silences, add_captions, visual_style, caption_color, punch_zoom],
        outputs=[video_output, status_text]
    )

app.launch(share=True, debug=True)

