import os
import math
import asyncio
import urllib.parse
import requests
import numpy as np
import librosa
import edge_tts
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import VideoClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
from core.audio_fx import generate_bgm

async def _tts(text: str, voice: str, rate: str, out_path: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(out_path)

def _load_font(size: int):
    font_paths = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

def _wrap_text(text: str, draw: ImageDraw.Draw, font, max_width: int):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines[-2:])

def build_video(script_data: dict, category: str, fmt: str, work_dir: str) -> str:
    os.makedirs(work_dir, exist_ok=True)
    width, height = (1080, 1920) if fmt == "short" else (1920, 1080)
    voice = "hi-IN-MadhurNeural" if category == "horror" else "hi-IN-SwaraNeural"
    rate = "-8%" if category == "horror" else "+4%"
    font = _load_font(54 if fmt == "short" else 48)

    rng = np.random.default_rng(42)
    num_particles = 45
    px = rng.uniform(0, width, num_particles)
    py = rng.uniform(0, height, num_particles)
    pspeed = rng.uniform(25, 80, num_particles)
    psize = rng.integers(3, 9, num_particles)

    clips = []
    for idx, scene in enumerate(script_data["scenes"]):
        aud_path = os.path.join(work_dir, f"aud_{idx}.mp3")

        asyncio.run(_tts(scene["narration"], voice, rate, aud_path))
        y, sr = librosa.load(aud_path, sr=22050)
        audio_clip = AudioFileClip(aud_path)
        duration = audio_clip.duration + 0.25

        hop = int(sr / 24)
        amps = [float(np.max(np.abs(y[i:i+hop]))) for i in range(0, len(y), hop)]
        max_amp = max(amps) if amps and max(amps) > 0 else 1.0

        encoded_prompt = urllib.parse.quote(scene["image_prompt"])
        img_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true&seed={idx+101}"
        resp = requests.get(img_url, timeout=90)
        base_img = Image.open(BytesIO(resp.content)).convert("RGBA").resize((int(width * 1.14), int(height * 1.14)))

        subtitle_text = scene.get("subtitle", scene["narration"])

        def make_frame(t, bg=base_img, dur=duration, amp_list=amps, m_amp=max_amp, sub=subtitle_text, s_idx=idx):
            f_idx = min(int(t * 24), len(amp_list) - 1) if amp_list else 0
            loudness = (amp_list[f_idx] / m_amp) if amp_list else 0.0

            progress = t / max(dur, 0.1)
            direction = 1 if s_idx % 2 == 0 else -1
            pan_x = int(-width * 0.07 + direction * (width * 0.05) * progress)
            pan_y = int(-height * 0.07 + math.sin(progress * math.pi) * 20)

            if category == "horror" and loudness > 0.78:
                pan_x += int(np.random.randint(-10, 10))
                pan_y += int(np.random.randint(-10, 10))

            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 255))
            canvas.paste(bg, (pan_x, pan_y))
            draw = ImageDraw.Draw(canvas, "RGBA")

            p_color = (200, 210, 220, 75) if category == "horror" else (255, 245, 150, 140)
            for i in range(num_particles):
                cur_x = int((px[i] + math.sin(t * 1.5 + i) * 25) % width)
                cur_y = int((py[i] - t * pspeed[i]) % height)
                r = int(psize[i])
                draw.ellipse([cur_x - r, cur_y - r, cur_x + r, cur_y + r], fill=p_color)

            if category == "horror" and (int(t * 12) % 19 == 0):
                draw.rectangle([0, 0, width, height], fill=(0, 0, 0, 65))

            wrapped = _wrap_text(sub, draw, font, int(width * 0.86))
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (width - tw) // 2
            ty = int(height * 0.80) - th // 2

            pad = 22
            box_bg = (15, 0, 0, 185) if category == "horror" else (20, 30, 70, 185)
            txt_color = (255, 235, 235, 255) if category == "horror" else (255, 230, 80, 255)
            draw.rounded_rectangle([tx - pad, ty - pad, tx + tw + pad, ty + th + pad], radius=18, fill=box_bg)
            draw.multiline_text((tx, ty), wrapped, font=font, fill=txt_color, align="center")

            return np.array(canvas.convert("RGB"))

        clip = VideoClip(make_frame, duration=duration).set_audio(audio_clip)
        clips.append(clip)

    full_video = concatenate_videoclips(clips, method="compose")

    bgm_path = os.path.join(work_dir, "bgm.wav")
    generate_bgm(bgm_path, full_video.duration, category)
    bgm_clip = AudioFileClip(bgm_path)
    mixed_audio = CompositeAudioClip([full_video.audio, bgm_clip])
    full_video = full_video.set_audio(mixed_audio)

    output_path = os.path.join(work_dir, "final_video.mp4")
    full_video.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", threads=4, logger=None)
    return output_path
