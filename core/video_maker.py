import os
import time
import math
import asyncio
import subprocess
import urllib.parse
import requests
import numpy as np
import librosa
import edge_tts
from io import BytesIO
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from moviepy.editor import VideoClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
from core.audio_fx import generate_bgm

_genai_client = None
if os.environ.get("GEMINI_API_KEY"):
    _genai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

async def _tts(text: str, voice: str, rate: str, out_path: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(out_path)

def _load_font(size: int):
    font_paths = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

def _load_badge_font(size: int):
    badge_paths = [
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for fp in badge_paths:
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

def _create_vignette(width: int, height: int, strength: int = 165) -> Image.Image:
    y, x = np.ogrid[:height, :width]
    cx, cy = width / 2.0, height / 2.0
    dist = np.sqrt(((x - cx) / cx) * 2 + ((y - cy) / cy) * 2)
    alpha = np.clip((dist - 0.55) * strength, 0, 210).astype(np.uint8)
    vig = np.zeros((height, width, 4), dtype=np.uint8)
    vig[:, :, 3] = alpha
    return Image.fromarray(vig, mode="RGBA")

def _fetch_scene_image(prompt: str, width: int, height: int, seed: int, category: str, fmt: str) -> Image.Image:
    aspect_ratio = "9:16" if fmt == "short" else "16:9"

    # Layer 1: Gemini Native Image Generation (uses existing GEMINI_API_KEY)
    if _genai_client is not None:
        gemini_img_models = [
            "gemini-2.5-flash-image",
            "gemini-2.0-flash-exp-image-generation",
        ]
        for g_model in gemini_img_models:
            try:
                res = _genai_client.models.generate_content(
                    model=g_model,
                    contents=f"Generate a cinematic vertical {aspect_ratio} illustration: {prompt}",
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio=aspect_ratio)
                    )
                )
                for candidate in getattr(res, "candidates", []) or []:
                    for part in getattr(candidate.content, "parts", []) or []:
                        if getattr(part, "inline_data", None) and part.inline_data.data:
                            img = Image.open(BytesIO(part.inline_data.data)).convert("RGBA")
                            if img.size[0] > 200:
                                print(f"Scene image generated via {g_model}")
                                return img
            except Exception as e:
                print(f"{g_model} failed: {e}")

        # Layer 2: Imagen 3 / Imagen 4 fallback
        for im_model in ["imagen-3.0-generate-002", "imagen-4.0-generate-001"]:
            try:
                res = _genai_client.models.generate_images(
                    model=im_model,
                    prompt=prompt,
                    config={"number_of_images": 1, "aspect_ratio": aspect_ratio}
                )
                if res.generated_images:
                    img_bytes = res.generated_images[0].image.image_bytes
                    print(f"Scene image generated via {im_model}")
                    return Image.open(BytesIO(img_bytes)).convert("RGBA")
            except Exception as e:
                print(f"{im_model} failed: {e}")

    # Layer 3: Pollinations.ai (image.pollinations.ai & gen.pollinations.ai)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    encoded_prompt = urllib.parse.quote(prompt[:400])
    endpoints = [
        f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true&model=flux&seed={seed}",
        f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true&model=turbo&seed={seed+7}",
        f"https://gen.pollinations.ai/image/{encoded_prompt}?width={width}&height={height}&nologo=true&seed={seed+13}",
    ]
    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=60)
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image/"):
                img = Image.open(BytesIO(resp.content)).convert("RGBA")
                if img.size[0] > 200:
                    print("Scene image generated via Pollinations")
                    return img
        except Exception as e:
            print(f"Pollinations failed: {e}")
        time.sleep(3)

    raise RuntimeError(f"All image generators failed for prompt: {prompt[:80]}")

def build_video(script_data: dict, category: str, fmt: str, work_dir: str) -> str:
    os.makedirs(work_dir, exist_ok=True)
    width, height = (1080, 1920) if fmt == "short" else (1920, 1080)
    voice = "hi-IN-MadhurNeural" if category == "horror" else "hi-IN-SwaraNeural"
    rate = "-4%" if (category == "horror" and fmt == "short") else ("-8%" if category == "horror" else "+5%")
    font = _load_font(52 if fmt == "short" else 46)
    badge_font = _load_badge_font(34 if fmt == "short" else 30)
    vignette_overlay = _create_vignette(width, height, 175 if category == "horror" else 85)

    rng = np.random.default_rng(42)
    num_particles = 32
    px = rng.uniform(0, width, num_particles)
    py = rng.uniform(0, height, num_particles)
    pspeed = rng.uniform(20, 65, num_particles)
    psize = rng.integers(3, 8, num_particles)

    clips = []
    jumpscare_timestamps = []
    elapsed_time = 0.0
    total_scenes = len(script_data["scenes"])

    for idx, scene in enumerate(script_data["scenes"]):
        aud_path = os.path.join(work_dir, f"aud_{idx}.mp3")

        asyncio.run(_tts(scene["narration"], voice, rate, aud_path))
        y, sr = librosa.load(aud_path, sr=22050)
        audio_clip = AudioFileClip(aud_path)
        duration = audio_clip.duration + 0.15

        scene_type = scene.get("scene_type", "normal")
        if category == "horror" and idx == total_scenes - 1:
            scene_type = "jumpscare"

        if scene_type == "jumpscare" and category == "horror":
            jumpscare_timestamps.append(elapsed_time + min(1.2, duration * 0.35))

        elapsed_time += duration

        hop = int(sr / 24)
        amps = [float(np.max(np.abs(y[i:i+hop]))) for i in range(0, len(y), hop)]
        max_amp = max(amps) if amps and max(amps) > 0 else 1.0

        raw_img = _fetch_scene_image(scene["image_prompt"], width, height, idx + 101, category, fmt)
        if category == "horror":
            raw_img = ImageEnhance.Contrast(raw_img).enhance(1.20)
            raw_img = ImageEnhance.Color(raw_img).enhance(0.80)

        base_img = raw_img.resize((int(width * 1.25), int(height * 1.25)))
        time.sleep(2)

        subtitle_text = scene.get("subtitle", scene["narration"])

        def make_frame(t, bg=base_img, dur=duration, amp_list=amps, m_amp=max_amp, sub=subtitle_text, s_idx=idx, s_type=scene_type):
            f_idx = min(int(t * 24), len(amp_list) - 1) if amp_list else 0
            loudness = (amp_list[f_idx] / m_amp) if amp_list else 0.0
            progress = t / max(dur, 0.1)

            if category == "horror" and s_type == "jumpscare" and 0.25 <= progress <= 0.75:
                lunge_progress = (progress - 0.25) / 0.50
                zoom = 1.0 + 0.24 * math.sin(lunge_progress * math.pi)
                zw, zh = int(bg.width * zoom), int(bg.height * zoom)
                frame_bg = bg.resize((zw, zh), Image.Resampling.BILINEAR)
                pan_x = -(zw - width) // 2 + int(np.random.randint(-26, 27))
                pan_y = -(zh - height) // 2 + int(np.random.randint(-26, 27))
            else:
                frame_bg = bg
                direction = 1 if s_idx % 2 == 0 else -1
                pan_x = int(-width * 0.12 + direction * (width * 0.07) * progress)
                pan_y = int(-height * 0.12 + math.sin(progress * math.pi) * 24)
                if category == "horror" and loudness > 0.78:
                    pan_x += int(np.random.randint(-12, 13))
                    pan_y += int(np.random.randint(-12, 13))

            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 255))
            canvas.paste(frame_bg, (pan_x, pan_y))
            canvas = Image.alpha_composite(canvas, vignette_overlay)
            draw = ImageDraw.Draw(canvas, "RGBA")

            p_color = (215, 225, 235, 45) if category == "horror" else (255, 245, 150, 120)
            for i in range(num_particles):
                cur_x = int((px[i] + math.sin(t * 1.4 + i) * 30) % width)
                cur_y = int((py[i] - t * pspeed[i]) % height)
                r = int(psize[i])
                draw.ellipse([cur_x - r, cur_y - r, cur_x + r, cur_y + r], fill=p_color)

            if category == "horror":
                if s_type == "jumpscare" and 0.28 <= progress <= 0.65 and (int(t * 24) % 3 == 0):
                    draw.rectangle([0, 0, width, height], fill=(160, 0, 0, 80))
                elif int(t * 12) % 19 == 0:
                    draw.rectangle([0, 0, width, height], fill=(0, 0, 0, 65))

            wrapped = _wrap_text(sub, draw, font, int(width * 0.86))
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (width - tw) // 2
            ty = int(height * 0.77) - th // 2

            pad = 20
            box_bg = (10, 10, 15, 195) if category == "horror" else (20, 30, 70, 185)
            txt_color = (245, 245, 250, 255) if category == "horror" else (255, 230, 80, 255)
            draw.rounded_rectangle([tx - pad, ty - pad, tx + tw + pad, ty + th + pad], radius=16, fill=box_bg)
            draw.multiline_text((tx, ty), wrapped, font=font, fill=txt_color, align="center")

            if category == "horror":
                badge_text = "HORROR"
                bb = draw.textbbox((0, 0), badge_text, font=badge_font)
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                bx = (width - bw) // 2
                by = int(height * 0.89)
                draw.rounded_rectangle([bx - 24, by - 10, bx + bw + 24, by + bh + 14], radius=14, fill=(245, 245, 245, 235))
                draw.text((bx, by), badge_text, font=badge_font, fill=(15, 15, 20, 255))

            if t < 0.35:
                fade_alpha = int((1.0 - (t / 0.35)) * 220)
                draw.rectangle([0, 0, width, height], fill=(0, 0, 0, fade_alpha))

            return np.array(canvas.convert("RGB"))

        clip = VideoClip(make_frame, duration=duration).set_audio(audio_clip)
        clips.append(clip)

    full_video = concatenate_videoclips(clips, method="compose")

    bgm_path = os.path.join(work_dir, "bgm.wav")
    generate_bgm(bgm_path, full_video.duration, category, jumpscare_timestamps)
    bgm_clip = AudioFileClip(bgm_path)
    mixed_audio = CompositeAudioClip([full_video.audio, bgm_clip])
    full_video = full_video.set_audio(mixed_audio)

    raw_output = os.path.join(work_dir, "raw_video.mp4")
    output_path = os.path.join(work_dir, "final_video.mp4")
    full_video.write_videofile(raw_output, fps=24, codec="libx264", audio_codec="aac", threads=4, logger=None)

    if fmt == "short" and full_video.duration > 58.5:
        speed = full_video.duration / 57.5
        subprocess.run([
            "ffmpeg", "-y", "-i", raw_output,
            "-filter_complex", f"[0:v]setpts={1.0/speed:.4f}*PTS[v];[0:a]atempo={min(speed, 1.5):.4f}[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", output_path
        ], check=True)
        return output_path

    return raw_output
