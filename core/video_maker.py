import os
import glob
import time
import math
import asyncio
import subprocess
import numpy as np
import librosa
import edge_tts
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageOps
from moviepy.editor import VideoClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
from core.audio_fx import generate_bgm
from media_router import build_consistent_prompt, generate_image_with_fallback


async def _edge_tts_once(text: str, voice: str, rate: str, out_path: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(out_path)


def _generate_tts_audio(text: str, voice: str, rate: str, out_path: str):
    voices_to_try = [
        voice,
        "hi-IN-SwaraNeural" if voice == "hi-IN-MadhurNeural" else "hi-IN-MadhurNeural",
    ]
    last_err = None

    for v in voices_to_try:
        for attempt in range(3):
            try:
                asyncio.run(_edge_tts_once(text, v, rate, out_path))
                if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
                    return
            except Exception as e:
                last_err = e
                print(f"Edge-TTS ({v}) attempt {attempt + 1} failed: {e}")
                time.sleep(2 + attempt * 2)

    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang="hi", slow=False)
        tts.save(out_path)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
            print("Audio generated via gTTS fallback")
            return
    except Exception as g_err:
        print(f"gTTS fallback failed: {g_err}")

    raise RuntimeError(f"All TTS providers failed: {last_err}")


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "/usr/share/fonts/truetype/Gargi/Gargi.ttf",
    ]
    candidates.extend(glob.glob("/usr/share/fonts/*/*Devanagari.ttf", recursive=True))
    candidates.extend(glob.glob("/usr/share/fonts/*/*Lohit.ttf", recursive=True))

    for fp in candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)

    os.makedirs("/tmp/fonts", exist_ok=True)
    dl_font = "/tmp/fonts/NotoSansDevanagari-Bold.ttf"
    if not os.path.exists(dl_font):
        try:
            import requests
            font_url = (
                "https://"
                + "github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/"
                + "NotoSansDevanagari/NotoSansDevanagari-Bold.ttf"
            )
            r = requests.get(font_url, timeout=30)
            if r.status_code == 200 and len(r.content) > 10000:
                with open(dl_font, "wb") as f:
                    f.write(r.content)
        except Exception as e:
            print(f"Font download failed: {e}")

    if os.path.exists(dl_font):
        return ImageFont.truetype(dl_font, size)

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


def _fetch_scene_image(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    fmt: str,
    out_path: str,
    prev_img=None,
) -> Image.Image:
    try:
        provider = generate_image_with_fallback(
            prompt=prompt,
            out_path=out_path,
            seed=seed,
            format_type=fmt,
        )
        if os.path.exists(out_path) and os.path.getsize(out_path) > 3000:
            img = Image.open(out_path).convert("RGBA")
            print(f"Scene image generated via {provider} ({fmt})")
            return img.resize((width, height), Image.Resampling.LANCZOS)
    except Exception as e:
        print(f"media_router failed: {e}")

    if prev_img is not None:
        print("Reusing mirrored/cropped previous scene image")
        mirrored = ImageOps.mirror(prev_img)
        w, h = mirrored.size
        cropped = mirrored.crop((int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88)))
        return cropped.resize((width, height), Image.Resampling.LANCZOS)

    raise RuntimeError(f"Could not generate initial scene image for prompt: {prompt[:80]}")


def build_video(script_data: dict, category: str, fmt: str, work_dir: str) -> str:
    os.makedirs(work_dir, exist_ok=True)
    width, height = (1080, 1920) if fmt == "short" else (1920, 1080)
    voice = "hi-IN-MadhurNeural" if category == "horror" else "hi-IN-SwaraNeural"
    rate = "-4%" if (category == "horror" and fmt == "short") else ("-8%" if category == "horror" else "+5%")
    font = _load_font(50 if fmt == "short" else 44)
    badge_font = _load_badge_font(34 if fmt == "short" else 30)
    vignette_overlay = _create_vignette(width, height, 175 if category == "horror" else 85)

    # Consistency fields from updated script_gen.py
    base_seed = int(script_data.get("seed", 44219))
    style_lock = script_data.get(
        "style_lock",
        "Photorealistic dark cinema horror photography, moody moonlight, eerie fog, no text"
        if category == "horror"
        else "3D Pixar-style colorful animated illustration, warm lighting, no text",
    )
    character_bible = script_data.get("character_bible", {})

    rng = np.random.default_rng(42)
    num_particles = 28
    px = rng.uniform(0, width, num_particles)
    py = rng.uniform(0, height, num_particles)
    pspeed = rng.uniform(20, 65, num_particles)
    psize = rng.integers(3, 7, num_particles)

    clips = []
    scene_timeline = []
    elapsed_time = 0.0
    total_scenes = len(script_data["scenes"])
    last_good_img = None

    for idx, scene in enumerate(script_data["scenes"]):
        aud_path = os.path.join(work_dir, f"aud_{idx}.mp3")
        img_path = os.path.join(work_dir, f"img_{idx}.png")

        _generate_tts_audio(scene["narration"], voice, rate, aud_path)
        y, sr = librosa.load(aud_path, sr=22050)
        audio_clip = AudioFileClip(aud_path)
        duration = audio_clip.duration + 0.15

        scene_type = scene.get("scene_type", "normal")
        mood = scene.get("mood", "suspense" if category == "horror" else "happy")
        if category == "horror" and idx == total_scenes - 1:
            scene_type = "jumpscare"

        scene_timeline.append({
            "start": elapsed_time,
            "end": elapsed_time + duration,
            "mood": mood,
            "scene_type": scene_type,
            "sfx": scene.get("sfx", "none"),
        })
        elapsed_time += duration

        hop = int(sr / 24)
        amps = [float(np.max(np.abs(y[i:i + hop]))) for i in range(0, len(y), hop)]
        max_amp = max(amps) if amps and max(amps) > 0 else 1.0

        # Consistent prompt builder (Character Bible + Style Lock + Scene)
        active_chars = scene.get("characters", [])
        consistent_prompt = build_consistent_prompt(
            scene["image_prompt"], style_lock, character_bible, active_chars
        )

        raw_img = _fetch_scene_image(
            prompt=consistent_prompt,
            width=width,
            height=height,
            seed=base_seed + idx,
            fmt=fmt,
            out_path=img_path,
            prev_img=last_good_img,
        )
        last_good_img = raw_img.copy()

        if category == "horror":
            raw_img = ImageEnhance.Contrast(raw_img).enhance(1.20)
            raw_img = ImageEnhance.Color(raw_img).enhance(0.80)

        base_img = raw_img.resize((int(width * 1.25), int(height * 1.25)))
        time.sleep(2)

        subtitle_text = scene.get("subtitle", scene["narration"])

        def make_frame(
            t,
            bg=base_img,
            dur=duration,
            amp_list=amps,
            m_amp=max_amp,
            sub=subtitle_text,
            s_idx=idx,
            s_type=scene_type,
        ):
            f_idx = min(int(t * 24), len(amp_list) - 1) if amp_list else 0
            loudness = (amp_list[f_idx] / m_amp) if amp_list else 0.0
            progress = t / max(dur, 0.1)

            if category == "horror" and s_type == "jumpscare" and 0.25 <= progress <= 0.75:
                lunge_progress = (progress - 0.25) / 0.50
                zoom = 1.0 + 0.24 * math.sin(lunge_progress * math.pi)
                zw, zh = int(bg.width * zoom), int(bg.height * zoom)
                frame_bg = bg.resize((zw, zh), Image.Resampling.BILINEAR)
                pan_x = -(zw - width) // 2 + int(np.random.randint(-24, 25))
                pan_y = -(zh - height) // 2 + int(np.random.randint(-24, 25))
            else:
                frame_bg = bg
                direction = 1 if s_idx % 2 == 0 else -1
                pan_x = int(-width * 0.12 + direction * (width * 0.07) * progress)
                pan_y = int(-height * 0.12 + math.sin(progress * math.pi) * 24)
                if category == "horror" and loudness > 0.78:
                    pan_x += int(np.random.randint(-10, 11))
                    pan_y += int(np.random.randint(-10, 11))

            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 255))
            canvas.paste(frame_bg, (pan_x, pan_y))
            canvas = Image.alpha_composite(canvas, vignette_overlay)
            draw = ImageDraw.Draw(canvas, "RGBA")

            p_color = (215, 225, 235, 42) if category == "horror" else (255, 245, 150, 120)
            for i in range(num_particles):
                cur_x = int((px[i] + math.sin(t * 1.4 + i) * 30) % width)
                cur_y = int((py[i] - t * pspeed[i]) % height)
                r = int(psize[i])
                draw.ellipse([cur_x - r, cur_y - r, cur_x + r, cur_y + r], fill=p_color)

            if category == "horror":
                if s_type == "jumpscare" and 0.30 <= progress <= 0.60 and (int(t * 24) % 4 == 0):
                    draw.rectangle([0, 0, width, height], fill=(150, 0, 0, 42))
                elif int(t * 12) % 23 == 0:
                    draw.rectangle([0, 0, width, height], fill=(0, 0, 0, 55))

            wrapped = _wrap_text(sub, draw, font, int(width * 0.86))
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (width - tw) // 2
            ty = int(height * 0.77) - th // 2

            pad = 20
            box_bg = (10, 10, 15, 195) if category == "horror" else (20, 30, 70, 185)
            txt_color = (245, 245, 250, 255) if category == "horror" else (255, 230, 80, 255)
            draw.rounded_rectangle(
                [tx - pad, ty - pad, tx + tw + pad, ty + th + pad],
                radius=16,
                fill=box_bg,
            )
            draw.multiline_text((tx, ty), wrapped, font=font, fill=txt_color, align="center")

            if category == "horror":
                badge_text = "HORROR"
                bb = draw.textbbox((0, 0), badge_text, font=badge_font)
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                bx = (width - bw) // 2
                by = int(height * 0.89)
                draw.rounded_rectangle(
                    [bx - 24, by - 10, bx + bw + 24, by + bh + 14],
                    radius=14,
                    fill=(245, 245, 245, 235),
                )
                draw.text((bx, by), badge_text, font=badge_font, fill=(15, 15, 20, 255))

            if t < 0.35:
                fade_alpha = int((1.0 - (t / 0.35)) * 220)
                draw.rectangle([0, 0, width, height], fill=(0, 0, 0, fade_alpha))

            return np.array(canvas.convert("RGB"))

        clip = VideoClip(make_frame, duration=duration).set_audio(audio_clip)
        clips.append(clip)

    full_video = concatenate_videoclips(clips, method="compose")

    bgm_path = os.path.join(work_dir, "bgm.wav")
    generate_bgm(bgm_path, full_video.duration, category, scene_timeline)
    bgm_clip = AudioFileClip(bgm_path)
    mixed_audio = CompositeAudioClip([full_video.audio, bgm_clip])
    full_video = full_video.set_audio(mixed_audio)

    raw_output = os.path.join(work_dir, "raw_video.mp4")
    output_path = os.path.join(work_dir, "final_video.mp4")
    full_video.write_videofile(raw_output, fps=24, codec="libx264", audio_codec="aac", threads=4, logger=None)

    if fmt == "short" and full_video.duration > 58.5:
        speed = full_video.duration / 57.5
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                raw_output,
                "-filter_complex",
                f"[0:v]setpts={1.0 / speed:.4f}*PTS[v];[0:a]atempo={min(speed, 1.5):.4f}[a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-c:a",
                "aac",
                output_path,
            ],
            check=True,
        )
        return output_path

    return raw_output
