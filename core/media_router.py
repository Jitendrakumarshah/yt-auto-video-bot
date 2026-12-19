import os
import json
import time
import urllib.parse
import subprocess
import requests
from pathlib import Path

# ------------------------------------------------------------------
# 1. CONSISTENCY BUILDER
# ------------------------------------------------------------------
def build_consistent_prompt(scene_prompt: str, style_lock: str, character_bible: dict, active_chars: list) -> str:
    char_descs = []
    for c in active_chars:
        if c.lower() in character_bible:
            char_descs.append(character_bible[c.lower()])
    chars_text = ", ".join(char_descs)
    full_prompt = f"{style_lock}. {chars_text}. Scene: {scene_prompt}. High detail, cinematic lighting, no text, no watermark."
    return full_prompt.strip()


# ------------------------------------------------------------------
# 2. MULTI-PROVIDER IMAGE GENERATOR (5+ Fallbacks)
# ------------------------------------------------------------------
def _img_cloudflare(prompt: str, out_path: str, seed: int) -> bool:
    acct = os.getenv("CF_ACCOUNT_ID")
    token = os.getenv("CF_API_TOKEN")
    if not acct or not token:
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, json={"prompt": prompt, "seed": seed, "num_steps": 6}, timeout=45)
    if r.status_code == 200:
        data = r.json().get("result", {})
        if "image" in data:
            import base64
            Path(out_path).write_bytes(base64.b64decode(data["image"]))
            return True
    return False


def _img_together(prompt: str, out_path: str, seed: int) -> bool:
    key = os.getenv("TOGETHER_API_KEY")
    if not key:
        return False
    url = "https://api.together.xyz/v1/images/generations"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": "black-forest-labs/FLUX.1-schnell-Free",
        "prompt": prompt,
        "width": 1280,
        "height": 720,
        "steps": 4,
        "seed": seed,
        "n": 1
    }
    r = requests.post(url, headers=headers, json=payload, timeout=45)
    if r.status_code == 200:
        img_url = r.json()["data"][0]["url"]
        Path(out_path).write_bytes(requests.get(img_url, timeout=30).content)
        return True
    return False


def _img_huggingface(prompt: str, out_path: str, seed: int) -> bool:
    token = os.getenv("HF_TOKEN")
    if not token:
        return False
    url = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(url, headers=headers, json={"inputs": prompt, "parameters": {"seed": seed}}, timeout=60)
    if r.status_code == 200 and "image" in r.headers.get("content-type", ""):
        Path(out_path).write_bytes(r.content)
        return True
    return False


def _img_siliconflow(prompt: str, out_path: str, seed: int) -> bool:
    key = os.getenv("SILICONFLOW_API_KEY")
    if not key:
        return False
    url = "https://api.siliconflow.cn/v1/images/generations"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": "black-forest-labs/FLUX.1-schnell",
        "prompt": prompt,
        "image_size": "1280x720",
        "seed": seed
    }
    r = requests.post(url, headers=headers, json=payload, timeout=45)
    if r.status_code == 200:
        img_url = r.json()["images"][0]["url"]
        Path(out_path).write_bytes(requests.get(img_url, timeout=30).content)
        return True
    return False


def _img_pollinations(prompt: str, out_path: str, seed: int) -> bool:
    encoded = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&model=flux&seed={seed}&nologo=true"
    r = requests.get(url, timeout=60)
    if r.status_code == 200 and len(r.content) > 5000:
        Path(out_path).write_bytes(r.content)
        return True
    return False


def generate_image_with_fallback(prompt: str, out_path: str, seed: int = 42) -> str:
    providers = [
        ("cloudflare", _img_cloudflare),
        ("together", _img_together),
        ("huggingface", _img_huggingface),
        ("siliconflow", _img_siliconflow),
        ("pollinations", _img_pollinations),
    ]
    for name, fn in providers:
        try:
            print(f"[IMG] Trying {name}...")
            if fn(prompt, out_path, seed):
                print(f"[IMG] Success via {name}")
                return name
        except Exception as e:
            print(f"[IMG] {name} failed: {e}")
    raise RuntimeError("Saare image providers fail ho gaye!")


# ------------------------------------------------------------------
# 3. MULTI-PROVIDER IMAGE-TO-VIDEO (Hybrid: AI Motion + FFmpeg Backup)
# ------------------------------------------------------------------
def _vid_fal(img_path: str, motion_prompt: str, out_path: str) -> bool:
    key = os.getenv("FAL_KEY")
    if not key:
        return False
    # Fal.ai queue endpoint (Kling / LTX / Hailuo)
    try:
        import fal_client
        url = fal_client.upload_file(img_path)
        res = fal_client.subscribe(
            "fal-ai/kling-video/v1/standard/image-to-video",
            arguments={"prompt": motion_prompt, "image_url": url, "duration": "5"}
        )
        video_url = res["video"]["url"]
        Path(out_path).write_bytes(requests.get(video_url, timeout=60).content)
        return True
    except Exception:
        return False


def _vid_hf_space(img_path: str, motion_prompt: str, out_path: str) -> bool:
    # Free Hugging Face Gradio Space (e.g. LTX-Video / Wan)
    hf_space = os.getenv("HF_VIDEO_SPACE")  # e.g. "Lightricks/ltx-video-distilled"
    if not hf_space:
        return False
    try:
        from gradio_client import Client, handle_file
        client = Client(hf_space, hf_token=os.getenv("HF_TOKEN"))
        result = client.predict(handle_file(img_path), motion_prompt, api_name="/predict")
        if result and os.path.exists(result):
            Path(out_path).write_bytes(Path(result).read_bytes())
            return True
    except Exception:
        return False


def _vid_ffmpeg_cinematic(img_path: str, out_path: str, duration: float = 8.0, effect: str = "zoom_in") -> bool:
    fps = 24
    frames = int(duration * fps)
    if effect == "zoom_in":
        zp = f"zoompan=z='min(zoom+0.0008,1.18)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps}"
    elif effect == "pan_left":
        zp = f"zoompan=z='1.12':d={frames}:x='if(lte(on,1),(iw-iw/zoom),max(0,x-0.6))':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps}"
    else:
        zp = f"zoompan=z='1.15-0.0005*on':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps}"

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"{zp},eq=contrast=1.08:brightness=-0.04:saturation=0.92,vignette=PI/4",
        "-c:v", "libx264", "-t", str(duration), "-pix_fmt", "yuv420p",
        out_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0


def generate_video_clip(img_path: str, motion_prompt: str, out_path: str, duration: float = 8.0, is_key_scene: bool = False) -> str:
    # Sirf Hook / Climax scenes (is_key_scene=True) ke liye AI motion use karein taaki daily limit bache rahe
    if is_key_scene:
        for name, fn in [("fal", _vid_fal), ("hf_space", _vid_hf_space)]:
            try:
                print(f"[VID] Trying AI Motion: {name}...")
                if fn(img_path, motion_prompt, out_path):
                    print(f"[VID] AI Motion Success via {name}")
                    return name
            except Exception as e:
                print(f"[VID] {name} failed: {e}")

    # Fallback: Unlimited FFmpeg Cinematic Motion + Dark Vignette
    effect = "zoom_in" if "zoom" in motion_prompt.lower() else "pan_left"
    if _vid_ffmpeg_cinematic(img_path, out_path, duration=duration, effect=effect):
        return "ffmpeg_cinematic"
    raise RuntimeError("Video clip generation fail ho gaya!")
