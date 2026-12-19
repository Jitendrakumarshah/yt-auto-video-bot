
import os
import base64
import urllib.parse
import subprocess
import requests
from pathlib import Path

def build_consistent_prompt(scene_prompt: str, style_lock: str, character_bible: dict, active_chars: list) -> str:
    """Combines scene action, active character descriptions, and locked visual style for consistency."""
    char_parts = []
    if isinstance(character_bible, dict) and isinstance(active_chars, list):
        for key in active_chars:
            desc = character_bible.get(key)
            if desc:
                char_parts.append(f"{key}: {desc}")

    parts = [scene_prompt.strip()]
    if char_parts:
        parts.append("Characters: " + "; ".join(char_parts))
    if style_lock:
        parts.append(style_lock.strip())

    return ", ".join(p for p in parts if p)

def _get_dims(format_type: str = "long"):
    return (720, 1280) if format_type == "short" else (1280, 720)

def _img_cloudflare(prompt: str, out_path: str, seed: int, width: int, height: int) -> bool:
    acct, token = os.getenv("CF_ACCOUNT_ID"), os.getenv("CF_API_TOKEN")
    if not acct or not token:
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"prompt": prompt, "seed": seed, "num_steps": 6},
        timeout=45
    )
    if r.status_code == 200 and "image" in r.json().get("result", {}):
        Path(out_path).write_bytes(base64.b64decode(r.json()["result"]["image"]))
        return True
    return False

def _img_huggingface(prompt: str, out_path: str, seed: int, width: int, height: int) -> bool:
    token = os.getenv("HF_TOKEN")
    if not token:
        return False
    url = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": prompt, "parameters": {"seed": seed, "width": width, "height": height}},
        timeout=60
    )
    if r.status_code == 200 and "image" in r.headers.get("content-type", ""):
        Path(out_path).write_bytes(r.content)
        return True
    return False

def _img_pollinations(prompt: str, out_path: str, seed: int, width: int, height: int) -> bool:
    encoded = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&model=flux&seed={seed}&nologo=true"
    r = requests.get(url, timeout=60)
    if r.status_code == 200 and len(r.content) > 5000:
        Path(out_path).write_bytes(r.content)
        return True
    return False

def generate_image_with_fallback(prompt: str, out_path: str, seed: int = 42, format_type: str = "long") -> str:
    w, h = _get_dims(format_type)
    for name, fn in [
        ("cloudflare", _img_cloudflare),
        ("huggingface", _img_huggingface),
        ("pollinations", _img_pollinations),
    ]:
        try:
            if fn(prompt, out_path, seed, w, h):
                print(f"[IMG:{format_type}] Success via {name}")
                return name
        except Exception as e:
            print(f"[IMG:{format_type}] {name} failed: {e}")
    raise RuntimeError("Saare image providers fail ho gaye!")

def _vid_ffmpeg_cinematic(img_path: str, out_path: str, duration: float, effect: str, width: int, height: int) -> bool:
    fps = 24
    frames = int(duration * fps)
    if effect == "zoom_in":
        zp = f"zoompan=z='min(zoom+0.001,1.18)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps}"
    else:
        zp = f"zoompan=z='1.15-0.0005*on':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps}"

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},{zp},eq=contrast=1.08:brightness=-0.04:saturation=0.92,vignette=PI/4",
        "-c:v", "libx264", "-t", str(duration), "-pix_fmt", "yuv420p",
        out_path
    ]
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

def generate_video_clip(img_path: str, motion_prompt: str, out_path: str, duration: float = 8.0, format_type: str = "long", is_key_scene: bool = False) -> str:
    w, h = _get_dims(format_type)
    effect = "zoom_in" if "zoom" in motion_prompt.lower() else "zoom_out"
    if _vid_ffmpeg_cinematic(img_path, out_path, duration, effect, w, h):
        return f"ffmpeg_{format_type}"
    raise RuntimeError("Video clip generation fail ho gaya!")
