import os
import json
import time
import random
import requests
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _call_groq_fallback(prompt: str) -> str:
    """Agar Gemini ke sabhi models fail ho jayein toh Groq se JSON script banayega."""
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("Gemini failed and GROQ_API_KEY is not set.")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": "You return ONLY valid JSON matching the user's schema."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.7,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def generate_script(topic: str, category: str, fmt: str, target_minutes: float) -> dict:
    scene_count = max(5, int((target_minutes * 60) / 10))
    aspect = "vertical 9:16" if fmt == "short" else "horizontal 16:9"
    seed = random.randint(10000, 99999)

    if category == "horror":
        style_lock = (
            f"Photorealistic dark cinema horror photography, hyper-detailed, cold blue-grey moonlight, "
            f"eerie mist, dramatic shadows, shallow depth of field, 8k film grain, {aspect}, NO text or watermark in image"
        )
        style_guide = (
            "Tone: Spine-chilling, suspenseful Hindi horror storytelling with eerie pacing and a terrifying climax. "
            f"Visual style: {style_lock}. "
            "For each scene, assign 'mood' from ['suspense', 'chase', 'jumpscare', 'sad'], "
            "'scene_type' as 'jumpscare' for 1-2 peak terrifying scenes (especially the climax) and 'normal' for others, "
            "and mark 'is_key_scene' as true for ONLY 2-3 peak hook/reveal/climax scenes."
        )
    else:
        style_lock = (
            f"3D Pixar-style colorful animated illustration, cute expressive characters, "
            f"warm cinematic lighting, {aspect}, NO text or watermark in image"
        )
        style_guide = (
            "Tone: Fun, moral-based, energetic Hindi story for children. "
            f"Visual style: {style_lock}. "
            "For each scene, assign 'mood' from ['happy', 'adventure', 'suspense', 'emotional'], "
            "'scene_type' as 'normal', and 'is_key_scene' as false."
        )

    prompt = f"""
Create a YouTube {fmt} video script in natural conversational Hindi (Devanagari script) on the topic: "{topic}".
Target duration: approximately {target_minutes} minutes.
{style_guide}
Generate exact {scene_count} scenes so the narration matches {target_minutes} minutes.
Each scene narration should be 2-3 sentences (~9-11 seconds when spoken).

CRITICAL FOR CONSISTENCY:
- Define 1-3 recurring characters in "character_bible" with exact fixed English appearance (age, clothes color, hair, features).
- In every scene's "characters" array, list which character keys appear in that scene.

Return ONLY valid JSON with this exact schema:
{{
  "seed": {seed},
  "style_lock": "{style_lock}",
  "character_bible": {{
    "main_hero": "exact fixed appearance in English (age, clothing, hair, build)",
    "second_char": "exact fixed appearance in English (or ghost/villain appearance for horror)"
  }},
  "yt_title": "Catchy YouTube Title with emojis",
  "yt_description": "Engaging SEO description with hashtags",
  "yt_tags": ["tag1", "tag2", "tag3", "hindi story"],
  "scenes": [
    {{
      "scene_type": "normal",
      "is_key_scene": false,
      "mood": "suspense",
      "characters": ["main_hero"],
      "narration": "Voiceover text for this scene in Hindi",
      "subtitle": "Short punchy 1-2 line caption for screen",
      "image_prompt": "Detailed English prompt for scene matching the exact story action, no text in image",
      "motion_prompt": "slow zoom in, eerie mist drifting"
    }}
  ]
}}
"""

    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
    ]

    raw_text = None
    last_err = None
    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                raw_text = response.text.strip()
                break
            except Exception as e:
                last_err = e
                time.sleep(4 * (attempt + 1))
        if raw_text is not None:
            break

    # Final backup: Groq API (agar Gemini limit hit ho jaye)
    if raw_text is None:
        try:
            print("[SCRIPT] Gemini failed, trying Groq fallback...")
            raw_text = _call_groq_fallback(prompt).strip()
        except Exception as e:
            raise last_err or e

    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()

    data = json.loads(raw_text)
    data.setdefault("seed", seed)
    data.setdefault("style_lock", style_lock)
    data.setdefault("character_bible", {})
    return data
