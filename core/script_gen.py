import os
import json
import time
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def generate_script(topic: str, category: str, fmt: str, target_minutes: float) -> dict:
    scene_count = max(5, int((target_minutes * 60) / 10))
    aspect = "vertical 9:16" if fmt == "short" else "horizontal 16:9"

    if category == "horror":
        style_guide = (
            "Tone: Spine-chilling, suspenseful Hindi horror storytelling with eerie pacing and a terrifying climax. "
            f"Visual style: Photorealistic dark cinema horror photography, hyper-detailed, cold blue-grey moonlight, eerie mist, dramatic shadows, shallow depth of field, 8k film grain, {aspect}, NO text or watermark in image. "
            "For each scene, assign 'mood' from ['suspense', 'chase', 'jumpscare', 'sad'] and 'scene_type' as 'jumpscare' for 1-2 peak terrifying scenes (especially the climax) and 'normal' for others."
        )
    else:
        style_guide = (
            "Tone: Fun, moral-based, energetic Hindi story for children. "
            f"Visual style: 3D Pixar-style colorful animated illustration, cute expressive characters, warm cinematic lighting, {aspect}, NO text or watermark in image. "
            "For each scene, assign 'mood' from ['happy', 'adventure', 'suspense', 'emotional'] and 'scene_type' as 'normal'."
        )

    prompt = f"""
    Create a YouTube {fmt} video script in natural conversational Hindi (Devanagari script) on the topic: "{topic}".
    Target duration: approximately {target_minutes} minutes.
    {style_guide}
    Generate exact {scene_count} scenes so the narration matches {target_minutes} minutes.
    Each scene narration should be 2-3 sentences (~9-11 seconds when spoken).
    Return ONLY valid JSON with this exact schema:
    {{
      "yt_title": "Catchy YouTube Title with emojis",
      "yt_description": "Engaging SEO description with hashtags",
      "yt_tags": ["tag1", "tag2", "tag3", "hindi story"],
      "scenes": [
        {{
          "scene_type": "normal",
          "mood": "suspense",
          "narration": "Voiceover text for this scene in Hindi",
          "subtitle": "Short punchy 1-2 line caption for screen",
          "image_prompt": "Detailed English prompt for scene matching the exact story action and visual style, no text in image"
        }}
      ]
    }}
    """

    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
    ]

    response = None
    last_err = None
    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"}
                )
                break
            except Exception as e:
                last_err = e
                time.sleep(4 * (attempt + 1))
        if response is not None:
            break

    if response is None:
        raise last_err

    raw_text = response.text.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()

    return json.loads(raw_text)
