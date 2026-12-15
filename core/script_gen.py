import os
import json
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def generate_script(topic: str, category: str, fmt: str, target_minutes: float) -> dict:
    scene_count = max(5, int((target_minutes * 60) / 11))
    aspect = "vertical 9:16" if fmt == "short" else "horizontal 16:9"

    if category == "horror":
        style_guide = (
            "Tone: Spine-chilling, suspenseful Hindi storytelling with dramatic pauses. "
            f"Visual style: 2D dark gothic horror illustration, eerie shadows, moody fog, horror comic art, {aspect}."
        )
    else:
        style_guide = (
            "Tone: Fun, moral-based, energetic Hindi story for children. "
            f"Visual style: 2D colorful cartoon vector illustration, cute expressive characters, bright cheerful lighting, {aspect}."
        )

    prompt = f"""
    Create a YouTube {fmt} video script in natural conversational Hindi (Devanagari script) on the topic: "{topic}".
    Target duration: approximately {target_minutes} minutes.
    {style_guide}
    Generate exact {scene_count} scenes so the narration matches {target_minutes} minutes.
    Each scene narration should be 2-3 sentences (~10-12 seconds when spoken).
    Return ONLY valid JSON with this exact schema:
    {{
      "yt_title": "Catchy YouTube Title with emojis",
      "yt_description": "Engaging SEO description with hashtags",
      "yt_tags": ["tag1", "tag2", "tag3", "hindi story"],
      "scenes": [
        {{
          "narration": "Voiceover text for this scene in Hindi",
          "subtitle": "Short punchy 1-2 line caption for screen",
          "image_prompt": "Detailed English prompt for 2D illustration matching the visual style, no text in image"
        }}
      ]
    }}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    return json.loads(response.text)
