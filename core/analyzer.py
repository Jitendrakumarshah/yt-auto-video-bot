import os
import json
import requests
from googleapiclient.discovery import build
import google.generativeai as genai

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY") or os.getenv("GEMINI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def fetch_trending_horror_videos(query: str = "Hindi horror stories animation", max_results: int = 8) -> list:
    """YouTube Data API v3 se recent popular horror videos fetch karta hai."""
    if not YOUTUBE_API_KEY:
        print("[ANALYZER] YOUTUBE_API_KEY missing, skipping API fetch.")
        return []

    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    search_resp = youtube.search().list(
        q=query,
        part="snippet",
        type="video",
        order="viewCount",
        maxResults=max_results,
        relevanceLanguage="hi",
        videoDuration="medium"  # 4-20 min long videos
    ).execute()

    video_ids = [item["id"]["videoId"] for item in search_resp.get("items", [])]
    if not video_ids:
        return []

    stats_resp = youtube.videos().list(
        part="snippet,statistics",
        id=",".join(video_ids)
    ).execute()

    results = []
    for v in stats_resp.get("items", []):
        snip = v.get("snippet", {})
        stats = v.get("statistics", {})
        results.append({
            "title": snip.get("title", ""),
            "channel": snip.get("channelTitle", ""),
            "views": int(stats.get("viewCount", 0)),
            "tags": snip.get("tags", [])[:10],
            "thumbnail_url": snip.get("thumbnails", {}).get("high", {}).get("url", ""),
        })

    results.sort(key=lambda x: x["views"], reverse=True)
    return results


def generate_story_blueprint(topic_hint: str = "") -> dict:
    """Competitor videos ko analyze karke naya SEO Title, Keywords, Thumbnail Prompt aur Story Idea banata hai."""
    videos = fetch_trending_horror_videos()
    comp_summary = "\n".join(
        [f"- Title: {v['title']} | Views: {v['views']} | Tags: {', '.join(v['tags'])}" for v in videos[:6]]
    ) or "Popular Hindi village horror themes: Acheri, Chudail, haunted well, night jungle, tantrik."

    prompt = f"""
You are a YouTube Hindi Horror Story Strategist.
Analyze these top performing Hindi horror videos:
{comp_summary}

User topic hint (optional): {topic_hint or "Choose a fresh creepy Indian village horror plot"}

Return ONLY valid JSON (no markdown fences) with these exact keys:
{{
  "seo_title": "Catchy Hindi/Hinglish title under 70 chars",
  "story_concept": "3-4 line suspenseful village horror plot suitable for a 5-7 minute video",
  "keywords": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "thumbnail_text": "2-3 bold Hindi words for thumbnail",
  "thumbnail_prompt": "Dark 2D Indian horror animation thumbnail prompt in English, dramatic lighting, glowing red eyes, eerie fog, no text",
  "description": "YouTube SEO description in Hindi/Hinglish with hashtags"
}}
"""
    model = genai.GenerativeModel("gemini-3.5-flash-lite")
    resp = model.generate_content(prompt)
    raw = resp.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


if __name__ == "__main__":
    blueprint = generate_story_blueprint()
    print(json.dumps(blueprint, ensure_ascii=False, indent=2))
