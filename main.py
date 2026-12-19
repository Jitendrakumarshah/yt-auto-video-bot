import os
import re
import json
import time
import subprocess
import requests
from core.script_gen import generate_script
from core.video_maker import build_video
from publishers.youtube_uploader import upload_video

# Optional analyzer import (agar core/analyzer.py add ki hai toh auto-use hoga)
try:
    from core.analyzer import generate_story_blueprint
except ImportError:
    generate_story_blueprint = None

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ADMIN_ID = str(os.environ["ADMIN_CHAT_ID"])
GH_TOKEN = os.environ["GITHUB_TOKEN"]
GH_REPO = os.environ["GITHUB_REPOSITORY"]
PAYLOAD = json.loads(os.environ.get("EVENT_PAYLOAD", "{}"))

TG_API = f"https://api.telegram.org/bot{BOT_TOKEN}"
GH_HEADERS = {"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github+json"}


def tg_post(method, data=None, files=None):
    for attempt in range(3):
        try:
            return requests.post(f"{TG_API}/{method}", data=data, files=files, timeout=30).json()
        except requests.exceptions.RequestException:
            if attempt == 2:
                raise
            time.sleep(2)


def is_duplicate_update(update_id) -> bool:
    if not update_id:
        return False
    tag = f"lock-{update_id}"
    check = requests.get(f"https://api.github.com/repos/{GH_REPO}/git/ref/tags/{tag}", headers=GH_HEADERS)
    if check.status_code == 200:
        return True
    sha_res = requests.get(f"https://api.github.com/repos/{GH_REPO}/git/ref/heads/main", headers=GH_HEADERS).json()
    sha = sha_res.get("object", {}).get("sha")
    if sha:
        requests.post(
            f"https://api.github.com/repos/{GH_REPO}/git/refs",
            headers=GH_HEADERS,
            json={"ref": f"refs/tags/{tag}", "sha": sha}
        )
    return False


def parse_topic_and_minutes(raw_text: str, fmt: str):
    default_min = 0.8 if fmt == "short" else 6.0  # Long default 6 min (5-7 min range)
    if "|" not in raw_text:
        return raw_text.strip(), default_min
    topic, dur_str = raw_text.split("|", 1)
    dur_str = dur_str.lower().strip()
    num_match = re.search(r"(\d+(\.\d+)?)", dur_str)
    if not num_match:
        return topic.strip(), default_min
    val = float(num_match.group(1))
    if "sec" in dur_str:
        return topic.strip(), max(0.3, val / 60.0)
    return topic.strip(), max(0.5, val)


def make_telegram_preview(video_path: str) -> str:
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if size_mb <= 45:
        return video_path
    preview_path = video_path.replace(".mp4", "_preview.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", "scale=-2:480", "-c:v", "libx264", "-crf", "30", "-preset", "fast",
        "-c:a", "aac", "-b:a", "64k", preview_path
    ], check=True)
    return preview_path


def save_to_github_release(tag: str, video_path: str, meta: dict):
    rel = requests.post(
        f"https://api.github.com/repos/{GH_REPO}/releases",
        headers=GH_HEADERS,
        json={"tag_name": tag, "name": tag, "draft": True}
    ).json()
    upload_url = rel["upload_url"].split("{")[0]
    with open(video_path, "rb") as f:
        requests.post(f"{upload_url}?name=video.mp4", headers={**GH_HEADERS, "Content-Type": "video/mp4"}, data=f)
    requests.post(f"{upload_url}?name=meta.json", headers={**GH_HEADERS, "Content-Type": "application/json"}, data=json.dumps(meta))
    return rel["id"]


def download_from_release(release_id: str, work_dir: str):
    os.makedirs(work_dir, exist_ok=True)
    rel = requests.get(f"https://api.github.com/repos/{GH_REPO}/releases/{release_id}", headers=GH_HEADERS).json()
    video_path = os.path.join(work_dir, "approved.mp4")
    meta = {}
    for asset in rel.get("assets", []):
        dl = requests.get(asset["url"], headers={**GH_HEADERS, "Accept": "application/octet-stream"})
        if asset["name"] == "video.mp4":
            with open(video_path, "wb") as f:
                f.write(dl.content)
        elif asset["name"] == "meta.json":
            meta = json.loads(dl.content.decode())
    return video_path, meta


def start_video_pipeline(chat_id, cat: str, fmt: str, raw_topic: str):
    topic, target_min = parse_topic_and_minutes(raw_topic, fmt)
    blueprint = None

    # Agar user ne topic mein "auto" likha hai toh YouTube Analyze karke topic le
    if topic.lower() in ("auto", "trending", "") and generate_story_blueprint:
        tg_post("sendMessage", {
            "chat_id": chat_id,
            "text": f"🔍 YouTube trending {cat.upper()} videos analyze ho rahe hain..."
        })
        blueprint = generate_story_blueprint()
        topic = f"{blueprint.get('seo_title', 'Haunted Village')} - {blueprint.get('story_concept', '')}"

    tg_post("sendMessage", {
        "chat_id": chat_id,
        "text": f"⏳ Video generation shuru!\nTopic: {topic[:120]}\nChannel: {cat.upper()} | Format: {fmt.upper()} (~{target_min:.1f} min)\n\nRender hone par preview yahan aayega..."
    })

    script_data = generate_script(topic, cat, fmt, target_min)

    # Agar analyzer se SEO metadata mila ho toh override/merge karein
    if blueprint:
        script_data.setdefault("yt_title", blueprint.get("seo_title", topic))
        script_data.setdefault("yt_description", blueprint.get("description", ""))
        if blueprint.get("keywords"):
            script_data["yt_tags"] = list(set(script_data.get("yt_tags", []) + blueprint["keywords"]))

    full_video_path = build_video(script_data, cat, fmt, "/tmp/build")
    rel_id = save_to_github_release(f"draft-{int(time.time())}", full_video_path, script_data)
    preview_path = make_telegram_preview(full_video_path)

    review_kb = {"inline_keyboard": [[
        {"text": "✅ Approve & Publish", "callback_data": f"approve:{cat}:{rel_id}"},
        {"text": "❌ Reject", "callback_data": f"reject:{rel_id}"}
    ]]}
    with open(preview_path, "rb") as vf:
        tg_post(
            "sendVideo",
            data={
                "chat_id": chat_id,
                "caption": f"🎬 Review Ready ({cat.upper()} | {fmt.upper()})\nTitle: {script_data['yt_title']}",
                "reply_markup": json.dumps(review_kb)
            },
            files={"video": vf}
        )


def handle_analyze(chat_id):
    if not generate_story_blueprint:
        tg_post("sendMessage", {
            "chat_id": chat_id,
            "text": "⚠️ core/analyzer.py file abhi add nahi hai. Pehle use upload karein."
        })
        return
    tg_post("sendMessage", {"chat_id": chat_id, "text": "🔍 Trending Hindi Horror videos analyze ho rahe hain..."})
    bp = generate_story_blueprint()
    msg_text = (
        f"📊 *YouTube Analysis Report*\n\n"
        f"🔥 *Title:* {bp.get('seo_title')}\n"
        f"📝 *Story:* {bp.get('story_concept')}\n"
        f"🖼 *Thumb Text:* {bp.get('thumbnail_text')}\n"
        f"🏷 *Keywords:* {', '.join(bp.get('keywords', []))}\n\n"
        f"Neeche button dabayein is topic par video banane ke liye:"
    )
    kb = {"inline_keyboard": [[
        {"text": "📱 Auto Short (9:16)", "callback_data": "auto:horror:short"},
        {"text": "🎬 Auto Long 6m (16:9)", "callback_data": "auto:horror:long"}
    ]]}
    tg_post("sendMessage", {
        "chat_id": chat_id,
        "text": msg_text,
        "parse_mode": "Markdown",
        "reply_markup": json.dumps(kb)
    })


def main():
    update_id = PAYLOAD.get("update_id")
    if is_duplicate_update(update_id):
        print(f"Skipping duplicate update_id: {update_id}")
        return

    if "callback_query" in PAYLOAD:
        cq = PAYLOAD["callback_query"]
        if str(cq["from"]["id"]) != ADMIN_ID:
            return
        chat_id = cq["message"]["chat"]["id"]
        msg_id = cq["message"]["message_id"]
        data = cq["data"]
        tg_post("answerCallbackQuery", {"callback_query_id": cq["id"]})

        if data.startswith("cat:"):
            cat = data.split(":")[1]
            kb = {"inline_keyboard": [
                [
                    {"text": "📱 Short (9:16)", "callback_data": f"fmt:{cat}:short"},
                    {"text": "🎬 Long (16:9)", "callback_data": f"fmt:{cat}:long"}
                ],
                [
                    {"text": "🤖 Auto Analyze & Create (Long)", "callback_data": f"auto:{cat}:long"},
                    {"text": "🤖 Auto Analyze (Short)", "callback_data": f"auto:{cat}:short"}
                ]
            ]}
            tg_post("editMessageText", {
                "chat_id": chat_id,
                "message_id": msg_id,
                "text": f"Channel: {cat.upper()}\nFormat chunein:",
                "reply_markup": json.dumps(kb)
            })

        elif data.startswith("auto:"):
            _, cat, fmt = data.split(":")
            default_dur = "50 sec" if fmt == "short" else "6 min"
            start_video_pipeline(chat_id, cat, fmt, f"auto | {default_dur}")

        elif data.startswith("fmt:"):
            _, cat, fmt = data.split(":")
            example = "Purani Haveli | 45 sec" if fmt == "short" else "Purani Haveli | 6 min"
            tg_post("sendMessage", {
                "chat_id": chat_id,
                "text": f"MODE|{cat}|{fmt}\nAb is message par Reply karke Topic likhein:\nExample: {example}\n\n(Auto trending topic ke liye sirf 'auto' likh dein)",
                "reply_markup": json.dumps({"force_reply": True})
            })

        elif data.startswith("approve:"):
            _, cat, rel_id = data.split(":")
            tg_post("editMessageCaption", {
                "chat_id": chat_id,
                "message_id": msg_id,
                "caption": "⏳ Full HD video YouTube par upload ho raha hai..."
            })
            vid_path, meta = download_from_release(rel_id, "/tmp/upload")
            yt_url = upload_video(vid_path, meta, cat)
            requests.delete(f"https://api.github.com/repos/{GH_REPO}/releases/{rel_id}", headers=GH_HEADERS)
            tg_post("editMessageCaption", {
                "chat_id": chat_id,
                "message_id": msg_id,
                "caption": f"✅ Published on {cat.upper()} Channel!\n🔗 {yt_url}"
            })

        elif data.startswith("reject:"):
            rel_id = data.split(":")[1]
            requests.delete(f"https://api.github.com/repos/{GH_REPO}/releases/{rel_id}", headers=GH_HEADERS)
            tg_post("editMessageCaption", {
                "chat_id": chat_id,
                "message_id": msg_id,
                "caption": "❌ Video reject aur delete kar diya gaya."
            })
        return

    if "message" in PAYLOAD:
        msg = PAYLOAD["message"]
        if str(msg["from"]["id"]) != ADMIN_ID:
            return
        chat_id = msg["chat"]["id"]
        text = msg.get("text", "").strip()

        if text in ("/start", "/create"):
            kb = {"inline_keyboard": [
                [
                    {"text": "👻 Horror Channel", "callback_data": "cat:horror"},
                    {"text": "🧸 Kids Channel", "callback_data": "cat:kids"}
                ],
                [
                    {"text": "📊 Analyze Trending Horror", "callback_data": "cmd:analyze"}
                ]
            ]}
            tg_post("sendMessage", {
                "chat_id": chat_id,
                "text": "Kaunse channel ke liye video banana hai?",
                "reply_markup": json.dumps(kb)
            })
            return

        if text == "/analyze":
            handle_analyze(chat_id)
            return

        direct_match = re.match(r"^(horror|kids)\s+(short|long)\s*:\s*(.+)$", text, re.IGNORECASE)
        if direct_match:
            cat = direct_match.group(1).lower()
            fmt = direct_match.group(2).lower()
            raw_topic = direct_match.group(3).strip()
            start_video_pipeline(chat_id, cat, fmt, raw_topic)
            return

        reply_text = msg.get("reply_to_message", {}).get("text", "").strip()
        if "MODE|" in reply_text:
            header = [line for line in reply_text.splitlines() if line.startswith("MODE|")][0]
            _, cat, fmt = header.split("|")
            start_video_pipeline(chat_id, cat.strip(), fmt.strip(), text)
            return

        tg_post("sendMessage", {
            "chat_id": chat_id,
            "text": "Commands:\n• /create — Buttons se video banayein\n• /analyze — Trending horror topic analyze karein\n• horror long: auto | 6 min\n• horror short: Purani Haveli | 45 sec"
        })


if __name__ == "__main__":
    main()
