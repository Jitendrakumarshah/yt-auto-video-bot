import os
import json
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

def upload_video(video_path: str, meta: dict, category: str) -> str:
    token_env = "YT_TOKEN_HORROR" if category == "horror" else "YT_TOKEN_KIDS"
    token_info = json.loads(os.environ[token_env])

    creds = Credentials.from_authorized_user_info(token_info)
    youtube = build("youtube", "v3", credentials=creds)

    is_kids = True if category == "kids" else False

    body = {
        "snippet": {
            "title": meta["yt_title"][:100],
            "description": meta["yt_description"],
            "tags": meta.get("yt_tags", []),
            "categoryId": "24"
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": is_kids
        }
    }

    media = MediaFileUpload(video_path, chunksize=1024*1024*5, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return f"https://youtu.be/{response['id']}"
