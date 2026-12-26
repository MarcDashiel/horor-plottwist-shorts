"""TikTok Inbox/Drafts Uploader with SHA-256 Hex PKCE (Refresh Token ONLY on HTTP 401)."""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import secrets
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
CREDS_PATH = ROOT / "secrets" / "tiktok_credentials.json"
REDIRECT_URI = "http://127.0.0.1:8765/callback"


def _load_creds() -> dict[str, Any]:
    if not CREDS_PATH.exists():
        raise FileNotFoundError(f"Missing {CREDS_PATH}")
    return json.loads(CREDS_PATH.read_text(encoding="utf-8"))


def _save_creds(data: dict[str, Any]) -> None:
    CREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CREDS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def authenticate_tiktok() -> None:
    creds = _load_creds()
    client_key = creds["client_key"]
    client_secret = creds["client_secret"]

    code_verifier = secrets.token_urlsafe(48)
    code_challenge = hashlib.sha256(code_verifier.encode("ascii")).hexdigest()
    state = secrets.token_hex(12)

    auth_url = (
        "https://www.tiktok.com/v2/auth/authorize/?"
        + urllib.parse.urlencode(
            {
                "client_key": client_key,
                "scope": "user.info.basic,video.upload",
                "response_type": "code",
                "redirect_uri": REDIRECT_URI,
                "state": state,
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
            }
        )
    )

    auth_code_holder: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                auth_code_holder["code"] = qs["code"][0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"TikTok authorization complete. You can close this tab.")

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 8765), Handler)
    print(f"Opening TikTok OAuth URL: {auth_url}")
    webbrowser.open(auth_url)
    server.handle_request()

    code = auth_code_holder.get("code")
    if not code:
        raise RuntimeError("No TikTok authorization code received.")

    resp = requests.post(
        "https://open.tiktokapis.com/v2/oauth/token/",
        data={
            "client_key": client_key,
            "client_secret": client_secret,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": REDIRECT_URI,
            "code_verifier": code_verifier,
        },
        timeout=30,
    )
    resp.raise_for_status()
    tok = resp.json()
    creds.update(
        {
            "access_token": tok["access_token"],
            "refresh_token": tok["refresh_token"],
            "open_id": tok.get("open_id", ""),
        }
    )
    _save_creds(creds)
    print(f"TikTok credentials saved to {CREDS_PATH}")


def _refresh_token_on_401(creds: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(
        "https://open.tiktokapis.com/v2/oauth/token/",
        data={
            "client_key": creds["client_key"],
            "client_secret": creds["client_secret"],
            "grant_type": "refresh_token",
            "refresh_token": creds["refresh_token"],
        },
        timeout=30,
    )
    resp.raise_for_status()
    tok = resp.json()
    creds["access_token"] = tok["access_token"]
    if tok.get("refresh_token"):
        creds["refresh_token"] = tok["refresh_token"]
    _save_creds(creds)
    return creds


def upload_tiktok_draft(video_path: Path) -> str:
    """Upload MP4 to TikTok Inbox/Drafts (works in Sandbox without public audit)."""
    creds = _load_creds()
    size = video_path.stat().st_size

    def _init_upload(token: str) -> requests.Response:
        return requests.post(
            "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": size,
                    "chunk_size": size,
                    "total_chunk_count": 1,
                }
            },
            timeout=30,
        )

    resp = _init_upload(creds["access_token"])
    if resp.status_code == 401:
        creds = _refresh_token_on_401(creds)
        resp = _init_upload(creds["access_token"])
    resp.raise_for_status()

    data = resp.json().get("data", {})
    upload_url = data["upload_url"]
    publish_id = data.get("publish_id", "")

    with video_path.open("rb") as fh:
        put_resp = requests.put(
            upload_url,
            data=fh,
            headers={
                "Content-Type": "video/mp4",
                "Content-Range": f"bytes 0-{size - 1}/{size}",
            },
            timeout=120,
        )
        put_resp.raise_for_status()

    return str(publish_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth-tiktok", action="store_true")
    args = parser.parse_args()
    if args.auth_tiktok:
        authenticate_tiktok()
