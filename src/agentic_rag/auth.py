"""User accounts via Supabase Auth (free tier), called over its REST API with httpx.

Supabase stores the accounts and passwords; this app never sees a password hash. After login
the API keeps Supabase's access and refresh tokens in HttpOnly cookies (see api.py).

Endpoints used (Supabase Auth / GoTrue):
  POST /auth/v1/signup                         register
  POST /auth/v1/token?grant_type=password      log in
  POST /auth/v1/token?grant_type=refresh_token refresh an expired session
  GET  /auth/v1/user                           check an access token
  POST /auth/v1/logout                         revoke the session
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass

import httpx

from .log import get_logger

log = get_logger("auth")

SETUP_HELP = (
    "Login is not configured. Create a free project at https://supabase.com, then add "
    "SUPABASE_URL and SUPABASE_ANON_KEY (Project Settings → API) to .env and restart."
)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8
# User ids become folder names, so only allow safe characters (Supabase uses UUIDs).
SAFE_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")


class AuthError(Exception):
    """An auth failure with a message that is safe to show to the user."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class User:
    id: str
    email: str


@dataclass(frozen=True)
class Session:
    access_token: str
    refresh_token: str
    expires_in: int
    user: User


def validate_credentials(email: str, password: str) -> tuple[str, str]:
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    return email, password


def _user(data: dict) -> User:
    uid = str(data.get("id") or "")
    if not SAFE_ID.match(uid):
        raise AuthError("Unexpected user id from the auth service.", 502)
    return User(id=uid, email=str(data.get("email") or ""))


def _session(data: dict) -> Session:
    return Session(
        access_token=data["access_token"],
        refresh_token=data.get("refresh_token", ""),
        expires_in=int(data.get("expires_in") or 3600),
        user=_user(data.get("user") or {}),
    )


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200] or f"HTTP {resp.status_code}"
    if isinstance(body, dict):
        for key in ("msg", "error_description", "message", "error"):
            if isinstance(body.get(key), str) and body[key]:
                return body[key]
    return f"HTTP {resp.status_code}"


class SupabaseAuth:
    """Thin client for Supabase Auth. `http` is injectable for tests."""

    def __init__(
        self,
        url: str,
        key: str,
        http: httpx.Client | None = None,
        timeout: float = 15,
        cache_seconds: int = 60,
    ):
        if not url or not key:
            raise AuthError(SETUP_HELP, 503)
        self.base = url.rstrip("/") + "/auth/v1"
        self.key = key
        self.http = http or httpx.Client(timeout=timeout)
        self.cache_seconds = cache_seconds
        self._cache: dict[str, tuple[float, User]] = {}
        self._lock = threading.Lock()

    # -- HTTP ---------------------------------------------------------------------------------
    def _post(self, path: str, json: dict | None = None, token: str | None = None):
        headers = {"apikey": self.key}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            return self.http.post(self.base + path, json=json or {}, headers=headers)
        except httpx.HTTPError as exc:
            raise AuthError("Cannot reach the login service. Try again.", 503) from exc

    def _fail(self, resp: httpx.Response, action: str):
        msg = _error_message(resp)
        log.info("AUTH %s failed (%s): %s", action, resp.status_code, msg)
        if resp.status_code == 429:
            raise AuthError("Too many attempts. Wait a minute and try again.", 429)
        if resp.status_code >= 500:
            raise AuthError("The login service is unavailable. Try again later.", 503)
        raise AuthError(msg, 400 if resp.status_code < 500 else 503)

    # -- Public API ---------------------------------------------------------------------------
    def sign_up(self, email: str, password: str) -> Session | None:
        """Register. Returns a Session, or None when Supabase must confirm the email first."""
        email, password = validate_credentials(email, password)
        resp = self._post("/signup", {"email": email, "password": password})
        if resp.status_code >= 400:
            self._fail(resp, "sign_up")
        data = resp.json()
        log.info("AUTH sign_up ok for %s (session=%s)", email, "access_token" in data)
        return _session(data) if data.get("access_token") else None

    def sign_in(self, email: str, password: str) -> Session:
        email = (email or "").strip().lower()
        if not email or not password:
            raise AuthError("Enter your email and password.")
        resp = self._post("/token?grant_type=password", {"email": email, "password": password})
        if resp.status_code >= 400:
            self._fail(resp, "sign_in")
        log.info("AUTH sign_in ok for %s", email)
        return _session(resp.json())

    def refresh(self, refresh_token: str) -> Session:
        resp = self._post("/token?grant_type=refresh_token", {"refresh_token": refresh_token})
        if resp.status_code >= 400:
            raise AuthError("Your session has expired. Please log in again.", 401)
        return _session(resp.json())

    def get_user(self, access_token: str) -> User:
        """Check an access token with Supabase (cached briefly so each request stays fast)."""
        digest = hashlib.sha256(access_token.encode()).hexdigest()
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(digest)
            if hit and hit[0] > now:
                return hit[1]
        try:
            resp = self.http.get(
                self.base + "/user",
                headers={"apikey": self.key, "Authorization": f"Bearer {access_token}"},
            )
        except httpx.HTTPError as exc:
            raise AuthError("Cannot reach the login service. Try again.", 503) from exc
        if resp.status_code in (401, 403):
            raise AuthError("Please log in.", 401)
        if resp.status_code >= 400:
            self._fail(resp, "get_user")
        user = _user(resp.json())
        with self._lock:
            if len(self._cache) > 1000:
                self._cache.clear()
            self._cache[digest] = (now + self.cache_seconds, user)
        return user

    def sign_out(self, access_token: str) -> None:
        digest = hashlib.sha256(access_token.encode()).hexdigest()
        with self._lock:
            self._cache.pop(digest, None)
        try:
            self._post("/logout", token=access_token)
        except AuthError:
            pass  # cookies are cleared anyway
