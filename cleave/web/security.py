"""Access control and abuse limits for the HTTP surface.

Two problems, one module. The app used to be reachable through an ngrok tunnel
with no authentication at all, so anyone holding the URL could upload files,
read every job's artifacts and spend the install's LLM quota. And nothing
bounded how fast one client could submit jobs.

* ``CLEAVE_API_KEY`` — when set, every route except ``/health`` and
  ``/static`` needs it, as an ``X-API-Key`` header, an ``Authorization: Bearer``
  token, or the password of HTTP Basic auth (so a browser gets a native login
  prompt and HTMX requests carry the credentials automatically). Unset keeps
  the zero-config local experience.
* ``CLEAVE_RATE_LIMIT_PER_MIN`` — a per-client sliding window on job creation,
  the one route that costs real CPU and possibly money.
* Cross-site request forgery: browsers resend HTTP Basic credentials (and
  reach localhost) on cross-site form posts, so any page the user visits
  could submit jobs. State-changing requests that a browser marks as coming
  from another origin are refused. API clients (curl, scripts) send no
  ``Origin`` and are unaffected.
* Security headers on every response, including a Content-Security-Policy
  that only lets pages run scripts served by Cleave itself.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import threading
import time
from collections import defaultdict, deque
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..config import settings

#: Reachable without a key: liveness probes and the static assets the login
#: page itself needs.
PUBLIC_PREFIXES = ("/health", "/static/", "/favicon.svg")

#: The UI's inline scripts and styles are allowed; scripts from any other
#: origin are not. Fonts come from Google Fonts.
CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' https://fonts.gstatic.com",
        "img-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)
#: FastAPI's interactive docs load Swagger UI from a CDN; they keep the other
#: headers but not the script policy.
CSP_EXEMPT = ("/docs", "/redoc", "/openapi.json")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
}
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _cross_site(request: Request) -> bool:
    """True when a browser says this request comes from another origin."""
    origin = request.headers.get("origin")
    if origin is not None:
        if origin == "null":  # sandboxed frames, file:// pages
            return True
        return urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()
    return request.headers.get("sec-fetch-site") == "cross-site"


#: Routes counted against the submission rate limit.
RATE_LIMITED = (("POST", "/api/jobs"), ("POST", "/api/jobs/"))


def _presented_key(request: Request) -> str | None:
    if key := request.headers.get("x-api-key"):
        return key
    auth = request.headers.get("authorization", "")
    scheme, _, value = auth.partition(" ")
    if scheme.lower() == "bearer" and value:
        return value.strip()
    if scheme.lower() == "basic" and value:
        try:
            decoded = base64.b64decode(value.strip()).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return None
        return decoded.partition(":")[2]  # any username; the password is the key
    return None


def _client_id(request: Request) -> str:
    return request.client.host if request.client else "unknown"


class _SlidingWindow:
    """At most ``limit`` events per ``window`` seconds, per key."""

    def __init__(self, window: float = 60.0) -> None:
        self.window = window
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int) -> tuple[bool, int]:
        """(allowed, seconds until a slot frees)."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= limit:
                return False, max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            return True, 0

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


submissions = _SlidingWindow()


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await self._guard(request, call_next)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if not request.url.path.startswith(CSP_EXEMPT):
            response.headers.setdefault("Content-Security-Policy", CSP)
        return response

    async def _guard(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        cfg = settings()
        path = request.url.path

        if request.method in UNSAFE_METHODS and _cross_site(request):
            return JSONResponse({"detail": "cross-site request refused"}, status_code=403)

        if cfg.api_key and not path.startswith(PUBLIC_PREFIXES):
            presented = _presented_key(request)
            if presented is None or not hmac.compare_digest(
                presented.encode("utf-8"), cfg.api_key.encode("utf-8")
            ):
                return JSONResponse(
                    {"detail": "authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="Cleave"'},
                )

        if cfg.rate_limit_per_min and (request.method, path) in RATE_LIMITED:
            ok, retry = submissions.allow(_client_id(request), cfg.rate_limit_per_min)
            if not ok:
                return JSONResponse(
                    {"detail": f"too many jobs; retry in {retry}s"},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )

        return await call_next(request)
