"""Tiny JSON-over-HTTPS helper using only the standard library (so the package has no dependencies)."""
import json
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple


def post_json(url: str, headers: Dict[str, str], body: Dict[str, Any], timeout: int = 60) -> Tuple[int, Any]:
    """POST a JSON body. Returns (status, parsed JSON or {}). Network problems raise ConnectionError; HTTP errors return their status."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8", "replace"))
        except Exception:
            return e.code, {}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ConnectionError(type(e).__name__)
