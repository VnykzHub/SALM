"""Budgeted, cached LLM client (DeepSeek, OpenAI-compatible endpoint). Stdlib only.

Three guarantees, so API usage stays minimal and auditable:
  1. Hard cap: a ledger file in the cache dir counts every real call across all runs;
     once `max_calls` is reached, further calls raise BudgetExceeded. Nothing retries
     silently.
  2. Disk cache: each response is stored under sha256(model, messages, temperature,
     sample_idx). Re-running a script costs zero calls for anything already answered.
  3. Dry run: `dry_run=True` makes no network calls; it counts how many calls a run
     would make (cache misses) so you can approve the number first.

The key is read from DEEPSEEK_API_KEY: from the environment, or from a `.env` file in
the repo root (git-ignored; see .env.example). Never put it in code, notebook output or
chat. On Kaggle use Add-ons -> Secrets instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"


def load_dotenv(path=None):
    """Load KEY=VALUE lines from .env into os.environ (python-dotenv if installed)."""
    path = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    try:
        from dotenv import load_dotenv as _ld  # type: ignore
        _ld(path, override=False)
        return
    except ImportError:
        pass
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class BudgetExceeded(RuntimeError):
    pass


class CachedLLM:
    def __init__(self, cache_dir="api_cache", max_calls=400, model=DEFAULT_MODEL, dry_run=True,
                 url=DEEPSEEK_URL, timeout=120):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ledger = self.dir / "ledger.json"
        self.max_calls, self.model, self.dry_run = max_calls, model, dry_run
        self.url, self.timeout = url, timeout
        self.would_call = 0  # dry-run counter
        self.cache_hits = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    # -------------------------------------------------------------- ledger
    def calls_made(self) -> int:
        return json.load(open(self.ledger))["calls"] if self.ledger.exists() else 0

    def _bump(self, usage):
        led = json.load(open(self.ledger)) if self.ledger.exists() else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        led["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens"):
            led[k] += int(usage.get(k, 0))
            self.usage[k] += int(usage.get(k, 0))
        tmp = self.ledger.with_suffix(".tmp")
        json.dump(led, open(tmp, "w"))
        os.replace(tmp, self.ledger)

    # -------------------------------------------------------------- call
    def _key(self, messages, temperature, sample_idx, json_mode):
        blob = json.dumps([self.model, messages, temperature, sample_idx, json_mode], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages, temperature=0.0, sample_idx=0, json_mode=False, max_tokens=1200):
        """Returns the response text, or None in dry-run mode on a cache miss."""
        key = self._key(messages, temperature, sample_idx, json_mode)
        path = self.dir / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            return json.load(open(path))["content"]
        if self.dry_run:
            self.would_call += 1
            return None
        if self.calls_made() >= self.max_calls:
            raise BudgetExceeded(f"hard cap of {self.max_calls} API calls reached (ledger: {self.ledger})")
        load_dotenv()
        key_env = os.environ.get("DEEPSEEK_API_KEY")
        if not key_env:
            raise RuntimeError("put DEEPSEEK_API_KEY in .env (copy .env.example) or the environment, never in code or chat")
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {key_env}"})
        # Retry only failures where the request never reached the server (connection
        # refused/reset during connect or TLS). Anything the server answered counts.
        data, last_err = None, None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError:
                self._bump({})  # server answered with an error: counts toward the cap
                raise
            except TimeoutError as e:  # may have been delivered and billed: count it
                self._bump({})
                last_err = e
                if self.calls_made() >= self.max_calls:
                    raise BudgetExceeded(f"hard cap of {self.max_calls} API calls reached")
                time.sleep(2 ** attempt)
            except (ConnectionRefusedError, ConnectionResetError, urllib.error.URLError) as e:
                # refused/reset while connecting (URLError wraps connect + TLS failures):
                # the request never reached the server, so retry without counting
                if isinstance(e, urllib.error.URLError) and not isinstance(
                        e.reason, (ConnectionRefusedError, ConnectionResetError, OSError)):
                    self._bump({})
                    raise
                last_err = e
                time.sleep(2 ** attempt)
            except Exception:
                # anything after the request may have reached the server (IncompleteRead,
                # RemoteDisconnected, ...) can be billed: count it so the ledger never undercounts
                self._bump({})
                raise
        if data is None:
            raise RuntimeError(f"could not reach {self.url} after 5 attempts: {last_err}")
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        self._bump(usage)
        json.dump({"content": content, "usage": usage, "model": self.model, "t": time.time(),
                   "messages": messages}, open(path, "w"))
        return content

    def report(self):
        return {"dry_run": self.dry_run, "cache_hits": self.cache_hits, "would_call": self.would_call,
                "calls_made_total": self.calls_made(), "max_calls": self.max_calls, "usage_this_run": self.usage}
