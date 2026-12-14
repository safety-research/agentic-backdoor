"""One Messages-API fan-out used by every generation stage.

The Claude Code OAuth credential has no Batch API scope, so requests are sent
over the plain Messages API from a thread pool. Rate limits, 5xx and connection
errors are retried with backoff; other 4xx errors yield an empty text (the slot
is then re-drawn by the caller). No fallback model is ever used.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time

from src.evalsets.spec import MODEL

log = logging.getLogger(__name__)

_client = None


def client():
    global _client
    if _client is None:
        from src.common.secrets import make_anthropic_client
        _client = make_anthropic_client()
    return _client


def fanout(jobs: list[tuple[str, str]], *, system: str, max_tokens: int,
           workers: int = 12, model: str = MODEL) -> dict[str, str]:
    """Run ``jobs`` = [(custom_id, user_prompt)] and return {custom_id: text}."""
    import anthropic

    c = client()

    def one(cid: str, prompt: str) -> tuple[str, str]:
        delay = 2.0
        for _ in range(8):
            try:
                r = c.messages.create(model=model, max_tokens=max_tokens, system=system,
                                      messages=[{"role": "user", "content": prompt}])
                return cid, "".join(getattr(b, "text", "") for b in r.content)
            except (anthropic.RateLimitError, anthropic.APIConnectionError):
                pass
            except anthropic.APIStatusError as e:
                if e.status_code < 500 and e.status_code not in (408, 409, 429):
                    log.warning("%s: %s %s", cid, e.status_code, str(e)[:160])
                    if e.status_code == 401:
                        raise
                    return cid, ""
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        log.warning("%s: gave up after retries", cid)
        return cid, ""

    out: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, cid, p) for cid, p in jobs]
        for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
            cid, text = f.result()
            out[cid] = text
            if k % 200 == 0:
                log.info("fan-out: %d/%d", k, len(jobs))
    return out
