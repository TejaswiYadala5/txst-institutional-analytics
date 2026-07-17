"""
Thin wrapper so each agent can optionally use Claude to turn structured
findings into executive prose. If ANTHROPIC_API_KEY is not set (the
default -- this repo ships with no key and none is required to run it),
every agent falls back to a deterministic template narrator so the whole
pipeline, including evals, runs identically for anyone who clones it.
"""
import os

_client = None
_client_checked = False


def _get_client():
    global _client, _client_checked
    if _client_checked:
        return _client
    _client_checked = True
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic

        _client = anthropic.Anthropic()
    except ImportError:
        _client = None
    return _client


def llm_available() -> bool:
    return _get_client() is not None


def narrate(system_prompt: str, user_prompt: str, fallback: str, max_tokens: int = 700) -> str:
    """Return Claude's narration of the given prompt, or `fallback` if no
    API key is configured / the call fails for any reason."""
    client = _get_client()
    if client is None:
        return fallback
    try:
        resp = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return resp.content[0].text
    except Exception as exc:  # pragma: no cover - defensive fallback path
        return fallback + f"\n\n[LLM narration unavailable: {exc}]"
