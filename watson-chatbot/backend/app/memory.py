"""
Step 5: Manage Conversational Memory.

Implements a sliding "window buffer" of the last N turns per session.
If REDIS_URL is configured, history is persisted in Redis (fast cache,
survives backend restarts, works across multiple API instances).
Otherwise falls back to an in-process dict (fine for local/dev use).
"""
import json
import logging
from typing import List, Dict

from app.config import settings

logger = logging.getLogger("watson_chatbot.memory")

_local_store: Dict[str, List[dict]] = {}
_redis_client = None


def _get_redis():
    global _redis_client
    if _redis_client is None and settings.REDIS_URL:
        import redis

        _redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
        logger.info("Connected to Redis for conversational memory.")
    return _redis_client


def _key(session_id: str) -> str:
    return f"chat_history:{session_id}"


def get_history(session_id: str) -> List[dict]:
    """Return the last MEMORY_WINDOW turns (user+assistant pairs) for a session."""
    r = _get_redis()
    if r:
        raw = r.lrange(_key(session_id), 0, -1)
        return [json.loads(item) for item in raw]
    return _local_store.get(session_id, [])


def append_turn(session_id: str, user_msg: str, assistant_msg: str):
    """Append one (user, assistant) turn and trim to the configured window size."""
    turn = {"user": user_msg, "assistant": assistant_msg}
    r = _get_redis()
    if r:
        key = _key(session_id)
        r.rpush(key, json.dumps(turn))
        r.ltrim(key, -settings.MEMORY_WINDOW, -1)
        r.expire(key, 60 * 60 * 6)  # 6h TTL so idle sessions don't linger forever
    else:
        history = _local_store.setdefault(session_id, [])
        history.append(turn)
        del history[: max(0, len(history) - settings.MEMORY_WINDOW)]


def clear_history(session_id: str):
    r = _get_redis()
    if r:
        r.delete(_key(session_id))
    else:
        _local_store.pop(session_id, None)


def format_history_for_prompt(session_id: str) -> str:
    """Render prior turns as plain text to splice into the prompt."""
    history = get_history(session_id)
    if not history:
        return "(no prior conversation)"
    lines = []
    for turn in history:
        lines.append(f"User: {turn['user']}")
        lines.append(f"Assistant: {turn['assistant']}")
    return "\n".join(lines)
