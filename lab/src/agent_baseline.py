from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only (no persistent `User.md`, no compaction)."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is optional bonus and not enabled here.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count (user + assistant) for one thread."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed across turns in one thread."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline reply using only messages inside `thread_id`."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline keeps full thread history in prompt every turn.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # Extract facts strictly from messages within this single thread (never across threads).
        in_thread_facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                in_thread_facts.update(extract_profile_updates(msg["content"]))

        reply_text = answer_from_facts(
            in_thread_facts,
            message,
            empty_message="Mình chưa có thông tin đó trong phiên hội thoại này.",
        )

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
