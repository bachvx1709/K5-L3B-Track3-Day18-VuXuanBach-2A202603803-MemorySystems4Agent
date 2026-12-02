from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_compact_keys: dict[str, set[str]] = {}
        self._step: int = 0

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _compact_key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode, returning response + metrics."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is optional bonus and not enabled here.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_compact_keys.get(thread_id, ())
        return sum(self.compact_memory.compaction_count(key) for key in keys)

    def advance_step(self, steps: int = 1) -> int:
        """Advance logical time steps (used for deterministic memory decay experiments)."""

        self._step += max(0, int(steps))
        return self._step

    def apply_memory_decay(
        self,
        user_id: str,
        half_life_steps: float = 10.0,
        min_retention: float = 0.35,
        protected_keys: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Prune stale unreinforced facts from User.md at current logical step."""

        return self.profile_store.apply_decay(
            user_id=user_id,
            current_step=self._step,
            half_life_steps=half_life_steps,
            min_retention=min_retention,
            protected_keys=protected_keys,
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced offline path: extract -> filter confidence -> persist -> compact -> prompt -> reply."""

        self._step += 1

        # 1-2. Extract profile facts with confidence and persist only >= confidence_threshold (Bonus B1)
        scored_updates = extract_profile_updates_with_confidence(message)
        threshold = float(getattr(self.config, "confidence_threshold", 0.0))
        accepted_updates = {
            key: value
            for key, (value, conf) in scored_updates.items()
            if conf >= threshold
        }
        skipped_low_confidence = {
            key: {"value": value, "confidence": conf}
            for key, (value, conf) in scored_updates.items()
            if conf < threshold
        }
        if accepted_updates:
            self.profile_store.upsert_facts(user_id, accepted_updates, step=self._step)

        # 3. Append user message to compact memory (isolated per user + thread)
        ckey = self._compact_key(user_id, thread_id)
        self._thread_compact_keys.setdefault(thread_id, set()).add(ckey)
        self.compact_memory.append(ckey, "user", message)

        # 4. Estimate prompt context load (User.md + summary + recent messages, user msg counted once)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate response using persisted memory
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token counters
        self.compact_memory.append(ckey, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
            "skipped_low_confidence": skipped_low_confidence,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._compact_key(user_id, thread_id))
        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted `User.md` (and fallback extraction if raw)."""

        facts = self.profile_store.read_facts(user_id)
        if not facts:
            raw_profile = self.profile_store.read_text(user_id)
            if raw_profile:
                facts = extract_profile_updates(raw_profile)

        return answer_from_facts(
            facts,
            message,
            empty_message="Mình chưa có thông tin đó trong hồ sơ người dùng.",
        )

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
