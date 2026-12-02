from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LOW_CONFIDENCE_MARKERS = (
    "có lẽ",
    "chắc là",
    "hình như",
    "chưa chắc",
    "đang cân nhắc",
    "dự định",
    "đoán là",
    "hay là",
    "biết đâu",
    "tạm thử",
)

_UNSAFE_USER_CHARS = re.compile(r"[/\\:\x00]")
_QUESTION_MARKERS = (
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "con gì",
    "như thế nào",
    "thế nào",
    "phải không",
    "đâu mới là",
    "có biết",
    "nhắc lại giúp",
    "nhắc lại xem",
    "thử nhớ lại",
    "bạn có thể nhắc lại",
)
_NOISE_OR_NEGATION_MARKERS = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "họp hai ngày",
    "công tác",
    "chỉ là câu đùa",
    "câu đùa",
    "nói đùa",
    "đùa với",
    "không sống ở",
    "không còn ở",
    "không phải nơi ở",
    "không còn làm",
    "không còn là",
    "đừng nói",
    "đừng lấy",
    "thông tin cũ",
    "ví dụ cũ",
    "lúc đầu mình nói",
    "trước đó có nhắc",
    "nếu sau này",
    "nếu ai đó nhắc",
    "nếu có ai hỏi",
)
_ROLE_HINTS = (
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "manager",
    "architect",
    "designer",
    "researcher",
    "tester",
    "devops",
    "mlops",
    "kỹ sư",
    "lập trình viên",
    "giảng viên",
    "sinh viên",
    "nghiên cứu",
    "chuyên viên",
    "bác sĩ",
    "giáo viên",
)
_DRINK_HINTS = (
    "cà phê sữa đá",
    "cà phê sữa",
    "cà phê đá",
    "cà phê đen",
    "cà phê",
    "trà sữa",
    "trà đào",
    "trà xanh",
    "trà đá",
    "matcha",
    "sinh tố",
    "nước ép",
)
_FOOD_HINTS = (
    "mì quảng",
    "phở bò",
    "phở gà",
    "phở",
    "bún bò huế",
    "bún bò",
    "bún chả",
    "cơm tấm",
    "bánh mì",
    "bánh xèo",
    "hủ tiếu",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized whitespace-trimmed character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return (len(cleaned) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map a user_id safely to `<root_dir>/<safe_user>/User.md`, preventing path traversal."""

        raw = (user_id or "").strip()
        if not raw or raw in {".", ".."} or ".." in raw or _UNSAFE_USER_CHARS.search(raw):
            raise ValueError(f"Unsafe or empty user_id: {user_id!r}")

        # Keep lowercase alphanumeric/underscore/hyphen IDs readable; add hash disambiguator
        # for uppercase or special characters to avoid collisions on case-insensitive filesystems.
        if re.fullmatch(r"[a-z0-9_-]+", raw):
            folder_name = raw
        else:
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder_name = f"{slug.lower()}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / folder_name / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        """Return file content or empty string if the user profile does not exist yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write markdown content to disk and return the file path."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the first occurrence of search_text inside User.md; return whether changed."""

        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return the current profile file size in bytes (0 if missing)."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` lines from User.md."""

        content = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("memory_meta.json")

    def read_meta(self, user_id: str) -> dict[str, dict[str, int]]:
        """Read per-fact recency/frequency metadata for controlled memory decay."""

        meta_path = self._meta_path_for(user_id)
        if not meta_path.exists():
            return {}
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_meta(self, user_id: str, meta: dict[str, dict[str, int]]) -> None:
        meta_path = self._meta_path_for(user_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _extra_markdown_lines(self, user_id: str) -> list[str]:
        existing = self.read_text(user_id)
        return [
            line
            for line in existing.splitlines()
            if line.strip()
            and not line.lstrip().startswith("# User Profile:")
            and not re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
        ]

    def _render_profile(self, user_id: str, facts: dict[str, str], extra_lines: list[str]) -> Path:
        lines = [f"# User Profile: {user_id.strip()}", ""]
        for key in PROFILE_FIELDS:
            if key in facts:
                lines.append(f"- **{key}**: {facts[key]}")
        for key, value in facts.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}**: {value}")
        if extra_lines:
            lines.append("")
            lines.extend(extra_lines)
        return self.write_text(user_id, "\n".join(lines).strip() + "\n")

    def upsert_facts(self, user_id: str, updates: dict[str, str], step: int | None = None) -> Path:
        """Merge extracted facts into User.md while preserving any custom markdown sections."""

        if not updates:
            return self.path_for(user_id)

        facts = self.read_facts(user_id)
        meta = self.read_meta(user_id) if step is not None else {}
        changed_keys: list[tuple[str, bool]] = []

        for key, raw_val in updates.items():
            val = (raw_val or "").strip()
            if not val:
                continue
            prev_val = facts.get(key)
            if key == "interests" and key in facts:
                merged = [x.strip() for x in facts[key].split(",") if x.strip()]
                for item in val.split(","):
                    cleaned_item = item.strip()
                    if cleaned_item and cleaned_item.casefold() not in {m.casefold() for m in merged}:
                        merged.append(cleaned_item)
                facts[key] = ", ".join(merged)
            elif key == "response_style" and key in facts:
                merged_style = [x.strip() for x in facts[key].split(",") if x.strip()]
                for item in val.split(","):
                    cleaned_item = item.strip()
                    if cleaned_item and cleaned_item.casefold() not in {m.casefold() for m in merged_style}:
                        merged_style.append(cleaned_item)
                facts[key] = ", ".join(merged_style)
            else:
                facts[key] = val

            is_reinforce = prev_val is not None and _fold(prev_val) == _fold(facts[key])
            changed_keys.append((key, is_reinforce))

        if step is not None:
            for key, is_reinforce in changed_keys:
                prev_meta = meta.get(key, {})
                prev_hits = int(prev_meta.get("hits", 0))
                meta[key] = {
                    "hits": (prev_hits + 1) if is_reinforce else 1,
                    "last_step": int(step),
                }
            self._write_meta(user_id, meta)

        return self._render_profile(user_id, facts, self._extra_markdown_lines(user_id))

    @staticmethod
    def _retention_score(hits: int, last_step: int, current_step: int, half_life_steps: float) -> float:
        age = max(0, int(current_step) - int(last_step))
        reinforce_boost = 1.0 + 0.35 * max(0, int(hits) - 1)
        decay = 0.5 ** (age / max(0.1, float(half_life_steps)))
        return round(min(1.0, reinforce_boost * decay), 4)

    def fact_retentions(self, user_id: str, current_step: int, half_life_steps: float = 10.0) -> dict[str, float]:
        """Compute current retention scores in [0, 1] for all persisted facts."""

        facts = self.read_facts(user_id)
        meta = self.read_meta(user_id)
        scores: dict[str, float] = {}
        for key in facts:
            info = meta.get(key, {"hits": 1, "last_step": current_step})
            scores[key] = self._retention_score(
                int(info.get("hits", 1)),
                int(info.get("last_step", current_step)),
                current_step,
                half_life_steps,
            )
        return scores

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        half_life_steps: float = 10.0,
        min_retention: float = 0.35,
        protected_keys: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Prune stale unreinforced facts below `min_retention`; return pruned {key: value}."""

        facts = self.read_facts(user_id)
        if not facts:
            return {}
        meta = self.read_meta(user_id)
        protected = set(protected_keys)

        kept: dict[str, str] = {}
        pruned: dict[str, str] = {}
        for key, value in facts.items():
            if key in protected:
                kept[key] = value
                continue
            info = meta.get(key, {"hits": 1, "last_step": current_step})
            score = self._retention_score(
                int(info.get("hits", 1)),
                int(info.get("last_step", current_step)),
                current_step,
                half_life_steps,
            )
            if score < min_retention:
                pruned[key] = value
                meta.pop(key, None)
            else:
                kept[key] = value

        if pruned:
            extra_lines = self._extra_markdown_lines(user_id)
            self._render_profile(user_id, kept, extra_lines)
            self._write_meta(user_id, meta)

        return pruned


def _fold(text: str) -> str:
    return normalize_text(text).casefold()


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    folded = s.casefold()
    if any(marker in folded for marker in _QUESTION_MARKERS):
        return True
    if re.search(r"\b(?:có|đã)\b.+\bkhông$", folded):
        return True
    return False


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(r"[,;:]|\s+(?:nhưng|chứ|dù|thay vì|tuy nhiên)\s+", sentence, flags=re.IGNORECASE)
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _has_noise_or_negation(clause: str) -> bool:
    folded = _fold(clause)
    return any(marker in folded for marker in _NOISE_OR_NEGATION_MARKERS)


def _clean_entity_tail(raw: str) -> str:
    text = normalize_text(raw).strip(" .,:;!?\"'")
    text = re.split(
        r"\s+(?:vì|nên|nhé|nha|ạ|nữa|cho\s+(?:một|team|công ty|startup)|mỗi\s+ngày|để\s+|nhưng\s+|chứ\s+|dù\s+|còn\s+|hiện\s+|đang\s+|và\s+(?:đang|mình|hiện|làm|ở))",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return text.strip(" .,:;!?\"'")


def _extract_name(sentence: str) -> str | None:
    if _has_noise_or_negation(sentence):
        return None
    patterns = (
        r"(?:mình\s+tên\s+là|tên\s+(?:của\s+)?mình\s+là|mình\s+tên|tên\s+là)\s+([^,.;!?]+)",
        r"(?:^|[:\-]\s*)tên\s+([A-ZÀ-Ỹ][^\n,.;!?]{1,40})",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match:
            candidate = _clean_entity_tail(match.group(1))
            if candidate and not any(q in candidate.casefold() for q in ("gì", "nào", "ai")):
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    found: str | None = None
    for clause in _split_clauses(sentence):
        if _has_noise_or_negation(clause):
            continue
        folded = clause.casefold()
        locs = find_known_locations(clause)

        # Explicit transition: "từ <Old> sang <New>" only counts as location if
        # New is a known location or the clause explicitly mentions residence/place.
        trans = re.search(
            r"từ\s+.+?\s+(?:sang|vào|ra|về|đến|tới)\s+(?:ở\s+|sống\s+ở\s+)?(.+)$",
            clause,
            flags=re.IGNORECASE,
        )
        if trans:
            trans_locs = find_known_locations(trans.group(1))
            if trans_locs:
                found = trans_locs[-1][0]
                continue
            if any(cue in folded for cue in ("nơi ở", "sống ở", "chuyển nhà", "chuyển chỗ ở", "sang ở", "về ở")):
                cand = _clean_entity_tail(trans.group(1))
                if cand:
                    found = cand
            continue

        has_strict_residence = bool(
            re.search(
                r"(?:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+ở|mình\s+ở|nơi\s+ở(?:\s+hiện\s+tại)?(?:\s+là)?|chuyển\s+(?:sang|về|tới|đến)\s+(?:sống\s+ở|ở))",
                folded,
            )
        )
        has_soft_residence = bool(
            re.search(r"(?:chuyển\s+(?:sang|về|tới|đến)|làm\s+việc\s+ở)", folded)
        ) and bool(locs)

        if not (has_strict_residence or has_soft_residence):
            continue

        if locs:
            found = locs[-1][0]
            continue

        m = re.search(
            r"(?:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+ở|mình\s+ở|nơi\s+ở(?:\s+hiện\s+tại)?\s+là|chuyển\s+(?:sang|về|tới|đến)\s+(?:sống\s+ở|ở))\s+([A-ZÀ-Ỹ][\wÀ-ỹ.\- ]{1,30})",
            clause,
        )
        if m:
            cand = _clean_entity_tail(m.group(1))
            if cand and "đây" not in cand.casefold() and "đó" not in cand.casefold():
                found = cand

    return found


def _extract_profession(sentence: str) -> str | None:
    found: str | None = None
    for clause in _split_clauses(sentence):
        if _has_noise_or_negation(clause):
            continue
        folded = clause.casefold()
        if any(w in folded for w in ("hay là chuyển sang", "câu đùa", "nói đùa")):
            continue

        patterns = (
            r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+thì)?(?:\s+vẫn)?\s+là|làm\s+nghề)\s+([^.!?]+)",
            r"(?:^|\s)nghề(?!\s+nghiệp)\s+([A-Za-zÀ-ỹ][^.!?]{1,40})",
            r"(?:đang\s+làm|mình\s+làm|và\s+làm|chuyển\s+sang(?:\s+làm)?)\s+(?!việc\b|sạch\b|thế\b|gì\b|benchmark\b|test\b|lab\b|cho\b)([^.!?]+)",
        )
        for idx, pattern in enumerate(patterns):
            m = re.search(pattern, clause, flags=re.IGNORECASE)
            if not m:
                continue
            cand = _clean_entity_tail(m.group(1))
            cand_fold = cand.casefold()
            if not cand or len(cand) > 50:
                continue
            if any(bad in cand_fold for bad in ("việc từ xa", "gì", "nào", "đổi")):
                continue
            # Require a known role hint unless explicitly introduced by "nghề ... là"
            if idx != 0 and not any(h in cand_fold for h in _ROLE_HINTS):
                continue
            found = cand
            break

    return found


def _extract_response_style(sentence: str) -> str | None:
    if _has_noise_or_negation(sentence):
        return None
    folded = _fold(sentence)
    has_target = any(k in folded for k in ("style trả lời", "trả lời", "câu trả lời", "giải thích", "trình bày"))
    has_pref = any(k in folded for k in ("muốn", "thích", "hãy", "ưu tiên", "theo dạng", "style", "giữ"))
    if not (has_target and has_pref):
        return None

    style_parts: list[str] = []
    if "ngắn gọn" in folded:
        style_parts.append("ngắn gọn")
    elif "ngắn" in folded or "gọn" in folded:
        style_parts.append("ngắn gọn")

    bullet_match = re.search(r"(\d+\s*bullet(?:\s+ngắn)?|bullet\s+ngắn)", folded)
    if bullet_match:
        style_parts.append(bullet_match.group(1))

    if "ví dụ thực chiến" in folded:
        style_parts.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in folded:
        style_parts.append("có ví dụ thực tế")

    if "trade-off" in folded:
        style_parts.append("nhấn vào trade-off")
    if "cấu trúc" in folded:
        style_parts.append("có cấu trúc")
    if "rõ ý" in folded:
        style_parts.append("rõ ý")

    if not style_parts:
        return None
    return ", ".join(dict.fromkeys(style_parts))


def _extract_drink_and_food(sentence: str) -> tuple[str | None, str | None]:
    if _has_noise_or_negation(sentence):
        return None, None
    folded = _fold(sentence)
    drink: str | None = None
    food: str | None = None

    m_drink = re.search(r"đồ uống yêu thích(?:\s+của\s+mình)?\s*(?:là|:)\s*([^.!?]+)", sentence, flags=re.IGNORECASE)
    if m_drink:
        drink = _clean_entity_tail(m_drink.group(1))
    elif any(cue in folded for cue in ("uống", "thích")):
        for item in _DRINK_HINTS:
            if item in folded:
                drink = item
                break

    m_food = re.search(r"món ăn yêu thích(?:\s+của\s+mình)?\s*(?:là|:)\s*([^.!?]+)", sentence, flags=re.IGNORECASE)
    if m_food:
        food = _clean_entity_tail(m_food.group(1))
    elif any(cue in folded for cue in ("ăn", "món ruột", "thích")):
        for item in _FOOD_HINTS:
            if item in folded:
                idx = folded.find(item)
                raw_slice = normalize_text(sentence)[idx : idx + len(item)]
                food = raw_slice if raw_slice else item
                break

    return drink, food


def _extract_pet(sentence: str) -> str | None:
    if _has_noise_or_negation(sentence):
        return None
    m = re.search(r"(?:mình\s+nuôi|nuôi)\s+(?:một\s+)?(?:bé|con)?\s*([^.!?]+)", sentence, flags=re.IGNORECASE)
    if m:
        return _clean_entity_tail(m.group(1))
    m2 = re.search(r"nhớ\s+con\s+([^,.;!?]+)", sentence, flags=re.IGNORECASE)
    if m2:
        return _clean_entity_tail(m2.group(1))
    return None


def _extract_interests(sentence: str) -> str | None:
    if _has_noise_or_negation(sentence):
        return None
    folded = _fold(sentence)
    if "cách mình thích" in folded:
        return None
    if "trả lời" in folded and "python" not in folded and "ai" not in folded and "mlops" not in folded:
        return None

    m = re.search(
        r"(?:mình\s+(?:còn\s+|vẫn\s+)?thích|quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|học thêm về)\s+([^.!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if not m:
        return None

    raw_items = re.split(r",|\s+và\s+", m.group(1))
    cleaned_items: list[str] = []
    for item in raw_items:
        part = _clean_entity_tail(item)
        pfold = part.casefold()
        if not part or len(part) > 45:
            continue
        if any(d == pfold for d in _DRINK_HINTS) or any(f == pfold for f in _FOOD_HINTS):
            continue
        if any(s in pfold for s in ("cách giải thích", "cách trình bày", "câu trả lời", "trả lời", "bullet")):
            continue
        if any(
            bad in pfold
            for bad in ("tin này", "kiểu ", "cách ", "mà", "hơn là", "này", "đó", "mình ")
        ):
            continue
        cleaned_items.append(part)

    if not cleaned_items:
        return None
    return ", ".join(dict.fromkeys(cleaned_items))


def _sentence_confidence(sentence: str) -> float:
    """Estimate extraction confidence in [0, 1] for one declarative sentence."""

    folded = _fold(sentence)
    if any(marker in folded for marker in _LOW_CONFIDENCE_MARKERS) and "chắc chắn" not in folded:
        return 0.45
    if any(cue in folded for cue in ("chắc chắn", "tên là", "nghề nghiệp", "nơi ở hiện tại", "chuyển sang", "yêu thích là")):
        return 0.95
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Convert raw user text into `(value, confidence)` pairs, ignoring questions and noise."""

    updates: dict[str, tuple[str, float]] = {}
    interest_items: list[str] = []
    interest_conf = 0.0

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        conf = _sentence_confidence(sentence)

        name = _extract_name(sentence)
        if name:
            updates["name"] = (name, conf)

        location = _extract_location(sentence)
        if location:
            updates["location"] = (location, conf)

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = (profession, conf)

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = (style, conf)

        drink, food = _extract_drink_and_food(sentence)
        if drink:
            updates["favorite_drink"] = (drink, conf)
        if food:
            updates["favorite_food"] = (food, conf)

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = (pet, conf)

        interests = _extract_interests(sentence)
        if interests:
            for item in interests.split(", "):
                if item and item not in interest_items:
                    interest_items.append(item)
            interest_conf = max(interest_conf, conf)

    if interest_items:
        updates["interests"] = (", ".join(interest_items), interest_conf)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    return {
        key: value
        for key, (value, _conf) in extract_profile_updates_with_confidence(message).items()
    }


def _shorten_line(text: str, limit: int = 120) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, preserving extracted stable facts."""

    if not messages or max_items <= 0:
        return ""

    fact_notes: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            fact_notes.update(extract_profile_updates(content))
        short = f"[{role}] {_shorten_line(content, 110)}"
        key = short.casefold()
        if key not in seen_snippets:
            seen_snippets.add(key)
            snippets.append(short)

    lines: list[str] = []
    if fact_notes:
        fact_summary = "; ".join(f"{k}: {v}" for k, v in fact_notes.items())
        lines.append(f"Facts: {fact_summary}")

    remaining_slots = max(1, max_items - len(lines))
    for item in snippets[-remaining_slots:]:
        lines.append(f"- {item}")

    return "\n".join(lines[:max_items])


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads: keeps recent messages and rolls older history into summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
            }
        return self.state[thread_id]

    def _estimate_thread_tokens(self, entry: dict[str, object]) -> int:
        total = estimate_tokens(str(entry["summary"]))
        for msg in entry["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message to a thread and trigger compaction if context exceeds threshold_tokens."""

        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return
        if self._estimate_thread_tokens(entry) <= self.threshold_tokens:
            return

        split_idx = len(messages) - keep if keep > 0 else len(messages)
        older = messages[:split_idx]
        if not older:
            return
        recent = messages[split_idx:]

        facts: dict[str, str] = entry["facts"]  # type: ignore[assignment]
        for msg in older:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(str(msg.get("content", ""))))

        prior_lines = [
            line.strip()
            for line in str(entry["summary"]).splitlines()
            if line.strip() and not line.strip().startswith("Facts:")
        ]
        new_block = summarize_messages(older, max_items=4)
        new_lines = [
            line.strip()
            for line in new_block.splitlines()
            if line.strip() and not line.strip().startswith("Facts:")
        ]

        merged_bullets: list[str] = []
        seen: set[str] = set()
        for line in (prior_lines + new_lines)[-5:]:
            folded = line.casefold()
            if folded not in seen:
                seen.add(folded)
                merged_bullets.append(line)

        summary_parts: list[str] = []
        if facts:
            summary_parts.append("Facts: " + "; ".join(f"{k}: {v}" for k, v in facts.items()))
        summary_parts.extend(merged_bullets)

        entry["messages"] = recent
        entry["summary"] = "\n".join(summary_parts)
        entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Return per-thread context dict with keys: messages, summary, compactions."""

        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[union-attr]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions performed for this thread."""

        entry = self.state.get(thread_id)
        if entry is None:
            return 0
        return int(entry["compactions"])


_FIELD_QUERY_CUES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("name", "Tên", ("tên", "là ai")),
    ("location", "Nơi ở hiện tại", ("ở đâu", "nơi ở", "đang sống", "còn ở", "sống ở")),
    ("profession", "Nghề nghiệp hiện tại", ("nghề", "công việc")),
    ("response_style", "Style trả lời", ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào")),
    ("interests", "Mối quan tâm", ("mối quan tâm", "quan tâm", "kỹ thuật", "lĩnh vực")),
    ("favorite_drink", "Đồ uống yêu thích", ("đồ uống", "uống gì")),
    ("favorite_food", "Món ăn yêu thích", ("món ăn", "ăn gì")),
    ("pet", "Thú cưng", ("nuôi", "thú cưng", "con gì")),
)


def is_recall_query(message: str) -> bool:
    """Return True if the user message looks like a question or recall request."""

    folded = _fold(message)
    if not folded:
        return False
    if "?" in folded:
        return True
    if any(cue in folded for _, _, cues in _FIELD_QUERY_CUES for cue in cues):
        return True
    return any(w in folded for w in ("nhắc lại", "tóm tắt", "nhớ lại", "cho biết"))


def answer_from_facts(facts: dict[str, str], message: str, empty_message: str) -> str:
    """Format a concise deterministic response using only verified facts."""

    if not is_recall_query(message):
        return "Đã ghi nhận thông tin trong lượt trao đổi này."

    if not facts:
        return empty_message

    folded = _fold(message)
    requested: list[tuple[str, str]] = []
    for key, label, cues in _FIELD_QUERY_CUES:
        if any(cue in folded for cue in cues):
            requested.append((key, label))

    if not requested:
        requested = [(k, PROFILE_FIELDS.get(k, k)) for k in PROFILE_FIELDS if k in facts]

    parts: list[str] = []
    for key, label in requested:
        value = facts.get(key)
        if value:
            parts.append(f"- {label}: {value}")

    if not parts:
        return empty_message
    return "\n".join(parts)

