from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations list from disk."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0, 0.5, or 1.0 depending on how many expected strings appear in answer (NFC + casefold)."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if item and _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5] for offline comparison.

    Formula:
    - 0.0 if answer is empty.
    - Recall coverage (0..3.5): 3.5 * (matched_expected / len(expected)) if expected else 1.5
    - Length & clarity (0..1.0): 1.0 if 10 <= len(stripped) <= 500 else 0.5
    - Structure / completeness bonus (0..0.5): 0.5 if bullet/colon formatting or full expected match
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    norm_answer = _norm(stripped)
    if expected:
        hits = sum(1 for item in expected if item and _norm(item) in norm_answer)
        recall_ratio = hits / len(expected)
        recall_part = 3.5 * recall_ratio
    else:
        recall_ratio = 0.0
        recall_part = 1.5

    clarity_part = 1.0 if 10 <= len(stripped) <= 500 else 0.5
    structure_part = 0.5 if ("- " in stripped or ":" in stripped or recall_ratio == 1.0) else 0.0
    return round(min(5.0, max(0.0, recall_part + clarity_part + structure_part)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent across conversations using fresh threads for every recall question."""

    unique_users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in unique_users:
            unique_users.append(uid)

    initial_memory = sum(agent.memory_file_size(uid) for uid in unique_users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", conv_idx))
        train_thread = f"train::{conv_id}::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, question_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall::{conv_id}::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)

            question_text = str(question_item["question"])
            expected = [str(x) for x in question_item.get("expected_contains", [])]
            result = agent.reply(user_id, recall_thread, question_text)
            answer = str(result.get("response", ""))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    final_memory = sum(agent.memory_file_size(uid) for uid in unique_users)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a readable GitHub-style markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        base_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        adv_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)
    return f"### {title}\n\n{format_rows([base_row, adv_row])}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks on clean isolated temporary state."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
