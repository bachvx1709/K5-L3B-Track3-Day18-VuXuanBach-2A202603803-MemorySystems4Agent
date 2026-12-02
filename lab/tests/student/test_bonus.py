from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_with_confidence


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _make_bonus_config(tmp_path: Path, confidence_threshold: float):
    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / f"state_{confidence_threshold}",
        compact_threshold_tokens=200,
        compact_keep_messages=2,
        confidence_threshold=confidence_threshold,
        live_mode=False,
    )


def test_b1_confidence_threshold_blocks_tentative_updates(tmp_path: Path) -> None:
    """B1: Compare confidence_threshold=0.0 (before) vs 0.7 (after) on tentative/hedged statements."""

    confirmed = "Mình tên là Minh Quân. Mình đang sống ở Đà Nẵng và làm backend engineer."
    tentative = "Có lẽ mình chuyển sang sống ở Vũng Tàu, chưa chắc lắm. Hình như mình sắp chuyển sang làm data analyst."

    scored_confirmed = extract_profile_updates_with_confidence(confirmed)
    scored_tentative = extract_profile_updates_with_confidence(tentative)
    assert scored_confirmed["location"][1] >= 0.7
    assert scored_tentative["location"][1] < 0.7
    assert scored_tentative["profession"][1] < 0.7

    # Before (threshold=0.0): tentative claim overwrites confirmed location/profession.
    no_thresh_agent = AdvancedAgent(_make_bonus_config(tmp_path, 0.0), force_offline=True)
    no_thresh_agent.reply("quan", "t1", confirmed)
    no_thresh_agent.reply("quan", "t1", tentative)
    ans_before = _norm(no_thresh_agent.reply("quan", "t2", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    assert "vũng tàu" in ans_before
    assert "data analyst" in ans_before

    # After (threshold=0.7): tentative claim is skipped, confirmed facts stay intact.
    thresh_agent = AdvancedAgent(_make_bonus_config(tmp_path, 0.7), force_offline=True)
    thresh_agent.reply("quan", "t1", confirmed)
    res = thresh_agent.reply("quan", "t1", tentative)
    assert "location" in res["skipped_low_confidence"]
    assert "profession" in res["skipped_low_confidence"]

    ans_after = _norm(thresh_agent.reply("quan", "t2", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    assert "đà nẵng" in ans_after
    assert "backend engineer" in ans_after
    assert "vũng tàu" not in ans_after
    assert "data analyst" not in ans_after

    # High-confidence explicit confirmation still updates User.md cleanly.
    thresh_agent.reply("quan", "t1", "Mình chắc chắn chuyển sang sống ở Huế.")
    ans_confirmed = _norm(thresh_agent.reply("quan", "t3", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in ans_confirmed
    assert "đà nẵng" not in ans_confirmed


def test_b2_controlled_memory_decay_recency_and_frequency(tmp_path: Path) -> None:
    """B2: Deterministic decay keeps reinforced facts, prunes stale one-offs, and exposes recall drop risk."""

    agent = AdvancedAgent(_make_bonus_config(tmp_path, 0.7), force_offline=True)

    # Mention core facts + one-off details at step 1
    agent.reply("decay_user", "s1", "Mình tên là Thu Trang. Mình đang sống ở Huế.")
    agent.reply("decay_user", "s1", "Món ăn yêu thích là mì Quảng. Mình nuôi một bé corgi tên Bơ.")
    # Reinforce 'name' twice more so hits('name') == 3 while 'favorite_food' & 'pet' remain hits == 1
    agent.reply("decay_user", "s2", "Mình tên là Thu Trang.")
    agent.reply("decay_user", "s3", "Mình tên là Thu Trang.")

    size_before = agent.memory_file_size("decay_user")
    assert size_before > 0

    # Advance 18 logical steps with half_life_steps=10 and min_retention=0.35:
    # - name (hits=3, age=18): (1 + 0.7) * 0.5^(18/10) ≈ 0.488 >= 0.35 -> KEPT
    # - favorite_food & pet (hits=1, age=20): 1.0 * 0.5^(20/10) = 0.25 < 0.35 -> PRUNED
    agent.advance_step(18)
    pruned = agent.apply_memory_decay("decay_user", half_life_steps=10.0, min_retention=0.35)

    assert "favorite_food" in pruned and "pet" in pruned
    assert "name" not in pruned
    assert agent.memory_file_size("decay_user") < size_before

    # Reinforced fact still recalls; pruned unreinforced facts demonstrate false-forgetting risk.
    ans = _norm(agent.reply("decay_user", "s4", "Mình tên gì, món ăn yêu thích và mình nuôi con gì?")["response"])
    assert "thu trang" in ans
    assert "mì quảng" not in ans
    assert "corgi" not in ans
