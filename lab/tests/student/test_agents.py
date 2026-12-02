from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config pointing `state_dir` into `tmp_path` with low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, measured in bytes, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written_path = store.write_text("alice", "Đà Nẵng và Đà Nẵng\n")
    store.write_text("bob", "Hải Phòng\n")

    assert written_path == store.path_for("alice")
    assert store.read_text("alice") == "Đà Nẵng và Đà Nẵng\n"
    assert store.edit_text("alice", "Đà Nẵng", "Đà Lạt") is True
    assert store.read_text("alice") == "Đà Lạt và Đà Nẵng\n"
    assert store.edit_text("alice", "không có chuỗi này", "x") is False
    assert store.read_text("bob") == "Hải Phòng\n"
    assert store.file_size("alice") == len("Đà Lạt và Đà Nẵng\n".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, preserve recent order, and retain early facts."""

    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)
    manager.append("long_t", "user", "Mình tên là Minh Thư.")
    for idx in range(8):
        manager.append(
            "long_t",
            "user",
            f"Đoạn ghi chú kỹ thuật dài về bộ nhớ agent phần {idx}. " * 8,
        )
    manager.append("long_t", "user", "tin nhắn gần nhất số 1")
    manager.append("long_t", "assistant", "tin nhắn gần nhất số 2")

    ctx = manager.context("long_t")
    assert manager.compaction_count("long_t") >= 2
    assert ctx["compactions"] == manager.compaction_count("long_t")
    assert ctx["messages"] == [
        {"role": "user", "content": "tin nhắn gần nhất số 1"},
        {"role": "assistant", "content": "tin nhắn gần nhất số 2"},
    ]
    assert "minh thư" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("other_t") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls across fresh threads and restarted instances, while BaselineAgent forgets."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Bảo Ngọc. Mình đang sống ở Đà Lạt và làm data scientist."
    base.reply("ngoc", "session_1", intro)
    adv.reply("ngoc", "session_1", intro)

    # Baseline remembers inside the same thread, but forgets on a fresh thread.
    same_thread = _norm(base.reply("ngoc", "session_1", "Mình tên gì?")["response"])
    fresh_base = _norm(base.reply("ngoc", "session_2", "Mình tên gì và ở đâu?")["response"])
    assert "bảo ngọc" in same_thread
    assert "bảo ngọc" not in fresh_base
    assert base.memory_file_size("ngoc") == 0

    # New AdvancedAgent instance reading the same state_dir still recalls persisted User.md facts.
    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    fresh_adv = _norm(
        restarted_adv.reply("ngoc", "session_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"]
    )
    assert "bảo ngọc" in fresh_adv
    assert "đà lạt" in fresh_adv
    assert "data scientist" in fresh_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt load of BaselineAgent vs AdvancedAgent on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        payload = f"Bối cảnh hệ thống phân tán và kiểm thử bộ nhớ dài lượt {idx}. " * 8
        base.reply("stress_user", "long_thread", payload)
        adv.reply("stress_user", "long_thread", payload)

    assert adv.compaction_count("long_thread") > 0
    assert base.compaction_count("long_thread") == 0
    assert 0 < adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")


def test_outside_dataset_correction_noise_and_isolation(tmp_path: Path) -> None:
    """Verify correction, meeting/joke noise filtering, and user isolation on unseen names/cities."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u1", "shared_tid", "Mình tên là Hoàng Nam. Mình sống ở Hải Phòng và làm kỹ sư phần mềm.")
    agent.reply("u1", "shared_tid", "Mình không còn ở Hải Phòng, giờ chuyển sang sống ở Cần Thơ.")
    agent.reply("u1", "shared_tid", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u1", "shared_tid", "Product manager chỉ là câu đùa, nghề của mình vẫn là kỹ sư phần mềm.")
    agent.reply("u1", "shared_tid", "Mình có ở Hải Phòng không?")

    agent.reply("u2", "shared_tid", "Mình tên là Thu Hà. Mình đang ở Nha Trang.")

    ans_u1 = _norm(agent.reply("u1", "verify_u1", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "hoàng nam" in ans_u1
    assert "cần thơ" in ans_u1
    assert "kỹ sư phần mềm" in ans_u1
    assert "hải phòng" not in ans_u1
    assert "tokyo" not in ans_u1
    assert "product manager" not in ans_u1
    assert "thu hà" not in ans_u1
