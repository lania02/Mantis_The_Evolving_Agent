"""Tests for the research-fish core (no network, no LLM, no DSH).

Run with: python -m pytest tests/test_fish_core.py -q
These cover the parts that fail silently in production: parsing, dedupe, scoring,
the interruption policy, and the message shape.
"""
from __future__ import annotations

import json
from datetime import datetime

from matins import fish_core as core
from matins.fish_core import Item, Place, PolicyCfg, PLACES


def test_html_to_text_drops_scripts_and_keeps_words():
    html = "<div><script>var x=1</script><p>hello&nbsp;world</p></div>"
    out = core.html_to_text(html)
    assert "var x" not in out
    assert "hello world" in out


def test_github_trending_parser_builds_absolute_urls():
    html = '<h2><a href="/openai/gpt"> openai / gpt </a></h2>'
    items = core.parse_github_trending(html, place=PLACES["github_trending"])
    assert items[0].url == "https://github.com/openai/gpt"
    assert items[0].title == "openai/gpt"


def test_reddit_json_parser_keeps_title_and_permalink():
    payload = json.dumps({"data": {"children": [{"data": {
        "title": "Why does X fail?", "permalink": "/r/MachineLearning/x", "selftext": "s"}}]}})
    items = core.parse_reddit_json(payload, place=PLACES["reddit_ml"])
    assert items[0].title == "Why does X fail?"
    assert items[0].url.endswith("/r/MachineLearning/x")


def test_arxiv_atom_parser_uses_entry_id():
    atom = ("<entry><title>A paper</title><id>http://arxiv.org/abs/1</id>"
            "<summary>abs</summary></entry>")
    items = core.parse_arxiv_atom(atom, place=PLACES["arxiv_new"])
    assert items[0].url == "http://arxiv.org/abs/1"


def test_parser_failure_is_fail_open():
    assert core.parse_payload(PLACES["reddit_ml"], "not json") == []


def test_dedupe_uses_url_or_title():
    a = Item(title="t", url="https://a", source="s")
    b = Item(title="t", url="https://a", source="s")
    seen: set[str] = set()
    assert len(core.dedupe_against([a, b], seen)) == 1


def test_fit_score_ranks_on_topic_above_off_topic():
    direction = core.tokens("diffusion models for protein backbone design")
    on = Item(title="Diffusion for protein design", url="u1", source="X")
    off = Item(title="Marketing attribution at scale", url="u2", source="X")
    assert core.fit_score(on, direction) > core.fit_score(off, direction)


def test_focus_phrases_outrank_generic_token_overlap():
    direction = core.tokens("weak verifiers multi-agent governance evolutionary policy search")
    phrases = ["multivariate Hawkes process", "quality-diversity evolutionary"]
    on = Item(title="A Multivariate Hawkes Process Model of Trust", url="u1", source="arxiv")
    generic = Item(title="Multi-Agent Path Finding for Warehouse Robots", url="u2", source="arxiv")
    s_on = core.fit_score(on, direction, weight=0.9, focus_phrases=phrases)
    s_generic = core.fit_score(generic, direction, weight=0.9, focus_phrases=phrases)
    assert s_on > s_generic, (s_on, s_generic)


def test_ensure_link_appends_missing_url_and_respects_budget():
    body = "老师，今天看到一篇讲信任动力学的稿子，和我们那条 Hawkes 线撞上了。要不要我对一遍？"
    out = core.ensure_link(body, "https://openreview.net/forum?id=abc", max_chars=420)
    assert out.endswith("https://openreview.net/forum?id=abc")
    assert len(out) <= 420

    # already-linked text is left alone
    linked = body + " 链接：https://x.com/a"
    assert core.ensure_link(linked, "https://x.com/a") == linked


def test_ensure_link_truncates_body_to_make_room():
    long_body = "很长的一段判断。" * 60 + "要不要试？"
    out = core.ensure_link(long_body, "https://example.com/paper/123", max_chars=200)
    assert "https://example.com/paper/123" in out
    assert len(out) <= 200


def test_quiet_hours_use_wall_clock_not_utc():
    """Guard for a real bug: judging quiet hours on a UTC datetime inverts them at UTC+8
    -- muted through the whole working day, pinging at 03:00 local."""
    from datetime import timezone as tz

    p = PolicyCfg(quiet_start_hour=23, quiet_end_hour=8)
    local_3am = datetime(2026, 11, 13, 3, 0).astimezone()
    assert core.in_quiet_hours(local_3am, p) is True

    # the only thing the policy is allowed to look at is the datetime's own hour field:
    # callers must hand it local time, and cmd_tick/cmd_inbox/cmd_status now do.
    utc_3am = datetime(2026, 11, 13, 3, 0, tzinfo=tz.utc)
    assert core.in_quiet_hours(utc_3am, p) == (utc_3am.hour >= 23 or utc_3am.hour < 8)


def test_quiet_hours_wrap_midnight():
    p = PolicyCfg(quiet_start_hour=23, quiet_end_hour=8)
    assert core.in_quiet_hours(datetime(2026, 11, 4, 23, 30), p)
    assert core.in_quiet_hours(datetime(2026, 11, 4, 3, 0), p)
    assert not core.in_quiet_hours(datetime(2026, 11, 4, 8, 0), p)
    assert not core.in_quiet_hours(datetime(2026, 11, 4, 14, 0), p)


def test_budget_and_gap_block_pings():
    p = PolicyCfg(max_per_day=2, min_gap_minutes=60)
    now = datetime(2026, 11, 4, 12, 0)
    state = {"pings": [], "ignored_streak": 0}
    assert core.may_ping(state, now, p)[0]
    state["pings"] = [{"ts": "2026-11-04T09:00:00"}, {"ts": "2026-11-04T11:30:00"}]
    assert core.may_ping(state, now, p) == (False, "daily_budget")


def test_three_ignored_streak_triggers_backoff():
    p = PolicyCfg(back_off_after_ignored=3, back_off_hours=24)
    now = datetime(2026, 11, 4, 12, 0)
    state = {"pings": [], "ignored_streak": 3}
    core.apply_backoff(state, now, p)
    assert core.may_ping(state, now, p) == (False, "backed_off")
    assert core.may_ping(state, datetime(2026, 11, 5, 13, 0), p)[0]


def test_sanitize_keeps_one_question_and_no_bullets():
    msg = core.sanitize_message("- a\n- b\n你觉得 A 好还是 B 好？要不要下周做？", max_chars=200)
    assert "- " not in msg
    assert msg.count("？") == 1


def test_sanitize_does_not_mistake_url_query_for_question():
    msg = core.sanitize_message("看到 https://x.com/a?id=7 这篇。要不要我对一遍？", max_chars=400)
    assert "id=7" in msg and msg.endswith("？")


def test_sanitize_truncates_on_sentence_boundary():
    msg = core.sanitize_message("很长。" * 200 + "要不要做？", max_chars=100)
    assert len(msg) <= 100
    assert msg.endswith("。")


def test_render_notes_includes_link_and_question_tag():
    it = Item(title="T", url="https://u", source="S", why="w", tags=["q:要不要试"], score=0.5)
    md = core.render_notes("2026-11-04", [it], direction="扩散")
    assert "https://u" in md and "可以问：要不要试" in md and "0.50" in md


def test_queue_roundtrip():
    import shutil
    from pathlib import Path

    root = Path("./.tmp_fish_queue")
    shutil.rmtree(root, ignore_errors=True)
    try:
        job = {"id": "j1", "place": "P", "url": "u", "ask": "a"}
        core.write_job(root, job)
        assert core.read_jobs(root)[0]["id"] == "j1"
        core.retire_job(root, "j1")
        assert core.read_jobs(root) == []
        assert (root / "data" / "fish" / "queue" / "done" / "j1.json").exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_items_from_result_skips_empty_rows():
    result = {"fetched_at": "now", "items": [
        {"title": "ok", "url": "u"}, {"title": "", "url": ""}, "junk"]}
    items = core.items_from_result(result, place_name="P")
    assert len(items) == 1 and items[0].source == "P"


def test_custom_place_constructs():
    p = Place(name="lab", url="https://l", backend="queue", why="w",
              cadence_days=7, weight=0.8, ask="a")
    assert p.backend == "queue"
