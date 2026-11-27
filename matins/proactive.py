"""`matins ping` -- the mouth lane: a PhD student who comes by to ask a question.

Matins already produces a *digest*: four ideas, once a morning, fairly long. That is
a report. What the owner asked for is a person: someone who notices something during
the day, forms a view, and comes over with one concrete question -- then takes no for
an answer and stops talking.

So this module owns the interruption budget, not the content:

  * one thing, one judgement, one question per message (enforced, not requested);
  * <= max_per_day, >= min_gap_minutes apart, never inside quiet hours;
  * three unanswered pings in a row -> back off for a day (it noticed you were busy);
  * every ping carries a link, so the advisor can check it in ten seconds;
  * replies are classified and fed back as taste signal.

Commands:
  matins ping tick     decide whether to speak now, and speak (idempotent, cron-able)
  matins ping inbox    pull replies, classify them, calm the backoff down
  matins ping status   budget, streak, last ping
  matins ping say ...  manual send, for testing the voice without the LLM
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import fish_core as core
from .fish_core import Item, PolicyCfg
from .roam import (
    FishCfg, _utf8_stdout, all_places, direction_text, llm_generate,
    load_fish_config, load_today_items, root_path,
)

logger = logging.getLogger("matins.ping")

PING_PROMPT = """你在给一位研究者（你的导师）发一条消息。你不是助理，不是客服，是他门下的博士生。

导师的研究方向：
{direction}

你今天在外面看到的东西：
来源：{source}
标题：{title}
摘要：{summary}
你的判断：{why}
链接：{url}

{history}

写这条消息。硬性要求：
1. 只讲这一件事，不要列举，不要小标题，不要寒暄，不要说"希望对您有帮助"。
2. 先说结论或判断（你为什么觉得值得他花 30 秒），再给依据，最后只问一个问题。
3. 那个问题必须是他在手机上就能回答的：二选一、要不要、或者"我下周做个两页的可行性"。
4. 不确定就说不确定（"我没读全文""这只是摘要"），不要装懂，不要吹。
5. 不要恭维。不要用"很棒""颠覆""重磅"这类词。
6. 中文，180 字以内，一段话。

只输出消息正文，不要引号，不要解释。"""

FOLLOWUP_PROMPT = """你是导师门下的博士生。你 {hours} 小时前问过他这个问题：

{previous}

他还没回。现在你又看到一条相关的：

来源：{source}
标题：{title}
摘要：{summary}
链接：{url}

再发一条。要求：
1. 不要重复上次的问题，不要催（不说"您看到了吗"）。
2. 用新证据把上次的问题往前推一步，或者干脆改问一个更小的、更好回答的问题。
3. 如果他上次没回是因为太忙，这条要让他 10 秒就能判断要不要理。
4. 中文，150 字以内，一段话，只问一个问题。只输出正文。"""


# --------------------------------------------------------------------------- state

def ping_state_path(root: Path) -> Path:
    return root / "data" / "fish" / "ping_state.json"


def load_state(root: Path) -> dict:
    p = ping_state_path(root)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "version": 1,
        "pings": [],
        "ignored_streak": 0,
        "last_ping_ts": None,
        "last_update_id": None,
        "pending": None,
    }


def save_state(root: Path, state: dict) -> None:
    p = ping_state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- compose

def _history_hint(state: dict) -> str:
    pings = state.get("pings") or []
    if not pings:
        return "（这是你第一次找他。）"
    last = pings[-1]
    when = last.get("ts", "")[:16].replace("T", " ")
    answered = "他回你了" if last.get("replied") else "他没回"
    return f"上次你 {when} 发给他的那条（{last.get('kind', '')}），{answered}。别重复它。"


def _fallback_text(item: Item, direction: str) -> str:
    if item.why:
        why = item.why
    elif item.summary:
        why = item.summary[:80].rstrip() + "…"
    else:
        why = "我只扫到标题，还没细看"
    return (
        f"老师，今天在 {item.source} 看到《{item.title}》。{why}"
        f"链接：{item.url}。要不要我花半天把它的方法和我们手上的东西对一遍？"
    )


def persona_text(cfg, fish: FishCfg) -> str:
    """The persona file is the single source of truth for voice; code only enforces shape."""
    path = root_path(cfg) / getattr(fish, "persona_file", "prompts/fish_persona.md")
    if not path.exists():
        return ""
    try:
        raw = path.read_text(encoding="utf-8").lstrip("\ufeff")
    except OSError:
        return ""
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        raw = parts[2] if len(parts) == 3 else raw
    return raw.strip()[:2500]


def compose(cfg, fish: FishCfg, state: dict, item: Item, *, direction: str, llm: bool) -> str:
    if not llm:
        return _fallback_text(item, direction)

    prompt = PING_PROMPT.format(
        direction=direction[:1500] or "(未填写)",
        source=item.source,
        title=item.title,
        summary=(item.summary or "")[:500],
        why=item.why or "(你没写判断，那就诚实说只是扫到)",
        url=item.url,
        history=_history_hint(state),
    )
    persona = persona_text(cfg, fish)
    if persona:
        prompt = f"【人格约束】\n{persona}\n\n【这次要写的】\n{prompt}"
    raw = llm_generate(cfg, prompt, temperature=0.5, fish=fish)
    if not raw:
        logger.warning("compose failed; using template")
        return _fallback_text(item, direction)
    return raw.strip()


def compose_followup(cfg, fish: FishCfg, state: dict, item: Item, *, llm: bool) -> str:
    pending = state.get("pending") or {}
    hours = 24
    prev = pending.get("text") or "(上次的问题)"
    if not llm:
        return (
            f"上次问你的那个事，我又看到一条相关的：《{item.title}》。"
            f"{item.why or item.summary[:60]}。要不要我把它和上次那个想法并成一个小实验？"
        )
    persona = persona_text(cfg, fish)
    prompt = FOLLOWUP_PROMPT.format(
        hours=hours, previous=prev[:600],
        source=item.source, title=item.title,
        summary=(item.summary or "")[:400], url=item.url,
    )
    if persona:
        prompt = f"【人格约束】\n{persona}\n\n【这次要写的】\n{prompt}"
    raw = llm_generate(cfg, prompt, temperature=0.5, fish=fish)
    if raw:
        return raw.strip()
    return (
        f"上次问你的那个事，我又看到一条相关的：《{item.title}》。要不要我并成一个小实验？"
    )


# --------------------------------------------------------------------------- tick

def _pick_candidate(root: Path, state: dict, fish: FishCfg, places) -> tuple[str, Item | None]:
    """Decide what (if anything) is worth a ping. Returns (kind, item)."""
    items = load_today_items(root)
    if not items:                        # nothing fetched yet today -> look at yesterday
        yday = (datetime.now() - timedelta(days=1)).date().isoformat()
        items = load_today_items(root, day=yday)

    pinged = {p.get("key") for p in (state.get("pings") or [])}
    candidates = [i for i in items if i.key() not in pinged and i.score >= fish.policy.min_score]
    candidates.sort(key=lambda i: -i.score)

    pending = state.get("pending") or {}
    unanswered = bool(pending) and not pending.get("replied")
    followups = int(pending.get("followups", 0))
    if unanswered and followups < fish.policy.max_followups and candidates:
        return "followup", candidates[0]
    if candidates:
        return "field", candidates[0]
    return "none", None


def cmd_tick(args, cfg, fish: FishCfg, places) -> int:
    root = root_path(cfg)
    state = load_state(root)
    # LOCAL time, not UTC: quiet hours are the owner's wall clock. Judging 23:00-08:00 in
    # UTC silently inverts them (SGT = UTC+8 would mute the whole working day and ping at 3am).
    now = datetime.now().astimezone()
    pol = fish.policy

    ok, reason = core.may_ping(state, now, pol)
    if not ok:
        print(f"quiet: {reason}")
        return 0

    kind, item = _pick_candidate(root, state, fish, places)
    if kind == "none" or item is None:
        print("nothing worth interrupting for")
        return 0

    direction = direction_text(cfg, fish)
    llm = not args.no_llm
    text = compose(cfg, fish, state, item, direction=direction, llm=llm) if kind == "field" \
        else compose_followup(cfg, fish, state, item, llm=llm)
    text = core.sanitize_message(text, max_chars=pol.max_chars)
    text = core.ensure_link(text, item.url, max_chars=pol.max_chars)

    if args.dry_run:
        print("---- dry run ----")
        print(text)
        print(f"---- {len(text)} chars, kind={kind}, score={item.score:.2f} ----")
        return 0

    provider = _messaging(cfg)
    if provider is None:
        print("messaging channel is 'none' -- printing instead")
        print(text)
        return 2
    try:
        msg_id = provider.send(text)
    except Exception as exc:
        logger.error("send failed: %s", exc)
        return 1

    core.record_ping(state, ts=now.isoformat(timespec="seconds"), kind=kind, key=item.key(), text=text)
    if kind == "followup":
        state["pending"] = {**(state.get("pending") or {}), "followups": int((state.get("pending") or {}).get("followups", 0)) + 1}
    else:
        state["pending"] = {"key": item.key(), "title": item.title, "text": text,
                            "ts": now.isoformat(timespec="seconds"), "followups": 0, "replied": False}
    save_state(root, state)
    print(f"sent ({kind}, {len(text)} chars, message_id={msg_id})")
    return 0


def _messaging(cfg):
    from .providers.messaging.base import get_messaging_provider

    return get_messaging_provider(cfg)


# --------------------------------------------------------------------------- inbox

_ACCEPT = ("可以", "好", "做", "试试", "行", "1", "同意", "yes", "ok", "go")
_DECLINE = ("不", "先放", "没空", "算了", "2", "no", "skip", "以后")
_DIG = ("细看", "详情", "dig", "展开", "全文")


def classify_reply(text: str) -> str:
    t = (text or "").strip().lower()
    if any(k in t for k in _DIG):
        return "dig"
    if t in ("1", "2"):
        return "accept" if t == "1" else "decline"
    if any(k in t for k in _DECLINE):
        return "decline"
    if any(k in t for k in _ACCEPT):
        return "accept"
    return "free"


def cmd_inbox(args, cfg, fish: FishCfg, places) -> int:
    root = root_path(cfg)
    state = load_state(root)
    provider = _messaging(cfg)
    if provider is None:
        print("messaging channel is 'none'")
        return 2

    try:
        replies = provider.fetch_replies(state.get("last_update_id"))
    except Exception as exc:
        logger.error("fetch_replies failed: %s", exc)
        return 1

    if not replies:
        print("no new replies")
        return 0

    inbox = root / "data" / "fish" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    day = datetime.now().date().isoformat()
    path = inbox / f"{day}.jsonl"

    with path.open("a", encoding="utf-8") as fh:
        for r in replies:
            intent = classify_reply(r.get("text", ""))
            fh.write(json.dumps({"ts": r.get("ts"), "text": r.get("text"), "intent": intent},
                                ensure_ascii=False) + "\n")
            print(f"[{intent}] {r.get('text', '')[:80]}")
            if intent in ("accept", "decline", "free"):
                core.register_reply(state, replied=True)
            if intent == "decline":
                _soft_negative(root, r.get("text", ""))
            state["last_update_id"] = r.get("update_id") or state.get("last_update_id")

    core.apply_backoff(state, datetime.now().astimezone(), fish.policy)
    save_state(root, state)
    return 0


def _soft_negative(root: Path, text: str) -> None:
    """Record a 'not now' as a negative taste signal instead of throwing it away."""
    p = root / "data" / "fish" / "taste_signals.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "negative", "text": text,
                             "ts": core.now_iso()}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- cli

def cmd_status(args, cfg, fish: FishCfg, places) -> int:
    root = root_path(cfg)
    state = load_state(root)
    now = datetime.now().astimezone()
    today = now.date().isoformat()
    sent = [p for p in (state.get("pings") or []) if str(p.get("ts", "")).startswith(today)]
    ok, reason = core.may_ping(state, now, fish.policy)
    print(f"today: {len(sent)}/{fish.policy.max_per_day} pings")
    print(f"may ping now: {ok} ({reason})")
    print(f"ignored streak: {state.get('ignored_streak', 0)}")
    print(f"muted until: {state.get('muted_until') or '-'}")
    last = state.get("last_ping_ts") or "-"
    print(f"last ping: {last}")
    pending = state.get("pending") or {}
    if pending:
        print(f"pending: {pending.get('title', '')[:60]} (followups={pending.get('followups', 0)})")
    return 0


def cmd_say(args, cfg, fish: FishCfg, places) -> int:
    text = core.sanitize_message(args.text, max_chars=fish.policy.max_chars)
    provider = _messaging(cfg)
    if provider is None:
        print(text)
        return 0
    if args.dry_run:
        print(text)
        return 0
    print(provider.send(text))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="matins ping", description="proactive advisor pings")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tick", help="decide and (maybe) send one message")
    t.add_argument("--dry-run", action="store_true")
    t.add_argument("--no-llm", action="store_true")
    sub.add_parser("inbox", help="pull and classify replies")
    sub.add_parser("status", help="budget and backoff state")
    s = sub.add_parser("say", help="manual send")
    s.add_argument("text")
    s.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    cfg, fish = load_fish_config(args.config)
    places = all_places(fish)
    return {
        "tick": cmd_tick,
        "inbox": cmd_inbox,
        "status": cmd_status,
        "say": cmd_say,
    }[args.cmd](args, cfg, fish, places)


if __name__ == "__main__":
    sys.exit(main())
