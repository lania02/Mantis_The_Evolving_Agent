"""Research-fish core: pure logic, zero project imports.

This module is deliberately dependency-free (stdlib only) so it can be unit-tested
and reasoned about without a configured DSH host, a Telegram token, or an LLM key.
`roam.py` and `proactive.py` are the thin adapters that add httpx / the Matins
providers on top.

Three jobs live here:

1. PLACES  -- where a research fish goes for a walk, and which transport each place
              needs (`http` = fetch it ourselves, `queue` = hand it to DSH's real
              browser because it is login-walled or JS-rendered).
2. PARSERS -- turn whatever came back (HTML, GitHub trending, Reddit JSON, or the
              JSON that DSH wrote back) into `Item`s.
3. POLICY  -- when a PhD student is allowed to interrupt their advisor, and what
              shape the interruption must take.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from html import unescape
from pathlib import Path

# --------------------------------------------------------------------------- places

@dataclass(frozen=True)
class Place:
    """One place to visit.

    backend:
        "http"  -- we can fetch it directly (public HTML/JSON). Cheap, no login.
        "queue" -- it needs the user's logged-in browser (X, B站, OpenReview,
                   小红书, 课题组主页 with JS). DSH drains the queue with
                   dsh-chrome-use, then writes results back.
    cadence_days: how often this place is worth visiting (1 = daily).
    weight: how much a find here is worth relative to other places (0..1).
    ask: what to extract -- carried into the queue job and into the DSH skill.
    """

    name: str
    url: str
    backend: str
    why: str
    cadence_days: int = 1
    weight: float = 0.6
    ask: str = ""
    parser: str = "generic_text"
    weekday: int | None = None   # 0=Mon .. 6=Sun, None = any day


# The default field-trip list. Deliberately small: a fish that visits 30 places
# brings back 30 things to read, which is the same as bringing back nothing.
PLACES: dict[str, Place] = {
    "hf_daily": Place(
        name="HF Daily Papers",
        url="https://huggingface.co/papers",
        backend="http",
        parser="hf_papers",
        weight=0.9,
        why="社区当天投票出来的论文，比 arXiv 全量更早筛过一轮",
        ask="列出今天得票最高的 8 篇，给出标题、链接、一句话贡献",
    ),
    "github_trending": Place(
        name="GitHub Trending",
        url="https://github.com/trending?since=daily",
        backend="http",
        parser="github_trending",
        weight=0.5,
        why="工程侧已经在动的东西，往往比论文早 6-12 个月",
        ask="列出今天涨星最快的 8 个仓库，给出名字、链接、一句话说明",
    ),
    "reddit_ml": Place(
        name="r/MachineLearning",
        url="https://www.reddit.com/r/MachineLearning/top.json?t=day&limit=25",
        backend="http",
        parser="reddit_json",
        weight=0.55,
        why="研究者的抱怨和争论里藏着真实痛点，比摘要更诚实",
        ask="挑出今天最值得看的 8 个帖子，给出标题、链接、一句话在争什么",
    ),
    "arxiv_new": Place(
        name="arXiv new (cs.LG/cs.CL/cs.AI)",
        url=(
            "http://export.arxiv.org/api/query?"
            "search_query=cat:cs.LG+OR+cat:cs.CL+OR+cat:cs.AI"
            "&sortBy=submittedDate&sortOrder=descending&max_results=40"
        ),
        backend="http",
        parser="arxiv_atom",
        weight=0.7,
        why="官方口径的新投稿；和 HF 票数互补（一个看量，一个看共识）",
        ask="按提交时间取最新 10 篇，给出标题、链接、一句话",
    ),
    "x_list": Place(
        name="X / Twitter list",
        url="https://x.com/i/lists/0000000000000000000",   # 换成自己的 list id
        backend="queue",
        weight=0.85,
        cadence_days=1,
        why="半成品想法最先出现在这里，比任何检索都早",
        ask=(
            "只看最近 24 小时、只保留与研究者的方向相关的 5-8 条；"
            "每条给出作者、链接、原话要点；忽略转发和营销"
        ),
    ),
    "bili_follow": Place(
        name="B站 关注/动态",
        url="https://t.bilibili.com/",
        backend="queue",
        weight=0.4,
        cadence_days=3,
        why="中文社区的科普和工程落地信号，英文源里看不到",
        ask="只看关注的人最近 3 天的动态，挑 3-5 条有信息量的，给出 BV 号/链接和一句话",
    ),
    "openreview": Place(
        name="OpenReview 投稿列表",
        url="https://openreview.net/group?id=ICLR.cc/2026/Conference",
        backend="queue",
        weight=0.75,
        cadence_days=7,
        why="审稿中的东西还没进 arXiv，能提前半个学期看到风向",
        ask="按评分排序取前 10 篇，给出标题、链接、当前均分、一句话",
    ),
    "lab_pages": Place(
        name="对标课题组 news",
        url="",   # 填 2-3 个你真正在意的组
        backend="queue",
        weight=0.8,
        cadence_days=7,
        why="他们下一步要做什么，通常先写在自己主页上",
        ask="列出最近一个月的新论文/新项目，给出标题、链接、一句话",
    ),
}

# --------------------------------------------------------------------------- items

@dataclass
class Item:
    title: str
    url: str
    source: str                 # place name
    summary: str = ""
    why: str = ""               # DSH's one-line "why this matters"
    tags: list[str] = field(default_factory=list)
    fetched_at: str = ""
    score: float = 0.0

    def key(self) -> str:
        basis = (self.url or self.title).strip().lower()
        return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- parsers

_TAG_RE = re.compile(r"(?s)<[^>]+>")
_BLOCK_RE = re.compile(r"(?i)</(p|div|li|h[1-6]|tr|article|section)>")


def html_to_text(html: str, *, limit: int = 12000) -> str:
    """Crude but dependency-free HTML -> readable text."""
    if not html:
        return ""
    html = re.sub(r"(?is)<(script|style|noscript|svg|template)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<!--.*?-->", " ", html)
    html = re.sub(r"(?i)<br\s*/?>", "\n", html)
    html = _BLOCK_RE.sub("\n", html)
    text = unescape(_TAG_RE.sub(" ", html))
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()[:limit]


def html_title(html: str) -> str:
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html or "")
    return html_to_text(unescape(m.group(1))).strip() if m else ""


def parse_hf_papers(html: str, *, place: Place) -> list[Item]:
    """HF renders each paper as several anchors to the same /papers/<id>; only one of
    them holds the title (others hold '7 authors', vote counts, or are empty). Group by
    id and keep the most title-like text."""
    best: dict[str, str] = {}
    for m in re.finditer(
        r'(?is)<a[^>]+href="(/papers/(\d{4}\.\d{4,5}))"[^>]*>(.*?)</a>', html or ""
    ):
        pid = m.group(2)
        text = " ".join(html_to_text(m.group(3)).split())
        if not (12 <= len(text) <= 300):
            continue
        if re.fullmatch(r"\d+\s+authors?", text):
            continue
        prev = best.get(pid)
        if prev is None or len(text) > len(prev):
            best[pid] = text
    out = [
        Item(title=t[:180], url=f"https://huggingface.co/papers/{pid}", source=place.name)
        for pid, t in best.items()
    ]
    return out[:12]


def parse_github_trending(html: str, *, place: Place) -> list[Item]:
    out: list[Item] = []
    for m in re.finditer(
        r'(?is)<h2[^>]*>\s*<a[^>]+href="(/[^"/]+/[^"/]+)"[^>]*>(.*?)</a>', html or ""
    ):
        href = "https://github.com" + m.group(1)
        name = re.sub(r"\s+", "", html_to_text(m.group(2)))
        if not name:
            continue
        out.append(Item(title=name, url=href, source=place.name))
        if len(out) >= 12:
            break
    return out


def parse_reddit_json(text: str, *, place: Place) -> list[Item]:
    try:
        data = json.loads(text)
    except Exception:
        return []
    out: list[Item] = []
    for child in (data.get("data") or {}).get("children") or []:
        d = child.get("data") or {}
        title = (d.get("title") or "").strip()
        if not title:
            continue
        link = "https://www.reddit.com" + (d.get("permalink") or "")
        out.append(
            Item(
                title=title,
                url=link,
                source=place.name,
                summary=(d.get("selftext") or "")[:400],
                tags=["reddit"],
            )
        )
    return out


def parse_arxiv_atom(text: str, *, place: Place) -> list[Item]:
    out: list[Item] = []
    for m in re.finditer(r"(?is)<entry>(.*?)</entry>", text or ""):
        block = m.group(1)
        title = html_to_text(re.search(r"(?is)<title>(.*?)</title>", block).group(1)).strip() \
            if re.search(r"(?is)<title>(.*?)</title>", block) else ""
        link_m = re.search(r'(?is)<id>(http://arxiv\.org/abs/[^<]+)</id>', block)
        summary_m = re.search(r"(?is)<summary>(.*?)</summary>", block)
        if not title:
            continue
        out.append(
            Item(
                title=re.sub(r"\s+", " ", title),
                url=link_m.group(1).strip() if link_m else place.url,
                source=place.name,
                summary=html_to_text(summary_m.group(1))[:400] if summary_m else "",
                tags=["arxiv"],
            )
        )
        if len(out) >= 12:
            break
    return out


def parse_generic_text(text: str, *, place: Place, url: str = "") -> list[Item]:
    """A whole page as one item. Used for blog posts / lab news pages."""
    body = html_to_text(text) if "<" in (text or "")[:200] else (text or "")
    if len(body) < 40:
        return []
    return [
        Item(
            title=html_title(text) or place.name,
            url=url or place.url,
            source=place.name,
            summary=body[:600],
        )
    ]


PARSERS = {
    "hf_papers": parse_hf_papers,
    "github_trending": parse_github_trending,
    "reddit_json": parse_reddit_json,
    "arxiv_atom": parse_arxiv_atom,
    "generic_text": parse_generic_text,
}


def parse_payload(place: Place, body: str, *, url: str = "") -> list[Item]:
    fn = PARSERS.get(place.parser, parse_generic_text)
    try:
        items = fn(body, place=place, url=url) if place.parser == "generic_text" else fn(body, place=place)
    except TypeError:
        items = fn(body, place=place)
    except Exception:
        return []
    for it in items:
        it.fetched_at = it.fetched_at or now_iso()
    return items


# --------------------------------------------------------------------------- queue io

def queue_dir(root: Path) -> Path:
    return root / "data" / "fish" / "queue"


def results_dir(root: Path) -> Path:
    return root / "data" / "fish" / "results"


def items_dir(root: Path) -> Path:
    return root / "data" / "fish" / "items"


def notes_dir(root: Path) -> Path:
    return root / "data" / "fish" / "notes"


def state_path(root: Path) -> Path:
    return root / "data" / "fish" / "state.json"


def _ensure(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def write_job(root: Path, job: dict) -> Path:
    _ensure(queue_dir(root))
    path = queue_dir(root) / f"{job['id']}.json"
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_jobs(root: Path) -> list[dict]:
    d = queue_dir(root)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def read_results(root: Path) -> list[dict]:
    d = results_dir(root)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data.setdefault("id", p.stem)
            out.append(data)
        except Exception:
            continue
    return out


def retire_job(root: Path, job_id: str) -> None:
    src = queue_dir(root) / f"{job_id}.json"
    done = queue_dir(root) / "done"
    if src.exists():
        _ensure(done)
        try:
            src.replace(done / src.name)
        except OSError:
            pass


def items_from_result(result: dict, *, place_name: str) -> list[Item]:
    out: list[Item] = []
    for raw in result.get("items") or []:
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title") or "").strip()
        url = str(raw.get("url") or "").strip()
        if not title and not url:
            continue
        out.append(
            Item(
                title=title or url,
                url=url,
                source=str(raw.get("source") or place_name),
                summary=str(raw.get("summary") or "")[:600],
                why=str(raw.get("why") or "")[:300],
                tags=[str(t) for t in (raw.get("tags") or [])][:6],
                fetched_at=str(result.get("fetched_at") or now_iso()),
            )
        )
    return out


# --------------------------------------------------------------------------- scoring

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]{2,}")

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "are", "was",
    "our", "you", "but", "not", "can", "how", "why", "what", "when", "论文", "我们",
    "一个", "这个", "可以", "以及", "进行", "通过", "问题", "方法",
}


def tokens(text: str) -> set[str]:
    s = text or ""
    out = {w.lower() for w in _WORD_RE.findall(s)}
    out |= set(_CJK_RE.findall(s))
    return {t for t in out if t not in _STOP}


def strip_html_comments(text: str) -> str:
    """The interest seed carries instruction comments (<!-- ... -->); they are prose
    about how to read the file, not research direction. Drop them before anything
    tokenizes or renders the file."""
    return re.sub(r"(?s)<!--.*?-->", "\n", text or "")


def _norm_phrase(text: str) -> str:
    return re.sub(r"[-_]+", " ", (text or "").lower()).strip()


def fit_score(
    item: Item,
    direction_tokens: set[str],
    *,
    weight: float = 0.6,
    focus_tokens: set[str] | None = None,
    focus_phrases: list[str] | None = None,
) -> float:
    """How much of THIS item's vocabulary is already the owner's vocabulary.

    Two changes from a naive overlap, both forced by real output:
    * normalize by the ITEM's token count (precision), not the direction's size --
      a 79-line seed otherwise drowns every paper into the same 0.4-0.6 band;
    * score the title separately: title terms are the author's own topic labels,
      while abstracts are full of generic ML words that match any seed.

    `focus_tokens` is the owner's own curated query list (retrieval.sources). Prose
    direction matches "model", "policy", "systems" for everything; a paper that hits
    none of the six curated phrases is probably adjacent hype, so it gets damped
    rather than deleted (damping keeps the occasional genuine surprise alive).
    """
    if not direction_tokens:
        return round(0.25 * weight, 4)

    title_t = tokens(item.title)
    body_t = tokens(" ".join([item.summary, " ".join(item.tags)]))

    def hit(tset: set[str], cap: int) -> float:
        if not tset:
            return 0.0
        return len(tset & direction_tokens) / max(1, min(len(tset), cap))

    title_hit = hit(title_t, 8)
    body_hit = hit(body_t, 30)
    score = 0.55 * title_hit + 0.25 * body_hit + 0.20 * weight

    if focus_tokens and not ((title_t | body_t) & focus_tokens):
        score *= 0.55

    # Phrase hits beat token hits: 'multivariate Hawkes process' appearing verbatim is
    # a far stronger signal than the word 'agent' appearing in a robotics paper.
    if focus_phrases:
        hay = _norm_phrase(f"{item.title} {item.summary}")
        hits = sum(1 for p in focus_phrases if len(_norm_phrase(p)) >= 6 and _norm_phrase(p) in hay)
        score += min(0.14 * hits, 0.42)

    return round(min(score, 1.0), 4)


def dedupe_against(items: list[Item], seen_keys: set[str]) -> list[Item]:
    out = []
    for it in items:
        k = it.key()
        if k in seen_keys:
            continue
        seen_keys.add(k)
        out.append(it)
    return out


# --------------------------------------------------------------------------- policy

@dataclass
class PolicyCfg:
    """When a PhD student may interrupt the advisor."""

    max_per_day: int = 3
    min_gap_minutes: int = 90
    quiet_start_hour: int = 23          # inclusive
    quiet_end_hour: int = 8             # exclusive
    weekend: bool = True                # allow weekend pings
    back_off_after_ignored: int = 3     # three unanswered pings -> slow down
    back_off_hours: int = 24
    max_followups: int = 2
    min_score: float = 0.30             # a find must clear this to be worth a ping
    max_chars: int = 420


def in_quiet_hours(now: datetime, cfg: PolicyCfg) -> bool:
    h = now.hour
    if cfg.quiet_start_hour == cfg.quiet_end_hour:
        return False
    if cfg.quiet_start_hour > cfg.quiet_end_hour:      # wraps midnight, e.g. 23 -> 8
        return h >= cfg.quiet_start_hour or h < cfg.quiet_end_hour
    return cfg.quiet_start_hour <= h < cfg.quiet_end_hour


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def may_ping(state: dict, now: datetime, cfg: PolicyCfg, *, urgent: bool = False) -> tuple[bool, str]:
    """Return (allowed, reason). `urgent` bypasses the budget, never quiet hours."""
    if in_quiet_hours(now, cfg):
        return False, "quiet_hours"
    if now.weekday() >= 5 and not cfg.weekend:
        return False, "weekend_muted"

    muted_until = _parse_ts(state.get("muted_until"))
    if muted_until and now < muted_until:
        return False, "backed_off"

    history = state.get("pings") or []
    today = now.date().isoformat()
    sent_today = [p for p in history if str(p.get("ts", "")).startswith(today)]
    if not urgent and len(sent_today) >= cfg.max_per_day:
        return False, "daily_budget"

    last = _parse_ts(state.get("last_ping_ts"))
    if last and (now - last) < timedelta(minutes=cfg.min_gap_minutes):
        return False, "min_gap"

    return True, "ok"


def record_ping(state: dict, *, ts: str, kind: str, key: str, text: str) -> dict:
    state.setdefault("pings", []).append(
        {"ts": ts, "kind": kind, "key": key, "chars": len(text), "replied": False}
    )
    state["last_ping_ts"] = ts
    state.setdefault("ignored_streak", 0)
    return state


def register_reply(state: dict, *, replied: bool) -> dict:
    """Called when we learn whether the last ping got an answer."""
    pings = state.get("pings") or []
    if pings and not pings[-1].get("replied"):
        pings[-1]["replied"] = bool(replied)
    if replied:
        state["ignored_streak"] = 0
        state.pop("muted_until", None)
    else:
        state["ignored_streak"] = int(state.get("ignored_streak", 0)) + 1
    return state


def apply_backoff(state: dict, now: datetime, cfg: PolicyCfg) -> dict:
    if int(state.get("ignored_streak", 0)) >= cfg.back_off_after_ignored:
        state["muted_until"] = (now + timedelta(hours=cfg.back_off_hours)).isoformat(timespec="seconds")
        state["ignored_streak"] = 0
    return state


# --------------------------------------------------------------------------- text

_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•·]|\d+[.)、])\s+")
_HEADER_RE = re.compile(r"(?m)^\s*#{1,6}\s*")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _sentence_final_questions(text: str) -> list[int]:
    """Indexes of question marks that actually end a sentence.

    A '?' inside a URL (https://.../forum?id=abc) is not a question -- treating it
    as one truncates the message right after the link, which is exactly the bug
    this guard prevents.
    """
    out = []
    for i, ch in enumerate(text):
        if ch == "？":
            out.append(i)
        elif ch == "?":
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt == "" or nxt in ' \n\t"”’）)':
                out.append(i)
    return out


def sanitize_message(text: str, *, max_chars: int = 420, lang: str = "zh") -> str:
    """Force advisor-sized messages: no bullets, no headers, one question.

    A student who sends a four-bullet update is asking the advisor to do the
    thinking. One paragraph, one question, is the whole point.
    """
    t = (text or "").strip()
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = _HEADER_RE.sub("", t)
    t = _BULLET_RE.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = _MULTI_NL_RE.sub("\n\n", t).strip()

    # Keep exactly one question: the first real one. The rest become statements.
    marks = _sentence_final_questions(t)
    if marks:
        first = marks[0]
        head, tail = t[: first + 1], t[first + 1:]
        tail = re.sub(r"？|\?(?=\s|$)", "。", tail)
        t = head + tail

    if len(t) > max_chars:
        cut = t[:max_chars]
        for sep in ("。", ".", "；", ";", "\n"):
            idx = cut.rfind(sep)
            if idx >= max_chars * 0.6:
                cut = cut[: idx + 1]
                break
        t = cut.rstrip()
    return t


def ensure_link(text: str, url: str, *, max_chars: int = 420) -> str:
    """A ping without a link is an assertion the advisor cannot check in ten seconds.

    Observed live: the 4B fallback composed a perfectly reasonable message and simply
    dropped the URL. Shape rules the model ignores get enforced in code.
    """
    url = (url or "").strip()
    if not url or url in text:
        return text
    tail = f" 链接：{url}"
    body = text
    if len(text) + len(tail) > max_chars:
        body = sanitize_message(text, max_chars=max(80, max_chars - len(tail)))
    return body.rstrip() + tail


def render_notes(date: str, items: list[Item], *, direction: str = "") -> str:
    """The field notebook for one day. This is the artifact `dig` and the pings eat."""
    lines = [f"# 田野笔记 {date}", ""]
    if direction:
        lines += [f"> 方向：{direction.strip()[:200]}", ""]
    if not items:
        lines += ["今天没有值得记的东西。", ""]
        return "\n".join(lines)

    by_source: dict[str, list[Item]] = {}
    for it in items:
        by_source.setdefault(it.source, []).append(it)

    for source, group in sorted(by_source.items(), key=lambda kv: -max(i.score for i in kv[1])):
        lines += [f"## {source}", ""]
        for it in sorted(group, key=lambda i: -i.score):
            lines.append(f"### {it.title}")
            lines.append(f"- 链接：{it.url}")
            if it.summary:
                lines.append(f"- 摘要：{it.summary.strip()[:300]}")
            if it.why:
                lines.append(f"- 为什么相关：{it.why.strip()[:200]}")
            for tag in it.tags:
                if tag.startswith("q:"):
                    lines.append(f"- 可以问：{tag[2:].strip()}")
            lines.append(f"- 匹配度：{it.score:.2f}")
            lines.append("")
    return "\n".join(lines)


def default_state() -> dict:
    return {"version": 1, "pings": [], "ignored_streak": 0, "seen": {}}


def prune_seen(seen: dict, *, days: int = 30, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=days)).date().isoformat()
    return {k: v for k, v in seen.items() if str(v) >= cutoff}


# --------------------------------------------------------------------------- selftest

def selftest() -> None:
    html = """
    <html><head><title>T</title></head><body>
    <script>var x=1</script>
    <h2><a href="/openai/gpt"> openai / gpt </a></h2>
    <p>hello&nbsp;world</p>
    </body></html>"""
    text = html_to_text(html)
    assert "var x" not in text and "hello world" in text, text
    gh = parse_github_trending(html, place=PLACES["github_trending"])
    assert gh and gh[0].url == "https://github.com/openai/gpt", gh

    reddit = json.dumps({"data": {"children": [{"data": {
        "title": "Why does X fail?", "permalink": "/r/MachineLearning/x", "selftext": "s"}}]}})
    rd = parse_reddit_json(reddit, place=PLACES["reddit_ml"])
    assert rd[0].title.startswith("Why"), rd

    atom = ("<entry><title>A paper</title><id>http://arxiv.org/abs/1</id>"
            "<summary>abs</summary></entry>")
    ax = parse_arxiv_atom(atom, place=PLACES["arxiv_new"])
    assert ax and ax[0].url.endswith("/abs/1"), ax

    cfg = PolicyCfg()
    dt = datetime(2026, 11, 4, 10, 0)
    ok, why = may_ping(default_state(), dt, cfg)
    assert ok, why
    late = datetime(2026, 11, 4, 23, 30)
    assert not may_ping(default_state(), late, cfg)[0]

    msg = sanitize_message("- 第一点\n- 第二点\n你觉得 A 好还是 B 好？要不要我下周做？", max_chars=200)
    assert msg.count("？") == 1 and "- " not in msg, msg

    # a '?' inside a URL must not be mistaken for the question (regression)
    with_url = "看到 https://x.com/a?id=7 这篇。要不要我对一遍？"
    out = sanitize_message(with_url, max_chars=400)
    assert "id=7" in out and out.endswith("？"), out

    it = Item(title="diffusion for protein design", url="u", source="X")
    assert fit_score(it, tokens("diffusion protein design")) > 0.3

    print("fish_core selftest OK")


if __name__ == "__main__":
    selftest()
