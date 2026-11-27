"""`matins roam` -- the field-trip lane.

The brain (taste loop, four slots, consolidation) already knows how to think about
your research direction. What it lacked was a supply of *unpublished* signal: things
that are not in arXiv, not in OpenAlex, and not in any API -- the stuff that lives
behind a login or behind JavaScript.

So this module does two things only:

  matins roam queue     write today's shopping list (machine-readable) for DSH
  matins roam fetch     fetch the places that are openly fetchable, right here
  matins roam harvest   take back what DSH brought home
  matins roam notes     render today's field notebook (optionally LLM-annotated)
  matins roam status    what is due, what is waiting, what came back

The split matters: `http` places need no browser and no login, so they run inside
the nightly job. `queue` places DO need the owner's real Chrome -- putting a
headless browser there would either fail on the login wall or quietly look like a
bot. Those are drained by the `research-fish-roam` DSH skill, which uses
dsh-chrome-use on the owner's own session.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from . import fish_core as core
from .fish_core import Item, Place, PLACES, PolicyCfg

logger = logging.getLogger("matins.roam")

UA = "matins-research-fish/0.1 (+personal research assistant; contact: owner)"
TIMEOUT = 40.0


# --------------------------------------------------------------------------- config

@dataclass
class FishCfg:
    places: list[str] = field(default_factory=lambda: [
        "hf_daily", "github_trending", "reddit_ml", "arxiv_new", "x_list",
    ])
    custom_places: list[dict] = field(default_factory=list)
    direction_file: str = "prompts/interest_seed.md"
    persona_file: str = "prompts/fish_persona.md"
    max_items_per_day: int = 12
    notes_llm: bool = True
    dsh_profile: str = "headless"
    dsh_timeout_sec: int = 420
    # Short-call fallbacks for the fish itself (note annotation, ping wording) -- NOT for
    # Matins' four-slot generation: a local 4B model is fine at "one judgement, one
    # question" and far too weak at structured idea generation. Entry: {base_url, model,
    # api_key_env?}; a local endpoint needs no key.
    llm_fallbacks: list[dict] = field(default_factory=lambda: [
        {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:4b-instruct-2507-q4_K_M"},
    ])
    policy: PolicyCfg = field(default_factory=PolicyCfg)

    @classmethod
    def from_yaml(cls, data: dict | None) -> "FishCfg":
        data = data or {}
        known = {f for f in cls.__dataclass_fields__ if f not in ("policy", "custom_places")}
        kw = {k: v for k, v in data.items() if k in known}
        cfg = cls(**kw)
        pol = data.get("policy") or {}
        pol_known = set(PolicyCfg.__dataclass_fields__)
        cfg.policy = PolicyCfg(**{k: v for k, v in pol.items() if k in pol_known})
        cfg.custom_places = list(data.get("custom_places") or [])
        return cfg


def load_fish_config(config_path: str) -> tuple[object, FishCfg]:
    """Return (matins Config, FishCfg). Unknown blocks are ignored by Matins itself."""
    from .config import load_config

    cfg = load_config(config_path)
    raw = {}
    p = Path(config_path)
    if p.exists():
        import yaml

        loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        raw = loaded.get("fish") or {}
    return cfg, FishCfg.from_yaml(raw)


def all_places(fish: FishCfg) -> dict[str, Place]:
    places = dict(PLACES)
    for raw in fish.custom_places:
        try:
            places[raw["name"]] = Place(**raw)
        except Exception as exc:
            logger.warning("bad custom place %r: %s", raw, exc)
    return places


# --------------------------------------------------------------------------- helpers

def _state(root: Path) -> dict:
    path = core.state_path(root)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return core.default_state()


def _save_state(root: Path, state: dict) -> None:
    path = core.state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    state["seen"] = core.prune_seen(state.get("seen") or {})
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def direction_text(cfg, fish: FishCfg) -> str:
    path = Path(cfg.root) / fish.direction_file
    if not path.exists():
        return ""
    try:
        raw = path.read_text(encoding="utf-8").lstrip("\ufeff")
    except OSError:
        return ""
    return core.strip_html_comments(raw)


def _due_today(place: Place, state: dict, today: datetime, fish: FishCfg) -> bool:
    """Cadence + weekday, both cheap to reason about and easy to override by hand."""
    if place.weekday is not None and today.weekday() != place.weekday:
        return False
    last = (state.get("visits") or {}).get(place.name)
    if not last:
        return True
    try:
        last_dt = datetime.fromisoformat(last)
    except ValueError:
        return True
    return today - last_dt >= timedelta(days=max(place.cadence_days, 1))


def _mark_visit(root: Path, name: str, when: datetime) -> None:
    state = _state(root)
    state.setdefault("visits", {})[name] = when.isoformat(timespec="seconds")
    _save_state(root, state)


def _append_items(root: Path, items: list[Item]) -> int:
    if not items:
        return 0
    d = core.items_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    day = datetime.now().date().isoformat()
    path = d / f"{day}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    state = _state(root)
    seen = state.setdefault("seen", {})
    for it in items:
        seen[it.key()] = day
    _save_state(root, state)
    return len(items)


def load_today_items(root: Path, *, day: str | None = None) -> list[Item]:
    day = day or datetime.now().date().isoformat()
    path = core.items_dir(root) / f"{day}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(Item(**json.loads(line)))
        except Exception:
            continue
    return out


# --------------------------------------------------------------------------- lanes

def _slug(name: str) -> str:
    """Job ids double as filenames, so a custom place called 'arXiv cs.MA / cs.NE'
    must not turn into a path. Keep CJK (filenames are UTF-8 fine), drop the rest."""
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "-", name or "").strip("-")
    return s[:40] or "place"


def cmd_queue(args, cfg, fish: FishCfg, places: dict[str, Place]) -> int:
    root = root_path(cfg)
    core.results_dir(root).mkdir(parents=True, exist_ok=True)
    state = _state(root)
    now = datetime.now(timezone.utc)
    made = 0
    for name in fish.places:
        place = places.get(name)
        if not place or place.backend != "queue":
            continue
        if not place.url or "0000000000000000000" in place.url:
            logger.info("skip %s: url not configured", name)
            continue
        if not _due_today(place, state, now, fish):
            continue
        job_id = f"{now.date().isoformat()}-{_slug(place.name)}"
        if (core.queue_dir(root) / f"{job_id}.json").exists():
            continue
        job = {
            "id": job_id,
            "place": place.name,
            "url": place.url,
            "ask": place.ask,
            "why": place.why,
            "backend": place.backend,
            "created": core.now_iso(),
            "budget": {"max_items": 8},
            # absolute: DSH may run from a different cwd than this CLI
            "write_to": str((core.results_dir(root) / f"{job_id}.json").resolve()),
        }
        core.write_job(root, job)
        made += 1
        print(f"queued {job_id}  -> {job['write_to']}")
    print(f"{made} job(s) queued. 现在让 DSH 执行 research-fish-roam 技能去逛。")
    return 0


def _score_items(cfg, fish: FishCfg, items: list[Item], *, weight: float) -> list[Item]:
    """Attach a fit score before storing, so notes/pings can rank without re-reading files.

    The direction is the seed file PLUS `retrieval.sources` -- those six phrases are
    the owner's own hand-written topic labels, and they discriminate far better than
    prose does (a Hawkes paper hits 'multivariate Hawkes process' exactly).
    """
    direction = direction_text(cfg, fish)
    try:
        queries = list(getattr(getattr(cfg, "retrieval", None), "sources", []) or [])
    except Exception:
        queries = []
    dtokens = core.tokens(direction + "\n" + "\n".join(str(q) for q in queries))
    focus = core.tokens("\n".join(str(q) for q in queries)) if queries else None
    phrases = [str(q) for q in queries]
    for it in items:
        it.score = core.fit_score(
            it, dtokens, weight=weight, focus_tokens=focus, focus_phrases=phrases
        )
    return items


def _fetch_one(place: Place) -> list[Item]:
    try:
        resp = httpx.get(
            place.url,
            headers={"User-Agent": UA, "Accept": "*/*"},
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        if resp.status_code // 100 != 2:
            logger.warning("%s: HTTP %s", place.name, resp.status_code)
            return []
        return core.parse_payload(place, resp.text, url=place.url)
    except Exception as exc:
        logger.warning("%s failed: %s", place.name, exc)
        return []


def cmd_fetch(args, cfg, fish: FishCfg, places: dict[str, Place]) -> int:
    root = root_path(cfg)
    state = _state(root)
    now = datetime.now(timezone.utc)
    picked = 0
    for name in fish.places:
        place = places.get(name)
        if not place or place.backend != "http":
            continue
        if not place.url or not _due_today(place, state, now, fish):
            continue
        items = _fetch_one(place)
        items = core.dedupe_against(items, set((state.get("seen") or {}).keys()))
        items = _score_items(cfg, fish, items, weight=place.weight)
        picked += _append_items(root, items)
        _mark_visit(root, name, now)
        print(f"{place.name}: {len(items)} new item(s)")
    print(f"{picked} item(s) stored under data/fish/items/")
    return 0


def cmd_harvest(args, cfg, fish: FishCfg, places: dict[str, Place]) -> int:
    root = root_path(cfg)
    n = 0
    for result in core.read_results(root):
        job_id = str(result.get("id") or "")
        place_name = str(result.get("place") or job_id or "unknown")
        items = core.items_from_result(result, place_name=place_name)
        weight = next((p.weight for p in places.values() if p.name == place_name), 0.6)
        items = _score_items(cfg, fish, items, weight=weight)
        n += _append_items(root, items)
        if job_id:
            core.retire_job(root, job_id)
        print(f"{job_id}: {len(items)} item(s)")
    print(f"{n} item(s) harvested")
    return 0


def cmd_notes(args, cfg, fish: FishCfg, places: dict[str, Place]) -> int:
    root = root_path(cfg)
    day = args.date or datetime.now().date().isoformat()
    items = load_today_items(root, day=day)
    direction = direction_text(cfg, fish)
    # max_items_per_day is a promise, not a hint: a notebook with 37 entries is a
    # pile, and a pile is what makes people stop opening it.
    items = sorted(items, key=lambda i: -i.score)[: max(1, fish.max_items_per_day)]

    if items and fish.notes_llm and not args.no_llm:
        _annotate(cfg, fish, items, direction)

    md = core.render_notes(day, items, direction=_first_line(direction))
    core.notes_dir(root).mkdir(parents=True, exist_ok=True)
    path = core.notes_dir(root) / f"{day}.md"
    path.write_text(md, encoding="utf-8")
    print(f"{len(items)} item(s) -> {path}")
    return 0


_META_LINE = (
    "this seed", "how to use", "injected into", "revise any time", "instruction",
    "background context", "not a topic whitelist", "not a fence",
)


def _first_line(text: str) -> str:
    """A one-line gist of the direction, for the notebook header.

    The seed file opens with instructions to the generator, not with the research
    direction; quoting those back at the owner reads like a bug. Prefer the line
    under '## Core question', then the first line that is not meta prose.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        low = ln.lower()
        if ln.startswith("#") and ("core question" in low or "核心" in low):
            for nxt in lines[i + 1:]:
                if not nxt.startswith("#"):
                    return nxt.replace("**", "")[:160]
    for ln in lines:
        if ln.startswith("#"):
            continue
        low = ln.lower()
        if any(m in low for m in _META_LINE):
            continue
        return ln.replace("**", "").strip()[:160]
    heads = [ln.lstrip("#").strip() for ln in lines if ln.startswith("#")]
    return heads[0][:160] if heads else ""


def llm_generate(cfg, prompt: str, *, temperature: float = 0.3,
                 fish: FishCfg | None = None) -> str | None:
    """Generate with the first provider that answers, in order:

    1. the main provider (Matins' daily driver),
    2. the dig provider (an independently configured gateway),
    3. the fish's `llm_fallbacks` -- typically a local Ollama model.

    History says all of them eventually die (this repo: 404 on one account, 410 EOL on
    two models, 500/429 on the third) while the laptop's own model keeps working. A dead
    daily driver must degrade the annotation, not the run. None when nothing answers.
    """
    import dataclasses

    from .config import ProviderCfg
    from .providers.base import get_llm_provider

    candidates = [cfg.provider]
    try:
        dig = cfg.dig_provider()
        if (dig.name, dig.model, dig.base_url) != (cfg.provider.name, cfg.provider.model, cfg.provider.base_url):
            candidates.append(dig)
    except Exception:
        pass

    for fb in (getattr(fish, "llm_fallbacks", None) or []):
        try:
            candidates.append(ProviderCfg(
                name="openai_compatible",
                model=str(fb["model"]),
                base_url=str(fb["base_url"]),
                api_key_env=str(fb.get("api_key_env") or "MATINS_LOCAL_NO_KEY"),
            ))
        except Exception as exc:
            logger.warning("bad llm_fallback %r: %s", fb, exc)

    seen: set[tuple] = set()
    for provider_cfg in candidates:
        sig = (provider_cfg.name, provider_cfg.model, provider_cfg.base_url)
        if sig in seen:
            continue
        seen.add(sig)
        try:
            llm = get_llm_provider(dataclasses.replace(cfg, provider=provider_cfg))
            return llm.generate(prompt, temperature=temperature)
        except Exception as exc:
            logger.warning("provider %s/%s failed: %s", provider_cfg.name, provider_cfg.model, exc)
    return None


def _annotate(cfg, fish: FishCfg, items: list[Item], direction: str) -> None:
    """One LLM call per day: give each item a 'why it matters to you' and a question.

    Fail-open by design: if the provider is unconfigured or the call fails, notes
    are still rendered from the raw summaries. A field notebook with dry entries
    beats no notebook.
    """
    try:
        from .providers.base import get_llm_provider  # noqa: F401  (fail fast if unavailable)
    except Exception as exc:
        logger.warning("no LLM for note annotation: %s", exc)
        return
    top = sorted(items, key=lambda i: -i.score)[:10]
    listing = "\n".join(
        f"[{i}] {it.title} | {it.source} | {(it.summary or '')[:200]}" for i, it in enumerate(top)
    )
    prompt = (
        "你在帮一位研究者整理今天的田野笔记。只做两件事，不要寒暄。\n"
        f"他的研究方向：\n{direction[:1500] or '(未填写)'}\n\n"
        f"今天看到的东西：\n{listing}\n\n"
        "对每一条输出一行，格式严格为：\n"
        "<序号>|<为什么和他的方向有关，20字以内>|<一个可验证的小问题，25字以内>\n"
        "如果某条其实无关，这一行写 <序号>|无关|\n"
    )
    raw = llm_generate(cfg, prompt, temperature=0.2, fish=fish)
    if not raw:
        logger.warning("annotation skipped: no working provider")
        return

    for line in (raw or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        idx = int(parts[0])
        if 0 <= idx < len(top):
            if parts[1] and parts[1] != "无关":
                top[idx].why = parts[1]
            if len(parts) > 2 and parts[2]:
                top[idx].tags = list(top[idx].tags) + ["q:" + parts[2]]


def cmd_status(args, cfg, fish: FishCfg, places: dict[str, Place]) -> int:
    root = root_path(cfg)
    state = _state(root)
    now = datetime.now(timezone.utc)
    print(f"root: {root}")
    print(f"places enabled: {', '.join(fish.places)}")
    print()
    for name in fish.places:
        place = places.get(name)
        if not place:
            print(f"  {name:<16} (missing)")
            continue
        due = "due" if _due_today(place, state, now, fish) else "not yet"
        last = (state.get("visits") or {}).get(name, "-")
        print(f"  {name:<16} {place.backend:<5} {due:<8} last={last}")
    queued = core.read_jobs(root)
    results = core.read_results(root)
    today = load_today_items(root)
    print()
    print(f"queue: {len(queued)} job(s) waiting for DSH")
    print(f"results: {len(results)} file(s) to harvest")
    print(f"today's items: {len(today)}")
    return 0


# --------------------------------------------------------------------------- cli

def root_path(cfg) -> Path:
    return Path(getattr(cfg, "root", ".") or ".")


def _utf8_stdout() -> None:
    """Windows consoles default to a legacy code page; Chinese output must not crash."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="matins roam", description="research fish field trips")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("queue", help="write today's queue for the DSH browser skill")
    sub.add_parser("fetch", help="fetch http places directly")
    sub.add_parser("harvest", help="ingest results DSH wrote back")
    n = sub.add_parser("notes", help="render today's field notebook")
    n.add_argument("--date", default=None)
    n.add_argument("--no-llm", action="store_true")
    sub.add_parser("status", help="what is due / waiting")
    return p


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    cfg, fish = load_fish_config(args.config)
    places = all_places(fish)
    return {
        "queue": cmd_queue,
        "fetch": cmd_fetch,
        "harvest": cmd_harvest,
        "notes": cmd_notes,
        "status": cmd_status,
    }[args.cmd](args, cfg, fish, places)


if __name__ == "__main__":
    sys.exit(main())
