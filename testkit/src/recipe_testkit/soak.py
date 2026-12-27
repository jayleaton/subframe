"""Soak runner: mixed traffic with mid-stream cancels, periodic hash probes, slot drain, canary, and resource floors."""

from __future__ import annotations

import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import bench, gpus
from .client import Client
from .gates import parity

KINDS = [
    ("code", 22),
    ("prose", 18),
    ("structured", 14),
    ("tool", 14),
    ("thinking", 10),
    ("long", 10),
    ("nonstream", 7),
    ("disconnect", 5),
]
CODE = [
    "Write a Python function that merges two sorted lists, with a docstring and two doctests.",
    "Implement an LRU cache class in Python with get / put in O(1). Code only.",
    "Write a bash script that rotates log files older than 7 days into a tar.gz archive.",
]
PROSE = [
    "Write a short essay about the history of lighthouses.",
    "Describe a rainy morning in a harbor town.",
    "Explain to a ten-year-old why the sky is blue, in two paragraphs.",
]
SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "year": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["title", "year", "tags"],
}
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
WORDS = [
    "amber",
    "basin",
    "cobalt",
    "drift",
    "ember",
    "fable",
    "grove",
    "harbor",
    "island",
    "jetty",
    "kelp",
    "lumen",
    "marsh",
    "north",
    "orbit",
    "pine",
    "quay",
]
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
CANARY, CANARY_ANSWER = "What is 17*23? Answer with the number only.", "391"
PROBE_CELLS = ["decode.code.x1", "decode.chat.x1"]


@dataclass
class Options:
    minutes: float = 30
    workers: int = 4
    probe_s: float = 300
    cancel_p: float = 0.15
    timeout: float = 900
    drain_s: float = 120
    seed: int = 6
    step_s: tuple[float, float] = (45, 120)
    poll_s: float = 10
    context: int = 49152
    probe_tokens: int = 256


@dataclass
class Floors:
    """Hardware profile limits enforced during a soak."""

    memory_gib: float | None = None
    hard_c: float | None = None
    hold_s: float = 0
    power_w: float | None = None


def body_for(kind: str, model: str, rng: random.Random, context: int) -> tuple[dict, bool]:
    """Build a request body of the requested traffic kind and whether it streams."""
    t = rng.choice([0.0, 0.7])
    if kind == "code":
        b = dict(OFF, messages=[{"role": "user", "content": rng.choice(CODE)}], max_tokens=384, temperature=t)
    elif kind in ("prose", "nonstream", "disconnect"):
        b = dict(OFF, messages=[{"role": "user", "content": rng.choice(PROSE)}], max_tokens=384, temperature=t)
    elif kind == "structured":
        schema = {"type": "json_schema", "json_schema": {"name": "film", "schema": SCHEMA}}
        b = dict(OFF, messages=[{"role": "user", "content": "Describe a classic film as JSON."}], max_tokens=256)
        b.update(temperature=0, response_format=schema)
    elif kind == "tool":
        ask = f"What is the weather in {rng.choice(['Oslo', 'Lima', 'Kyiv'])}? Call the get_weather tool."
        b = dict(OFF, messages=[{"role": "user", "content": ask}], tools=[TOOL], tool_choice="auto", max_tokens=256)
        b["temperature"] = 0
    elif kind == "thinking":
        ask = "How many weekdays are there in March 2027? Think it through."
        b = {
            "messages": [{"role": "user", "content": ask}],
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "max_tokens": 2048,
            "temperature": t,
        }
    else:
        n = min(rng.choice([8, 16, 32, 48]) * 1024, context // 2)
        doc = " ".join(f"Entry {i}: the {rng.choice(WORDS)} met the {rng.choice(WORDS)}." for i in range(n // 11))
        ask = doc + "\n\nHow many entries are there? One number."
        b = dict(OFF, messages=[{"role": "user", "content": ask}], max_tokens=32, temperature=0)
    b["model"] = model
    return b, kind not in ("nonstream", "disconnect")


class Soak:
    def __init__(self, url: str, model: str, options: Options, meter=None, alive=None):
        self.url, self.model, self.o = url.rstrip("/"), model, options
        self.meter, self.alive = meter or (lambda: {}), alive or (lambda: True)
        self.lock, self.stop, self.pause = threading.Lock(), threading.Event(), threading.Event()
        self.active, self.busy, self.rec, self.samples, self.rank_exit = 1, 0, [], [], False

    def post(self, body: dict, timeout: float):
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def one(self, kind: str, rng: random.Random) -> dict:
        body, streamed = body_for(kind, self.model, rng, self.o.context)
        r = {"kind": kind, "t": round(time.time() - self.t0, 1), "error": None, "check": None, "cancel": False}
        cancel_at = rng.randint(1, 20) if streamed and rng.random() < self.o.cancel_p else None
        timeout = rng.uniform(2, 5) if kind == "disconnect" else self.o.timeout
        body["stream"] = streamed
        t0, text, content, calls, chunks, saw_done = time.time(), "", "", 0, 0, False
        try:
            with self.post(body, timeout) as resp:
                if not streamed:
                    doc = json.loads(resp.read())
                    if not isinstance(doc, dict):
                        r["error"] = "non-object JSON reply"
                    elif doc.get("error"):
                        r["error"] = ("HTTP 200 error: " + str(doc["error"]))[:200]
                    else:
                        m = doc["choices"][0]["message"]
                        content = m.get("content") or ""
                        text, calls = content + (m.get("reasoning_content") or ""), len(m.get("tool_calls") or [])
                for raw in resp if streamed else ():
                    line = raw.decode().strip()
                    if line == "data: [DONE]":
                        saw_done = True
                        break
                    if not line.startswith("data:"):
                        continue
                    c = json.loads(line[5:])
                    if c.get("error"):
                        r["error"] = ("stream error: " + str(c["error"]))[:200]
                        break
                    for ch in c.get("choices") or []:
                        d = ch.get("delta") or {}
                        if r.get("ttft_s") is None and (d.get("content") or d.get("reasoning_content")):
                            r["ttft_s"] = round(time.time() - t0, 3)
                        content += d.get("content") or ""
                        text += (d.get("content") or "") + (d.get("reasoning_content") or "")
                        calls += len(d.get("tool_calls") or [])
                    chunks += 1
                    if cancel_at is not None and chunks >= cancel_at:
                        r["cancel"] = True
                        break
                if streamed and r["error"] is None and not r["cancel"] and not saw_done:
                    r["error"] = "truncated stream: missing [DONE] terminator"
        except urllib.error.HTTPError as err:
            with err:
                r["error"] = f"HTTP {err.code}: " + err.read(400).decode(errors="replace")[:200]
        except TimeoutError as err:
            if kind == "disconnect":
                r["cancel"] = True
            else:
                r["error"] = f"timeout: {err}"
        except (OSError, ValueError, KeyError, IndexError, TypeError) as err:
            r["error"] = f"{type(err).__name__}: {err}"[:200]
        r["total_s"] = round(time.time() - t0, 3)
        if r["error"] is None and not r["cancel"]:
            if kind == "structured":
                try:
                    json.loads(content.strip().removeprefix("```json").removesuffix("```"))
                except ValueError:
                    r["check"] = "structured reply not JSON"
            elif kind == "tool" and not calls:
                r["check"] = "no tool call"
            elif kind != "tool" and not text.strip():
                r["error"] = "empty reply"
        return r

    def worker(self, i: int) -> None:
        rng = random.Random(self.o.seed * 100 + i)
        names, weights = zip(*KINDS, strict=True)
        while not self.stop.is_set():
            with self.lock:
                go = i < self.active and not self.pause.is_set()
                self.busy += go
            if not go:
                time.sleep(0.05)
                continue
            try:
                r = self.one(rng.choices(names, weights)[0], rng)
            finally:
                with self.lock:
                    self.busy -= 1
            with self.lock:
                self.rec.append(r)

    def control(self) -> None:
        rng = random.Random(self.o.seed)
        while not self.stop.wait(rng.uniform(*self.o.step_s)):
            self.active = rng.randint(1, self.o.workers)

    def poll(self) -> None:
        while not self.stop.is_set():
            self.samples.append({"t": round(time.time() - self.t0, 1), **load(self.url), **self.meter()})
            if not self.alive():
                self.rank_exit = True
                self.stop.set()
            self.stop.wait(self.o.poll_s)

    def quiet(self) -> None:
        self.pause.set()
        deadline = time.time() + self.o.timeout
        while self.busy and time.time() < deadline:
            time.sleep(0.05)
        settle = min(deadline, time.time() + self.o.drain_s)
        while (now := load(self.url)) and (now.get("running") or now.get("waiting")) and time.time() < settle:
            time.sleep(0.2)

    def run(self, probe) -> dict:
        self.t0 = time.time()
        threads = [threading.Thread(target=self.worker, args=(i,), daemon=True) for i in range(self.o.workers)]
        threads += [threading.Thread(target=f, daemon=True) for f in (self.control, self.poll)]
        for t in threads:
            t.start()
        probes, end, i = [], self.t0 + self.o.minutes * 60, 0
        while not self.stop.is_set():
            self.quiet()
            probes.append({"t": round(time.time() - self.t0, 1), **probe(i)})
            self.pause.clear()
            i += 1
            if self.stop.wait(max(0.0, min(self.o.probe_s, end - time.time()))) or time.time() >= end:
                break
        self.quiet()
        if not self.rank_exit:
            probes.append({"t": round(time.time() - self.t0, 1), **probe("end")})
        self.stop.set()
        for t in threads[: self.o.workers]:
            t.join(self.o.timeout + 30)
        drained, t1 = drain(self.url, self.o.drain_s)
        return self.record(probes, drained, round(time.time() - t1, 1))

    def record(self, probes: list[dict], drained: bool | None, drain_s: float) -> dict:
        rec, by = self.rec, {}
        for kind, _ in KINDS:
            xs = [r for r in rec if r["kind"] == kind]
            ok = sorted(r["total_s"] for r in xs if not r["error"] and not r["cancel"])
            by[kind] = {
                "n": len(xs),
                "errors": sum(bool(r["error"]) for r in xs),
                "cancelled": sum(r["cancel"] for r in xs),
                "check_fails": sum(bool(r["check"]) for r in xs),
                "total_p50": statistics.median(ok) if ok else None,
            }
        free = [s["free_gib"] for s in self.samples if s.get("free_gib") is not None]
        temps = [s["temp_c"] for s in self.samples if s.get("temp_c") is not None]
        limits = [s["power_limit_w"] for s in self.samples if s.get("power_limit_w") is not None]
        return {
            "minutes": self.o.minutes,
            "workers": self.o.workers,
            "traffic": "requests",
            "requests": len(rec),
            "errors": sum(bool(r["error"]) for r in rec),
            "cancelled": sum(r["cancel"] for r in rec),
            "check_fails": sum(bool(r["check"]) for r in rec),
            "by_kind": by,
            "error_samples": [r for r in rec if r["error"]][:10],
            "probes": probes,
            "samples": self.samples,
            "drained": drained,
            "drain_s": drain_s,
            "canary": None if self.rank_exit else canary(self.url, self.model),
            "cache_parity": None
            if self.rank_exit
            else (lambda r: {"passed": r.passed, "line": r.line})(parity.cache_parity(Client(self.url, self.model))),
            "memory_min_gib": round(min(free), 2) if free else None,
            "temp_max_c": max(temps) if temps else None,
            "power_limit_w": min(limits) if limits else None,
            "rank_exit": self.rank_exit,
            "engine_errors": [],
        }


def run(url: str, model: str, cold: dict[str, Path], out: Path, options: Options, meter=None, alive=None) -> dict:
    """Run a soak against a running OpenAI server using built-in engine-agnostic probes."""
    sizes = sorted((int(s) for s in cold if int(s) <= 32768), reverse=True)[:1]
    cells = PROBE_CELLS + [f"cold.{s}" for s in sizes]
    run_salt = bench.new_salt()

    def probe(i) -> dict:
        sample = bench.measure(
            url,
            model,
            cells,
            cold,
            out / f"probe-{i}",
            f"{run_salt}-probe-{i}",
            tokens=options.probe_tokens,
        )
        return {"hashes": sample.hashes, "metrics": sample.metrics, "problems": sample.problems}

    return Soak(url, model, options, meter, alive).run(probe)


def load(url: str) -> dict:
    try:
        with urllib.request.urlopen(url + "/v1/load", timeout=10) as reply:
            doc = json.load(reply)
        return {"running": doc.get("running"), "waiting": doc.get("waiting")}
    except (OSError, ValueError):
        return {}


def drain(url: str, within: float) -> tuple[bool | None, float]:
    t1 = time.time()
    while True:
        now = load(url)
        if not now:
            return None, t1
        if not now.get("running") and not now.get("waiting"):
            return True, t1
        if time.time() - t1 >= within:
            return False, t1
        time.sleep(min(2.0, max(0.05, within / 20)))


def canary(url: str, model: str) -> str:
    body = dict(OFF, model=model, messages=[{"role": "user", "content": CANARY}], max_tokens=64, temperature=0)
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            return (json.load(reply)["choices"][0]["message"].get("content") or "")[:40]
    except (OSError, ValueError, KeyError, IndexError) as err:
        return f"ERROR {type(err).__name__}"


def meter(unified: bool, sysfs: Path = gpus.SYSFS, visible: str | None = None):
    """Sample free memory and hottest GPU temperature on this node."""

    def read() -> dict:
        out: dict = {"free_gib": None, "temp_c": None, "power_limit_w": None}
        cells = gpus.devices(sysfs, visible)
        temps = [c[2] for c in cells if c[2] is not None]
        limits = [c[3] for c in cells if c[3] is not None]
        out["temp_c"], out["power_limit_w"] = (max(temps) if temps else None), (min(limits) if limits else None)
        if unified:
            try:
                meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
                out["free_gib"] = round(int(meminfo["MemAvailable"].split()[0]) / 1048576, 2)
            except (OSError, KeyError, ValueError):
                pass
        else:
            free = [(c[1] - c[0]) / 1024 for c in cells if None not in c[:2]]
            out["free_gib"] = round(min(free), 2) if free else None
        return out

    return read


def mock_meter(url: str):
    """Query the stand-in's GET /mock/memory."""

    def read() -> dict:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/mock/memory", timeout=10) as reply:
                return {"free_gib": json.load(reply)["free_gib"], "temp_c": None}
        except (OSError, ValueError, KeyError):
            return {"free_gib": None, "temp_c": None}

    return read


def verdict(record: dict, floors: Floors, expected: dict[str, str] | None = None) -> dict:
    """Return STABLE only when requests, probe hashes, drain, canary, cache parity, memory, and thermals all pass."""
    problems, unmeasured = [], []
    if not record.get("probes"):
        problems.append("no probes recorded")
    if record.get("rank_exit"):
        problems.append("a rank exited or /health failed")
    if record["errors"]:
        problems.append(f"{record['errors']} failed requests")
    problems += [f"probe {p.get('t')} s: {q}" for p in record["probes"] for q in p.get("problems", [])]
    seen: dict[str, set[str]] = {}
    for p in record["probes"]:
        for cell, sha in p.get("hashes", {}).items():
            seen.setdefault(cell, set()).add(sha)
    moved = {c: sorted(v) for c, v in seen.items() if len(v) > 1}
    if moved:
        problems.append(f"probe hashes changed: {moved}")
    for cell, want in (expected or {}).items():
        got = next(iter(seen.get(cell, ())), None)
        if got and len(seen[cell]) == 1 and not (got.startswith(want) or want.startswith(got)):
            problems.append(f"{cell} hash {got[:12]}, expected {want[:12]}")
    if record.get("drained") is False:
        problems.append(f"slots not drained in {record.get('drain_s')} s")
    if record.get("canary") is None:
        unmeasured.append("canary")
    elif CANARY_ANSWER not in record["canary"]:
        problems.append(f"canary answered {record['canary']!r}")
    cp = record.get("cache_parity")
    if isinstance(cp, dict) and not cp.get("passed"):
        problems.append(f"cache parity: {cp.get('line', 'resumed differs from fresh')}")
    for name, key in (("drain", "drained"), ("memory", "memory_min_gib")):
        if record.get(key) is None:
            unmeasured.append(name)
    low = record.get("memory_min_gib")
    if floors.memory_gib is not None and low is not None and low < floors.memory_gib:
        problems.append(f"free memory {low} GiB, under the floor of {floors.memory_gib} GiB")
    if floors.hard_c is not None and (held := hot_s(record, floors.hard_c)) is not None and held >= floors.hold_s:
        problems.append(f"{floors.hard_c} C or more for {held:.0f} s (hard limit holds {floors.hold_s:.0f} s)")
    if record.get("engine_errors"):
        problems.append("engine error: " + record["engine_errors"][0][:200])
    notes = []
    capped = record.get("power_limit_w")
    if floors.power_w is not None and capped is not None and capped < floors.power_w:
        notes.append(f"a card is capped at {capped:.0f} W, under the profile's {floors.power_w:.0f} W")
    word = "UNSTABLE" if problems else "STABLE"
    hashes = {c: sorted(v) for c, v in sorted(seen.items())}
    summary = (
        f"{word}: {len(record['probes'])} probes, {record['requests']} {record.get('traffic', 'requests')}; probe "
        f"hashes {'CHANGED' if moved else 'constant'}; failed requests {record['errors']}"
    )
    return {
        "verdict": word,
        "summary": summary,
        "problems": problems,
        "unmeasured": unmeasured,
        "notes": notes,
        "hashes": hashes,
    }


def lines(verdict_doc: dict) -> list[str]:
    out = verdict_doc["problems"] + [f"note: {n}" for n in verdict_doc["notes"]]
    return out + ([f"not measured: {', '.join(verdict_doc['unmeasured'])}"] if verdict_doc["unmeasured"] else [])


def hot_s(record: dict, hard_c: float) -> float | None:
    temps = [(s["t"], s["temp_c"]) for s in record.get("samples", []) if s.get("temp_c") is not None]
    if not temps:
        hot = record.get("temp_max_c")
        return 0.0 if hot is not None and hot >= hard_c else None
    longest, start = None, None
    for t, temp in temps:
        start = (t if start is None else start) if temp >= hard_c else None
        longest = max(longest or 0.0, t - start) if start is not None else longest
    return longest


def from_soak_sh(directory: Path) -> dict:
    """Replay a legacy soak log directory (probes.tsv, soak.tsv, errors.txt, soak.log) into a verdict record."""
    if not directory.is_dir():
        raise ValueError(f"soak replay directory not found: {directory}")
    names = {"fibonacci-raw": "decode.code.x1", "gpu-chat-no-think": "decode.chat.x1"}
    probes, temps = [], []
    for row in _rows(directory / "probes.tsv"):
        probe = {"t": row[0], "hashes": {}, "metrics": {}, "problems": [] if row[1] == "rc=0,0" else [row[1]]}
        for field in row[2:]:
            name, _, value = field.partition("=")
            if name == "smi":
                temps += [gpus.num(g.split(",")[2]) for g in value.split(";") if g.count(",") == 3]
            elif ":" in value:
                tps, sha = value.rsplit(":", 1)
                cell = names.get(name) or f"cold.{int(name.removeprefix('cold').removesuffix('K')) * 1024}"
                probe["hashes"][cell], probe["metrics"][cell] = sha, gpus.num(tps)
        probes.append(probe)
    rounds = _rows(directory / "soak.tsv")
    if not probes:
        raise ValueError(f"soak replay directory contains no probe rows in probes.tsv: {directory}")
    failed = [r for r in rounds if r[2] != "rc=0"]
    errors = (directory / "errors.txt").read_text().splitlines() if (directory / "errors.txt").is_file() else []
    log = (directory / "soak.log").read_text() if (directory / "soak.log").is_file() else ""
    temps = [t for t in temps if t is not None]
    return {
        "traffic": "load rounds",
        "requests": len(rounds),
        "errors": len(failed),
        "probes": probes,
        "drained": None,
        "canary": None,
        "memory_min_gib": None,
        "temp_max_c": max(temps) if temps else None,
        "rank_exit": "a rank exited" in log,
        "engine_errors": [e for e in errors if e.strip()],
    }


def _rows(path: Path) -> list[list[str]]:
    return [line.split("\t") for line in path.read_text().splitlines() if line] if path.is_file() else []
