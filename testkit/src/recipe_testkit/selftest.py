"""Stand-in server helpers and full planted-fault selftest runner (13 gates + RC KL controls)."""

from __future__ import annotations

import contextlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

from .client import Client
from .gates import hashes, kl_eval
from .mock.server import Mock

FAULT = {"grounded": "fabricate"}


def recorded(table: dict | None, profile: str | None, tp: int = 1, pp: int = 1) -> list[dict]:
    """Convert expected hashes in table into recorded replies for the stand-in server."""
    out = []
    for name, row in hashes.expected(table, profile, tp, pp).items() if table else ():
        prompt, tokens = table["prompts"][name]["prompt"], table["tokens"]
        out.append({"prompt": prompt, "temperature": 0, "max_tokens": tokens, "token_sha": row["greedy"]})
        temperature = table["sampled"]["temperature"]
        out += [
            {"prompt": prompt, "temperature": temperature, "seed": seed, "max_tokens": tokens, "token_sha": sha}
            for seed, sha in zip(table["seeds"], row.get("sampled", []), strict=False)
        ]
    for row in (table or {}).get("cold", {}).values():
        ids = json.dumps(json.loads(row["path"].read_text()))
        out.append({"prompt": ids, "temperature": 0, "max_tokens": row["tokens"], "token_sha": row["hash"]})
    return out


@contextlib.contextmanager
def stand_in(given, fault=None, replies=None):
    """Launch a stand-in Mock server configured for all 13 gates."""
    replies = recorded(given.table, given.profile, given.tp, given.pp) if replies is None else replies
    with Mock(
        name=given.model or "mock",
        recorded=replies,
        mmlu=given.mmlu or (),
        chains=given.chains or (),
        grounded=given.grounded or (),
        fault=fault,
        delay=0.002,
        together_s=0.04,
        chunk_delay=0.0002,
        cache_words=4000,
        prefill_tps=4000.0,
    ) as server:
        yield server


def selftest(given, replies=None):
    """Run every gate on a clean stand-in and again with its own planted fault in parallel."""
    from . import cli

    def run(job):
        kind, name = job
        fault = FAULT.get(name, name) if kind == "fault" else None
        with stand_in(given, fault, replies) as server:
            return cli.gates(given, server.url, [name], echo=False)[0]

    jobs = [("clean", g) for g in cli.ORDER] + [("fault", g) for g in cli.ORDER]
    with ThreadPoolExecutor(len(jobs)) as pool:
        done = list(pool.map(run, jobs))
    n = len(cli.ORDER)
    return done[:n], {r.gate: r for r in done[n : 2 * n]}


def run_selftest(args, replies=None) -> int:
    """Execute all 13 gate selftests plus release-candidate KL planted-fault & positive controls."""
    from . import cli

    start = time.perf_counter()
    clean, planted = selftest(cli.inputs(args, samples=True), replies)
    problems: list[str] = []
    for result in clean:
        print(result)
        if result.skipped:
            problems.append(f"{result.gate} was skipped in selftest")
            continue
        print(f"  planted {result.gate}: {planted[result.gate]}")
        if not result.passed:
            problems.append(f"{result.gate} is red on the clean stand-in")
        elif planted[result.gate].passed:
            problems.append(f"{result.gate} stayed green with its fault planted")

    rc_checks = kl_eval.selftest_release_controls()
    # Exercise real gate dispatch in --release-candidate mode when neither --kl-cmd nor --kl-receipt is supplied.
    rc_missing_inputs = cli.Inputs(
        table=None,
        profile=None,
        mmlu=None,
        mmlu_min=0.7,
        chains=None,
        repeats=1,
        release_candidate=True,
    )
    rc_missing = cli._gate("kl_eval", rc_missing_inputs, Client("http://127.0.0.1:1"))
    rc_checks.append(("rc_missing_kl_input", False, kl_eval.VERDICT_LOSSY_FAIL, rc_missing))
    for label, expect_pass, expect_verdict, res in rc_checks:
        got_verdict = res.metrics.get("verdict")
        print(f"  {label}: {res}")
        if res.skipped:
            problems.append(f"{label} was skipped instead of failing closed")
        if res.passed != expect_pass:
            state = "passed" if res.passed else "failed"
            problems.append(f"{label} unexpectedly {state} (expected pass={expect_pass})")
        if got_verdict != expect_verdict:
            problems.append(f"{label} verdict={got_verdict!r}, expected {expect_verdict!r}")

    for problem in problems:
        print("FAIL selftest: " + problem)
    ran = sum(not r.skipped for r in clean)
    print(
        f"selftest: {ran} gates + {len(rc_checks)} rc-kl checks, {len(problems)} problems, "
        f"{len(clean) - ran} skipped, in {time.perf_counter() - start:.2f} s"
    )
    return 1 if problems else 0
