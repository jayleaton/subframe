# Security Policy

SubFrame is an open source C11/Rust inference framework. We take security reports seriously and appreciate responsible disclosure.

## Supported versions

SubFrame is currently in `0.x` preview. Security fixes are made against the latest release on the protected `main` branch and the current `dev` branch. Older preview tags and forks are not supported.

## Reporting a vulnerability

**Do not open a public GitHub issue, discussion, or pull request for a security vulnerability.**

Report vulnerabilities privately through [GitHub Private Vulnerability Reporting / Security Advisories](https://github.com/jayleaton/subframe/security/advisories/new). This opens a private advisory visible only to you and the maintainer, and is the preferred channel for coordinated disclosure.

Please include:

- A clear description of the vulnerability and its impact.
- The affected component, version, tag, or commit SHA.
- Reproduction steps, proof-of-concept, or a minimal test case.
- Any suggested fix or mitigation, if you have one.

## Response expectations

- We aim to acknowledge valid reports within 3 business days.
- We will investigate privately, confirm impact, and work with you on a fix and disclosure timeline.
- We will credit reporters in the advisory unless you ask to remain anonymous.
- Please give us a reasonable window (typically 90 days from acknowledgment) before public disclosure; we will coordinate an earlier or later date with you as needed.
- Do not test against systems, data, or accounts you do not own or have permission to test, and do not degrade service availability during research.

## Scope

In scope:

- Memory-safety or correctness bugs in the C11 ABI boundary (`include/subframe_core.h`), the Rust serving shell (`crates/`), CLI, and KV/weight/tokenizer components.
- Parser bugs in safetensors inspection, tokenizer/chat-template handling, and HTTP/SSE request handling.
- Vulnerabilities in `primitives/`, `templates/`, `examples/`, `testkit/`, `apps/web/`, or scripts/CI that could affect users or contributors.
- Dependency vulnerabilities that affect SubFrame's shipped code paths; report these upstream as well if appropriate.

Out of scope:

- Running untrusted model cores (`.so`/`.dylib`/static libraries) or untrusted model weights: these execute natively by design and are not a sandbox boundary.
- Model output quality, hallucinations, prompt-based content issues, or benchmark accuracy.
- Vulnerabilities in third-party model weights, checkpoints, GPU drivers, firmware, or hardware.
- Denial of service caused only by intentionally exhausting memory, disk, or compute on your own host.
