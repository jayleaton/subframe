# make check: full local CI for Rust workspace, Python testkit, selftest, and hygiene gates.
RUFF ?= uvx ruff@0.17.6
MAX_LINES := 600
SHELL_SCRIPTS := $(wildcard scripts/*.sh)
TESTKIT_PYTHONPATH := testkit/src

.PHONY: check rust-check rust-fmt rust-clippy rust-test py-lint py-test selftest scrub shell names lines whitespace

check: rust-check py-lint py-test selftest scrub shell names lines whitespace

rust-check: rust-fmt rust-clippy rust-test

rust-fmt:
	cargo fmt --all -- --check

rust-clippy:
	cargo clippy --workspace --all-targets -- -D warnings

rust-test:
	cargo test --workspace

py-lint:
	$(RUFF) check testkit scripts
	$(RUFF) format --check testkit scripts

py-test:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) pytest -q testkit/tests

selftest:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit selftest

scrub:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit publish-check .

shell:
	@if [ -n "$(SHELL_SCRIPTS)" ]; then shellcheck $(SHELL_SCRIPTS); fi

names:
	python3 scripts/real_names.py

lines:
	python3 scripts/max_lines.py $(MAX_LINES)

whitespace:
	@if git rev-parse --verify -q HEAD >/dev/null 2>&1; then \
		git diff --check HEAD -- .; \
		git diff --check --cached -- .; \
	fi
