# make check: full local CI for Rust workspace, C11/C++17 ABI header, Python testkit, selftest, and hygiene gates.
RUFF ?= uvx ruff@0.17.6
CC ?= cc
CXX ?= c++
ABI_WARN_FLAGS := -Wall -Wextra -Werror -Wpedantic -Wpadded
MAX_LINES := 600
SHELL_SCRIPTS := $(wildcard scripts/*.sh)
TESTKIT_PYTHONPATH := testkit/src

.PHONY: check rust-check rust-fmt rust-clippy rust-test abi-check py-lint py-test selftest scrub shell names lines whitespace

check: rust-check abi-check py-lint py-test selftest scrub shell names lines whitespace

rust-check: rust-fmt rust-clippy rust-test

rust-fmt:
	cargo fmt --all -- --check

rust-clippy:
	cargo clippy --workspace --all-targets -- -D warnings

rust-test:
	cargo test --workspace

abi-check:
	@mkdir -p target/abi-check
	printf '#include "recipe_core.h"\nint main(void) { return (int)RK_ABI_VERSION; }\n' \
		| $(CC) -std=c11 $(ABI_WARN_FLAGS) -Iinclude -x c - -fsyntax-only
	printf '#include "recipe_core.h"\nint main() { return static_cast<int>(RK_ABI_VERSION); }\n' \
		| $(CXX) -std=c++17 $(ABI_WARN_FLAGS) -Iinclude -x c++ - -fsyntax-only
	$(CC) -std=c11 $(ABI_WARN_FLAGS) -fPIC -shared -Iinclude \
		templates/model-core/src/core.c -o target/abi-check/libtemplate_core.so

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
