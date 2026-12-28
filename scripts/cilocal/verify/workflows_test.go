package verify_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jayleaton/subframe/scripts/cilocal/verify"
)

// ci.yml as an untrusted version would have it: pull_request runs the pull
// request's own workflow and code, so a fork could rewrite scripts/cilocal
// or .gitleaks.toml and pass both checks.
const untrustedCI = `name: CI
on:
  pull_request:
    types: [edited]
jobs:
  secrets:
    name: Secret scan
    runs-on: ${{ fromJSON(vars.CI_RUNNER || '"ubuntu-latest"') }}
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.pull_request.head.sha }}
      - name: No secrets in the changed files
        env:
          PR: ${{ github.event.pull_request.number }}
        run: go run ./scripts/cilocal secret-scan --pr "$PR"
  local:
    name: Local verification
    steps:
      - uses: actions/checkout@v7
        with:
          repository: ${{ github.event.pull_request.head.repo.full_name }}
      - name: make ci-local passed on this head
        run: |
          echo "${{ github.event.pull_request.title }}"
          go run ./scripts/cilocal check
`

func TestTrustProblems(test *testing.T) {
	test.Parallel()
	problems := verify.TrustProblems(untrustedCI)
	for _, want := range []string{
		"it runs on [pull_request], not pull_request_target alone",
		"a checkout names a ref or repository",
		"puts an expression in its script",
		"does not read the head as data (--head)",
		"is not told the head's repository (HEAD_REPO)",
	} {
		requireMention(test, problems, want)
	}
	if got := len(problems); got != 6 { // both checkouts are named
		test.Errorf("TrustProblems = %d problems, want 6: %q", got, problems)
	}
	if got := verify.TrustProblems("on: [pull_request_target, push]\n"); len(got) != 1 {
		test.Errorf("TrustProblems of an inline trigger list = %q", got)
	}
	requireNone(test, verify.TrustProblems("on: pull_request_target\n"))
	requireMention(test, verify.TrustProblems("name: no triggers\n"), "it runs on [], not pull_request_target alone")
}

// The required checks run only the base's code: a branch or fork that
// rewrites scripts/cilocal, .gitleaks.toml or ci.yml itself changes nothing
// the Secret scan and Local verification jobs do, and a fork's head fails.
func TestCIRunsOnlyTrustedCode(test *testing.T) {
	test.Parallel()
	text, err := os.ReadFile(filepath.Join("..", "..", "..", ".github", "workflows", "ci.yml"))
	if err != nil {
		test.Fatal(err)
	}
	requireNone(test, verify.TrustProblems(string(text)))
	for _, want := range []string{"cilocal secret-scan", "cilocal check --claim", "cilocal check\n"} {
		if !strings.Contains(string(text), want) {
			test.Errorf("ci.yml no longer runs %q", want)
		}
	}
}
