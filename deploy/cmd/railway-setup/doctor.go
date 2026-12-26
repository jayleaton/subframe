package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

type check struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
	Fix    string `json:"fix,omitempty"`
}

func (runner *setup) report(item check) {
	runner.sum.Checks = append(runner.sum.Checks, item)
	mark := map[string]string{"ok": "✓", "warn": "!", "fail": "✗"}[item.Status]
	runner.say("  %s %-16s %s", mark, item.Name, item.Detail)
	if item.Fix != "" && item.Status != "ok" {
		runner.say("    fix: %s", item.Fix)
	}
}

func (runner *setup) doctor(ctx context.Context) error {
	failed := false
	fail := func(item check) {
		item.Status = "fail"
		failed = true
		runner.report(item)
	}

	var who struct {
		Workspaces []struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"workspaces"`
	}
	if err := runner.rw.json(ctx, &who, "whoami"); err != nil {
		fail(check{Name: "railway login", Detail: "not logged in", Fix: "railway login"})
		return withCode(exitPreflight, "preflight failed")
	}
	versionOut, _ := runner.rw.output(ctx, nil, "--version")
	runner.report(check{
		Name:   "railway cli",
		Status: "ok",
		Detail: fmt.Sprintf("%s (authenticated, %d workspace(s))", strings.TrimSpace(string(versionOut)), len(who.Workspaces)),
	})

	if workspaceID, err := runner.workspaceID(ctx); err != nil {
		fail(check{
			Name:   "workspace",
			Detail: err.Error(),
			Fix:    "pass PLATFORM_WORKSPACE or --workspace (keep workspace: \"\" in git if private)",
		})
	} else {
		runner.report(check{Name: "workspace", Status: "ok", Detail: workspaceID})
	}

	if _, err := exec.LookPath("go"); err != nil {
		fail(check{
			Name:   "go",
			Detail: "go not on PATH (Railway CLI evaluates deploy/.railway/railway.go with Go)",
			Fix:    "install Go (version in mise.toml)",
		})
	} else {
		runner.report(check{Name: "go", Status: "ok", Detail: "found"})
	}

	dockerfile := filepath.Join(runner.root, "Dockerfile")
	if _, err := os.Stat(dockerfile); err != nil {
		fail(check{Name: "dockerfile", Detail: "root Dockerfile missing", Fix: "restore Dockerfile at repository root"})
	} else {
		runner.report(check{Name: "dockerfile", Status: "ok", Detail: "Dockerfile found"})
	}

	if err := runner.findProject(ctx); err != nil {
		fail(check{Name: "project", Detail: err.Error()})
	} else if runner.project == nil {
		runner.report(check{
			Name:   "project",
			Status: "ok",
			Detail: "does not exist yet: apply creates " + runner.cfg.Project,
		})
	} else {
		runner.report(check{
			Name:   "project",
			Status: "ok",
			Detail: runner.project.Name + " (" + runner.project.ID + ")",
		})
	}

	runner.report(check{
		Name:   "deploy source",
		Status: "ok",
		Detail: `repo: "" (upload mode via make railway-up; private repo untouched)`,
	})

	if failed {
		return withCode(exitPreflight, "preflight failed: fix the items marked ✗ above")
	}
	return nil
}
