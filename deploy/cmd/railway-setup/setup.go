package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"strings"
	"time"

	"github.com/jayleaton/recipe-kit/deploy/platform"
)

const (
	pollInterval          = 10 * time.Second
	envRateLimitWait      = 31 * time.Second
	envCreateMaxAttempts  = 4
	planChangesExitCode   = 2
	canonicalCustomDomain = "subframe.sh"
)

type setup struct {
	cfg          platform.Config
	cfgPath      string
	iacFile      string
	rw           *cli
	out          io.Writer
	apply        bool
	destruct     bool
	yes          bool
	jsonOut      bool
	root         string
	ws           string
	project      *project
	pending      int
	sum          summary
	statusFn     func(context.Context, string, string) (string, error)
	domainFn     func(context.Context, string, string) (string, error)
	baseURLFn    func(string) string
	healthClient *http.Client
}

type project struct {
	ID           string
	Name         string
	Workspace    string
	Environments map[string]string
	Services     map[string]string
}

type listedProject struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Workspace struct {
		ID   string `json:"id"`
		Name string `json:"name"`
	} `json:"workspace"`
	Environments edges `json:"environments"`
	Services     edges `json:"services"`
}

type edges struct {
	Edges []struct {
		Node struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"node"`
	} `json:"edges"`
}

func (list edges) byName() map[string]string {
	lookup := make(map[string]string, len(list.Edges))
	for _, edge := range list.Edges {
		lookup[edge.Node.Name] = edge.Node.ID
	}
	return lookup
}

func (runner *setup) say(format string, values ...any) {
	fmt.Fprintf(runner.out, format+"\n", values...)
}

func (runner *setup) change(format string, values ...any) {
	if runner.apply {
		runner.say("  ✓ "+format, values...)
		return
	}
	runner.pending++
	runner.say("  + "+format, values...)
}

func (runner *setup) workspaceID(ctx context.Context) (string, error) {
	if runner.ws != "" {
		return runner.ws, nil
	}
	var who struct {
		Workspaces []struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"workspaces"`
	}
	if err := runner.rw.json(ctx, &who, "whoami"); err != nil {
		return "", err
	}
	var names []string
	for _, workspace := range who.Workspaces {
		if runner.cfg.Workspace != "" && (workspace.ID == runner.cfg.Workspace || workspace.Name == runner.cfg.Workspace) {
			runner.ws = workspace.ID
			return runner.ws, nil
		}
		names = append(names, fmt.Sprintf("%q", workspace.Name))
	}
	if runner.cfg.Workspace == "" && len(who.Workspaces) == 1 {
		runner.ws = who.Workspaces[0].ID
		return runner.ws, nil
	}
	if runner.cfg.Workspace != "" {
		return "", fmt.Errorf("workspace %q not found; available: %s", runner.cfg.Workspace, strings.Join(names, ", "))
	}
	return "", fmt.Errorf("multiple workspaces available (%s); pass PLATFORM_WORKSPACE or --workspace", strings.Join(names, ", "))
}

func (runner *setup) findProject(ctx context.Context) error {
	workspaceID, err := runner.workspaceID(ctx)
	if err != nil {
		return err
	}
	var all []listedProject
	if err := runner.rw.json(ctx, &all, "list"); err != nil {
		return err
	}
	var hits []listedProject
	for _, item := range all {
		if item.Name == runner.cfg.Project && item.Workspace.ID == workspaceID {
			hits = append(hits, item)
		}
	}
	switch len(hits) {
	case 0:
		runner.project = nil
	case 1:
		hit := hits[0]
		runner.project = &project{
			ID:           hit.ID,
			Name:         hit.Name,
			Workspace:    hit.Workspace.Name,
			Environments: hit.Environments.byName(),
			Services:     hit.Services.byName(),
		}
		runner.rw.projectID = hit.ID
	default:
		return fmt.Errorf("%d projects named %q in this workspace: rename one", len(hits), runner.cfg.Project)
	}
	return nil
}

func (runner *setup) ensureProject(ctx context.Context) error {
	if err := runner.findProject(ctx); err != nil || runner.project != nil {
		if runner.project != nil {
			runner.say("project %s (%s)", runner.project.Name, runner.project.ID)
		}
		return err
	}
	workspaceID, err := runner.workspaceID(ctx)
	if err != nil {
		return err
	}
	if !runner.apply {
		runner.change("create project %q", runner.cfg.Project)
		return nil
	}
	if err := runner.confirm(fmt.Sprintf("Create Railway project %q?", runner.cfg.Project)); err != nil {
		return err
	}
	var res struct {
		ProjectCreate struct {
			ID string `json:"id"`
		} `json:"projectCreate"`
	}
	err = runner.rw.gql(ctx, `mutation($input: ProjectCreateInput!) { projectCreate(input: $input) { id } }`,
		map[string]any{"input": map[string]any{
			"name":                   runner.cfg.Project,
			"workspaceId":            workspaceID,
			"defaultEnvironmentName": "production",
			"isMonorepo":             true,
			"prDeploys":              false,
		}}, &res)
	if err != nil {
		return err
	}
	runner.change("created project %q (%s)", runner.cfg.Project, res.ProjectCreate.ID)
	if err := runner.findProject(ctx); err != nil {
		return err
	}
	if runner.project == nil {
		return fmt.Errorf("created project %s but it is not listed yet: re-run make railway-apply", res.ProjectCreate.ID)
	}
	return nil
}

func (runner *setup) ensureEnvironments(ctx context.Context) error {
	for _, env := range runner.cfg.Environments {
		if runner.project != nil && runner.project.Environments[env] != "" {
			continue
		}
		if runner.project == nil && env == "production" {
			continue
		}
		if !runner.apply {
			runner.change("create environment %s", env)
			continue
		}
		var err error
		for range envCreateMaxAttempts {
			err = runner.rw.gql(ctx, `mutation($input: EnvironmentCreateInput!) { environmentCreate(input: $input) { id } }`,
				map[string]any{"input": map[string]any{
					"projectId":          runner.project.ID,
					"name":               env,
					"skipInitialDeploys": true,
				}}, nil)
			if err == nil || !strings.Contains(strings.ToLower(err.Error()), "rate limit") {
				break
			}
			runner.say("  ... Railway rate limit on environment create; retrying in %s", envRateLimitWait)
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(envRateLimitWait):
			}
		}
		if err != nil {
			return fmt.Errorf("creating environment %s: %w", env, err)
		}
		runner.change("created environment %s", env)
	}
	if runner.project == nil {
		return nil
	}
	for name := range runner.project.Environments {
		if !runner.cfg.Has(name) && !strings.Contains(name, "-pr-") {
			runner.say("  ! environment %s exists on Railway but not in platform.yaml; leaving untouched", name)
		}
	}
	return runner.findProject(ctx)
}

func (runner *setup) iac(ctx context.Context, env string) error {
	if runner.project == nil || runner.project.Environments[env] == "" {
		runner.change("apply IaC graph to %s (new environment)", env)
		return nil
	}
	if !runner.apply {
		code, err := runner.rw.stream(ctx, "config", "plan", "--file", runner.iacFile, "--environment", env, "--detailed-exit-code")
		switch {
		case err != nil:
			return err
		case code == planChangesExitCode:
			runner.pending++
		case code != 0:
			return fmt.Errorf("railway config plan for %s failed with exit code %d", env, code)
		}
		return nil
	}
	args := []string{"config", "apply", "--file", runner.iacFile, "--environment", env, "--yes", "--json"}
	if runner.destruct {
		args = append(args, "--confirm-destructive")
	}
	out, runErr := runner.rw.output(ctx, nil, args...)
	failed := runErr != nil
	if runErr == nil || len(bytes.TrimSpace(out)) > 0 {
		failed = runner.renderApply(out) || failed
	}
	if runErr != nil || failed {
		hint := ""
		if !runner.destruct {
			hint = " (re-run with CONFIRM_DESTRUCTIVE=1 to allow intentional deletes)"
		}
		if runErr == nil {
			runErr = errors.New("some IaC changes failed")
		}
		return fmt.Errorf("railway config apply for %s: %w%s", env, runErr, hint)
	}
	return nil
}

func (runner *setup) renderApply(out []byte) bool {
	if len(bytes.TrimSpace(out)) == 0 {
		runner.say("  no changes")
		return false
	}
	var doc any
	if json.Unmarshal(out, &doc) != nil {
		runner.say("%s", tail(string(out)))
		return true
	}
	failed, seen := false, map[string]bool{}
	var walk func(value any)
	walk = func(value any) {
		switch typed := value.(type) {
		case []any:
			for _, element := range typed {
				walk(element)
			}
		case map[string]any:
			kind, _ := typed["kind"].(string)
			status, _ := typed["status"].(string)
			if kind != "" && status != "" {
				what, _ := typed["summary"].(string)
				if what == "" {
					what, _ = typed["path"].(string)
				}
				line := fmt.Sprintf("  %s %s %s", status, kind, what)
				if !seen[line] {
					seen[line] = true
					runner.say("%s", line)
				}
				failed = failed || status == "failed"
			}
			if msg, ok := typed["message"].(string); ok {
				severity, _ := typed["severity"].(string)
				if severity == "" {
					severity = "note"
				}
				line := fmt.Sprintf("  %s %s", strings.ToUpper(severity), msg)
				if !seen[line] && severity != "warning" {
					seen[line] = true
					runner.say("%s", line)
				}
			}
			for _, element := range typed {
				walk(element)
			}
		}
	}
	walk(doc)
	if len(seen) == 0 {
		runner.say("  no changes")
	}
	return failed
}

func (runner *setup) clearWatchPaths(ctx context.Context, env string) error {
	if runner.project == nil || runner.project.Environments[env] == "" {
		return nil
	}
	var cfg struct {
		Services map[string]struct {
			Build struct {
				WatchPatterns []string `json:"watchPatterns"`
			} `json:"build"`
		} `json:"services"`
	}
	if err := runner.rw.json(ctx, &cfg, "environment", "config", "--environment", env); err != nil {
		return err
	}
	services := map[string]any{}
	for _, svc := range runner.cfg.PublicServices() {
		serviceID := runner.project.Services[svc]
		if serviceID == "" || len(cfg.Services[serviceID].Build.WatchPatterns) == 0 {
			continue
		}
		services[serviceID] = map[string]any{"build": map[string]any{"watchPatterns": []string{}}}
		runner.change("%s/%s clear watch paths (upload mode)", env, svc)
	}
	if len(services) == 0 || !runner.apply {
		return nil
	}
	return runner.rw.gql(ctx,
		`mutation($env: String!, $patch: EnvironmentConfig) { environmentPatchCommit(environmentId: $env, patch: $patch, commitMessage: "railway-setup: upload mode has no watch paths") }`,
		map[string]any{"env": runner.project.Environments[env], "patch": map[string]any{"services": services}}, nil)
}

func (runner *setup) ensureDomains(ctx context.Context, env string) error {
	for _, svc := range runner.cfg.PublicServices() {
		if runner.project == nil || runner.project.Environments[env] == "" || runner.project.Services[svc] == "" {
			runner.change("generate a public domain for %s in %s", svc, env)
			continue
		}
		domain, err := runner.domain(ctx, svc, env)
		if err != nil {
			return err
		}
		if domain != "" {
			continue
		}
		if runner.apply {
			if _, err := runner.rw.output(ctx, nil, "domain", "--service", svc, "--environment", env, "--port", fmt.Sprint(platform.AppPort), "--json"); err != nil {
				return err
			}
			domain, _ = runner.domain(ctx, svc, env)
		}
		runner.change("%s/%s public domain %s", env, svc, domain)
	}
	return nil
}

func (runner *setup) domains(ctx context.Context, svc, env string) ([]string, error) {
	var res struct {
		Domains []struct {
			Domain string `json:"domain"`
		} `json:"domains"`
	}
	if err := runner.rw.json(ctx, &res, "domain", "list", "--service", svc, "--environment", env); err != nil {
		return nil, err
	}
	list := make([]string, 0, len(res.Domains))
	for _, entry := range res.Domains {
		if entry.Domain != "" {
			list = append(list, entry.Domain)
		}
	}
	return list, nil
}

func (runner *setup) domain(ctx context.Context, svc, env string) (string, error) {
	list, err := runner.domains(ctx, svc, env)
	if err != nil {
		return "", err
	}
	for _, item := range list {
		if strings.HasSuffix(item, ".up.railway.app") {
			return item, nil
		}
	}
	if len(list) > 0 {
		return list[0], nil
	}
	return "", nil
}

func (runner *setup) recordCustomDomainSteps(ctx context.Context) {
	if runner.project == nil || !runner.cfg.Has("production") {
		return
	}
	list, err := runner.domains(ctx, platform.ServiceWeb, "production")
	if err != nil {
		return
	}
	for _, item := range list {
		if strings.EqualFold(item, canonicalCustomDomain) {
			return
		}
	}
	runner.next(
		"Attach custom domain %s: run `railway domain %s --project %s --service %s --environment production --port %d`, add the returned CNAME/DNS record at your DNS provider, set `per_environment.production.public_url: https://%s` in deploy/platform.yaml, then re-run `make railway-apply`",
		canonicalCustomDomain,
		canonicalCustomDomain,
		runner.project.ID,
		platform.ServiceWeb,
		platform.AppPort,
		canonicalCustomDomain,
	)
}

func (runner *setup) upload(ctx context.Context, env string, missingOnly bool) error {
	if runner.project == nil || runner.project.Environments[env] == "" || runner.project.Services[platform.ServiceWeb] == "" {
		return fmt.Errorf("%s is not provisioned yet: run make railway-apply first", env)
	}
	message := uploadMessage(ctx, runner.root)
	var errs []error
	for _, svc := range runner.cfg.PublicServices() {
		if missingOnly {
			if status, err := runner.deploymentStatus(ctx, svc, env); err == nil && (status == "SUCCESS" || !settled(status)) {
				continue
			}
		}
		runner.say("== %s/%s: railway up", env, svc)
		code, err := runner.rw.streamIn(ctx, runner.root, "up", "--service", svc, "--environment", env, "--ci", "-m", message)
		switch {
		case err != nil:
			return err
		case code != 0:
			errs = append(errs, fmt.Errorf("railway up %s/%s failed (exit %d): check railway logs --service %s --environment %s", env, svc, code, svc, env))
		}
	}
	return errors.Join(errs...)
}

func uploadMessage(ctx context.Context, root string) string {
	const plain = "make railway-up"
	head, err := exec.CommandContext(ctx, "git", "-C", root, "rev-parse", "HEAD").Output()
	if err != nil {
		return plain
	}
	dirty, err := exec.CommandContext(ctx, "git", "-C", root, "status", "--porcelain").Output()
	if err != nil {
		return plain
	}
	sha := strings.TrimSpace(string(head))
	if len(bytes.TrimSpace(dirty)) > 0 {
		return plain + " (uncommitted changes on " + sha + ")"
	}
	return plain + " " + sha
}
