package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const (
	exitOK        = 0
	exitError     = 1
	exitPending   = 2
	exitConfirm   = 3
	exitPreflight = 4
	exitUnhealthy = 5

	deploymentReadAttempts = 3
	deploymentRetryDelay   = 10 * time.Second
	healthTimeout          = 10 * time.Second
	healthRetryAttempts    = 4
	healthRetryDelay       = 5 * time.Second
	maxHealthBody          = 200
)

type exitErr struct {
	code int
	err  error
}

func (err exitErr) Error() string { return err.err.Error() }
func (err exitErr) Unwrap() error { return err.err }

func withCode(code int, format string, values ...any) error {
	return exitErr{code: code, err: fmt.Errorf(format, values...)}
}

func exitCode(err error) int {
	if err == nil {
		return exitOK
	}
	var coded exitErr
	if errors.As(err, &coded) {
		return coded.code
	}
	return exitError
}

type summary struct {
	OK           bool         `json:"ok"`
	Command      string       `json:"command"`
	Project      *projectInfo `json:"project,omitempty"`
	Source       string       `json:"source,omitempty"`
	Environments []envInfo    `json:"environments,omitempty"`
	Pending      int          `json:"pendingChanges"`
	Checks       []check      `json:"checks,omitempty"`
	NextSteps    []string     `json:"nextSteps"`
	Error        string       `json:"error,omitempty"`
	ExitCode     int          `json:"exitCode"`
}

type projectInfo struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	URL  string `json:"url"`
}

type envInfo struct {
	Name     string        `json:"name"`
	Services []serviceInfo `json:"services"`
}

type serviceInfo struct {
	Name       string `json:"name"`
	URL        string `json:"url,omitempty"`
	Deployment string `json:"deployment,omitempty"`
	Health     string `json:"health"`
}

func (runner *setup) next(format string, values ...any) {
	step := fmt.Sprintf(format, values...)
	for _, existing := range runner.sum.NextSteps {
		if existing == step {
			return
		}
	}
	runner.sum.NextSteps = append(runner.sum.NextSteps, step)
}

func (runner *setup) finish(err error) int {
	code := exitCode(err)
	runner.sum.ExitCode = code
	runner.sum.OK = err == nil
	if runner.sum.NextSteps == nil {
		runner.sum.NextSteps = []string{}
	}
	if err != nil {
		runner.sum.Error = err.Error()
	}
	if runner.project != nil {
		runner.sum.Project = &projectInfo{
			ID:   runner.project.ID,
			Name: runner.project.Name,
			URL:  "https://railway.com/project/" + runner.project.ID,
		}
	}
	if runner.jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(runner.sum)
		return code
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "railway-setup:", err)
	}
	if len(runner.sum.NextSteps) > 0 {
		runner.say("\nNext steps:")
		for index, nextStep := range runner.sum.NextSteps {
			runner.say("  %d. %s", index+1, nextStep)
		}
	}
	return code
}

type deployment struct {
	ID     string `json:"id"`
	Status string `json:"status"`
}

func (runner *setup) deployments(ctx context.Context, svc, env string) ([]deployment, error) {
	var list []deployment
	var err error
	for attempt := range deploymentReadAttempts {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(deploymentRetryDelay):
			}
		}
		if err = runner.rw.json(ctx, &list, "deployment", "list", "--service", svc, "--environment", env); err == nil {
			return list, nil
		}
	}
	return nil, err
}

func (runner *setup) deploymentStatus(ctx context.Context, svc, env string) (string, error) {
	list, err := runner.deployments(ctx, svc, env)
	if err != nil || len(list) == 0 {
		return "", err
	}
	return list[0].Status, nil
}

func settled(status string) bool {
	switch status {
	case "", "SUCCESS", "FAILED", "CRASHED", "REMOVED", "SKIPPED":
		return true
	}
	return false
}

func (runner *setup) health(ctx context.Context, wait time.Duration, envs []string) error {
	if runner.project == nil {
		return errors.New("the project does not exist yet")
	}
	client := runner.healthClient
	if client == nil {
		client = &http.Client{Timeout: healthTimeout}
	}
	lookupStatus := runner.deploymentStatus
	if runner.statusFn != nil {
		lookupStatus = runner.statusFn
	}
	lookupDomain := runner.domain
	if runner.domainFn != nil {
		lookupDomain = runner.domainFn
	}
	formatURL := func(host string) string { return "https://" + host }
	if runner.baseURLFn != nil {
		formatURL = runner.baseURLFn
	}

	deadline := time.Now().Add(wait)
	var bad []string
	runner.sum.Environments = nil
	for _, env := range envs {
		info := envInfo{Name: env}
		for _, svc := range runner.cfg.PublicServices() {
			service := serviceInfo{Name: svc, Health: "unknown"}
			if runner.project.Environments[env] == "" || runner.project.Services[svc] == "" {
				service.Health = "not deployed"
				bad = append(bad, env+"/"+svc+": missing")
				info.Services = append(info.Services, service)
				continue
			}
			status, err := lookupStatus(ctx, svc, env)
			for err == nil && !settled(status) && time.Now().Before(deadline) {
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-time.After(pollInterval):
				}
				status, err = lookupStatus(ctx, svc, env)
			}
			service.Deployment = status
			if domain, _ := lookupDomain(ctx, svc, env); domain != "" {
				service.URL = formatURL(domain)
			}
			switch {
			case err != nil:
				bad = append(bad, fmt.Sprintf("%s/%s: %v", env, svc, err))
			case status == "":
				service.Health = "not deployed"
				bad = append(bad, env+"/"+svc+": no deployment")
			case status != "SUCCESS":
				service.Health = "unhealthy"
				bad = append(bad, fmt.Sprintf("%s/%s: deployment status %s", env, svc, status))
			case service.URL == "":
				bad = append(bad, env+"/"+svc+": no public domain")
			default:
				code, body := probeHealthz(ctx, client, service.URL)
				if code == http.StatusOK {
					service.Health = "ok"
				} else {
					service.Health = "unhealthy"
					bad = append(bad, fmt.Sprintf("%s/%s: deployment %s, /healthz %d %s", env, svc, status, code, body))
				}
			}
			runner.say("  %-11s %-6s %-9s %s/healthz %s", env, svc, service.Health, service.URL, strings.ToLower(status))
			info.Services = append(info.Services, service)
		}
		runner.sum.Environments = append(runner.sum.Environments, info)
	}
	if len(bad) > 0 {
		runner.next("Check failing deployment logs: railway logs --service web --environment production")
		return withCode(exitUnhealthy, "unhealthy: %s", strings.Join(bad, "; "))
	}
	return nil
}

func probeHealthz(ctx context.Context, client *http.Client, baseURL string) (int, string) {
	code, body := 0, ""
	for attempt := range healthRetryAttempts {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return code, body
			case <-time.After(healthRetryDelay):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/healthz", nil)
		if err != nil {
			return 0, err.Error()
		}
		resp, err := client.Do(req)
		if err != nil {
			body = err.Error()
			continue
		}
		data, _ := io.ReadAll(io.LimitReader(resp.Body, maxHealthBody))
		_ = resp.Body.Close()
		code, body = resp.StatusCode, strings.TrimSpace(string(data))
		if code == http.StatusOK {
			break
		}
	}
	return code, body
}
