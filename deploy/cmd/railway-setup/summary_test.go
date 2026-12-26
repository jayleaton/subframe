package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/jayleaton/recipe-kit/deploy/platform"
)

func TestHealthRejectsNonSuccessEvenWhenHealthzReturnsOK(test *testing.T) {
	test.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path == "/healthz" {
			writer.WriteHeader(http.StatusOK)
			_, _ = writer.Write([]byte(`{"data":{"status":"ok"},"error":null}`))
			return
		}
		http.NotFound(writer, request)
	}))
	test.Cleanup(server.Close)
	host := strings.TrimPrefix(server.URL, "http://")

	nonSuccessStatuses := []string{"FAILED", "CRASHED", "DEPLOYING", "BUILDING", "REMOVED", "SKIPPED"}
	for _, deploymentStatus := range nonSuccessStatuses {
		test.Run(deploymentStatus, func(subtest *testing.T) {
			subtest.Parallel()

			runner := &setup{
				cfg: platform.Config{
					Project:      "subframe",
					Environments: platform.Environments{"production"},
				},
				out: io.Discard,
				project: &project{
					ID:           "proj-1",
					Name:         "subframe",
					Environments: map[string]string{"production": "env-prod"},
					Services:     map[string]string{platform.ServiceWeb: "svc-web"},
				},
				statusFn: func(context.Context, string, string) (string, error) {
					return deploymentStatus, nil
				},
				domainFn: func(context.Context, string, string) (string, error) {
					return host, nil
				},
				baseURLFn:    func(rawHost string) string { return "http://" + rawHost },
				healthClient: server.Client(),
			}

			err := runner.health(context.Background(), 0, runner.targetEnvs(""))
			if err == nil {
				subtest.Fatalf("expected error for deployment status %s, got nil", deploymentStatus)
			}
			if got := exitCode(err); got != exitUnhealthy {
				subtest.Fatalf("exitCode = %d, want %d (err: %v)", got, exitUnhealthy, err)
			}
			if !strings.Contains(err.Error(), "deployment status "+deploymentStatus) {
				subtest.Fatalf("error %q does not mention deployment status %s", err.Error(), deploymentStatus)
			}
			if len(runner.sum.Environments) != 1 || len(runner.sum.Environments[0].Services) != 1 {
				subtest.Fatalf("unexpected summary environments: %+v", runner.sum.Environments)
			}
			service := runner.sum.Environments[0].Services[0]
			if service.Health != "unhealthy" {
				subtest.Fatalf("service.Health = %q, want %q", service.Health, "unhealthy")
			}
			if service.Deployment != deploymentStatus {
				subtest.Fatalf("service.Deployment = %q, want %q", service.Deployment, deploymentStatus)
			}
		})
	}

	test.Run("SUCCESS", func(subtest *testing.T) {
		subtest.Parallel()

		runner := &setup{
			cfg: platform.Config{
				Project:      "subframe",
				Environments: platform.Environments{"production"},
			},
			out: io.Discard,
			project: &project{
				ID:           "proj-1",
				Name:         "subframe",
				Environments: map[string]string{"production": "env-prod"},
				Services:     map[string]string{platform.ServiceWeb: "svc-web"},
			},
			statusFn: func(context.Context, string, string) (string, error) {
				return "SUCCESS", nil
			},
			domainFn: func(context.Context, string, string) (string, error) {
				return host, nil
			},
			baseURLFn:    func(rawHost string) string { return "http://" + rawHost },
			healthClient: server.Client(),
		}

		if err := runner.health(context.Background(), 0, runner.targetEnvs("")); err != nil {
			subtest.Fatalf("expected nil error for SUCCESS + 200 /healthz, got %v", err)
		}
		if service := runner.sum.Environments[0].Services[0]; service.Health != "ok" {
			subtest.Fatalf("service.Health = %q, want %q", service.Health, "ok")
		}
	})
}

func TestHealthSingleEnvironmentFilter(test *testing.T) {
	test.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path == "/healthz" {
			writer.WriteHeader(http.StatusOK)
			_, _ = writer.Write([]byte(`{"data":{"status":"ok"},"error":null}`))
			return
		}
		http.NotFound(writer, request)
	}))
	test.Cleanup(server.Close)
	host := strings.TrimPrefix(server.URL, "http://")

	newRunner := func(checkedEnvs *[]string) *setup {
		return &setup{
			cfg: platform.Config{
				Project:      "subframe",
				Environments: platform.Environments{"staging", "production"},
			},
			out: io.Discard,
			project: &project{
				ID:           "proj-1",
				Name:         "subframe",
				Environments: map[string]string{"staging": "env-stg", "production": "env-prod"},
				Services:     map[string]string{platform.ServiceWeb: "svc-web"},
			},
			statusFn: func(_ context.Context, _ string, env string) (string, error) {
				*checkedEnvs = append(*checkedEnvs, env)
				if env == "staging" {
					return "SUCCESS", nil
				}
				return "", nil
			},
			domainFn: func(_ context.Context, _ string, env string) (string, error) {
				if env == "staging" {
					return host, nil
				}
				return "", nil
			},
			baseURLFn:    func(rawHost string) string { return "http://" + rawHost },
			healthClient: server.Client(),
		}
	}

	test.Run("only staging ignores undeployed production", func(subtest *testing.T) {
		subtest.Parallel()

		var checked []string
		runner := newRunner(&checked)
		envs := runner.targetEnvs("staging")
		if !slices.Equal(envs, []string{"staging"}) {
			subtest.Fatalf("targetEnvs(staging) = %v, want [staging]", envs)
		}
		if err := runner.health(context.Background(), 0, envs); err != nil {
			subtest.Fatalf("health(staging) returned error: %v", err)
		}
		if !slices.Equal(checked, []string{"staging"}) {
			subtest.Fatalf("checked envs = %v, want [staging]", checked)
		}
		if len(runner.sum.Environments) != 1 || runner.sum.Environments[0].Name != "staging" {
			subtest.Fatalf("summary environments = %+v, want only staging", runner.sum.Environments)
		}
		if service := runner.sum.Environments[0].Services[0]; service.Health != "ok" {
			subtest.Fatalf("staging service.Health = %q, want ok", service.Health)
		}
	})

	test.Run("all environments fails when production is undeployed", func(subtest *testing.T) {
		subtest.Parallel()

		var checked []string
		runner := newRunner(&checked)
		envs := runner.targetEnvs("")
		if !slices.Equal(envs, []string{"staging", "production"}) {
			subtest.Fatalf("targetEnvs(\"\") = %v, want [staging production]", envs)
		}
		err := runner.health(context.Background(), 0, envs)
		if err == nil {
			subtest.Fatalf("expected error when production is undeployed, got nil")
		}
		if got := exitCode(err); got != exitUnhealthy {
			subtest.Fatalf("exitCode = %d, want %d (err: %v)", got, exitUnhealthy, err)
		}
		if !slices.Equal(checked, []string{"staging", "production"}) {
			subtest.Fatalf("checked envs = %v, want [staging production]", checked)
		}
	})
}
