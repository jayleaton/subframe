package platform

import (
	"fmt"
	"strings"

	railway "github.com/railwayapp/railway-go-sdk"
)

// ServiceWeb is the Railway service name for apps/web.
const ServiceWeb = "web"

// AppPort is the container port apps/web listens on; Railway domains target it.
const AppPort = 3000

// DefaultDocsRoot is the container path holding README.md, llms.txt, docs/, and skills/.
const DefaultDocsRoot = "/srv"

const (
	maxRestarts           = 5
	webHealthcheckSeconds = 60
	bytesPerMiB           = 1 << 20
)

// PublicServices lists services that receive a Railway public domain.
func (config Config) PublicServices() []string {
	return []string{ServiceWeb}
}

// HasService reports whether name is part of the managed service graph.
func (config Config) HasService(name string) bool {
	return name == ServiceWeb
}

// Project wraps railway.Project to emit managed variable policy metadata.
type Project struct {
	railway.Project
	Ignore []string
}

// Graph returns the Railway IaC JSON graph evaluated by the Railway CLI.
func (project Project) Graph() map[string]any {
	graph := project.Project.Graph()
	graph["variables"] = map[string]any{"managed": true, "ignore": project.Ignore}
	return graph
}

// Build constructs the desired Railway graph for env.
func (config Config) Build(env string) (Project, error) {
	if !config.Has(env) {
		return Project{}, fmt.Errorf("environment %q is not in deploy/platform.yaml environments %v", env, []string(config.Environments))
	}
	settings := config.Settings(env)
	vars := map[string]any{
		"APP_ENV":   "production",
		"PORT":      fmt.Sprint(AppPort),
		"DOCS_ROOT": DefaultDocsRoot,
	}
	setPublicURL(vars, settings.PublicURL)

	var replicas any = config.Resources.Web.Replicas
	if config.Region != "" {
		replicas = map[string]any{config.Region: config.Resources.Web.Replicas}
	}

	webConfig := railway.ServiceConfig{
		"build": map[string]any{
			"builder":        "DOCKERFILE",
			"dockerfilePath": "Dockerfile",
		},
		"healthcheck":        "/healthz",
		"healthcheckTimeout": webHealthcheckSeconds,
		"replicas":           replicas,
		"deploy": map[string]any{
			"restartPolicyMaxRetries": maxRestarts,
			"limitOverride": map[string]any{
				"containers": map[string]any{
					"cpu":         config.Resources.Web.CPU,
					"memoryBytes": int64(config.Resources.Web.MemoryMB) * bytesPerMiB,
				},
			},
		},
		"env": vars,
	}

	var ignore []string
	for _, pattern := range config.Unmanaged {
		if service, _, scoped := strings.Cut(pattern, "/"); !scoped || config.HasService(service) {
			ignore = append(ignore, pattern)
		}
	}
	ignore = append(ignore, config.HandSet(env)...)

	web := railway.ServiceNamed(ServiceWeb, webConfig)
	return Project{
		Project: railway.ProjectNamed(config.Project, []any{web}),
		Ignore:  ignore,
	}, nil
}

func setPublicURL(vars map[string]any, value string) {
	switch value {
	case ManualValue:
	case RailwayDomain:
		vars["PUBLIC_URL"] = "https://${{RAILWAY_PUBLIC_DOMAIN}}"
	default:
		vars["PUBLIC_URL"] = value
	}
}
