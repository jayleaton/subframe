// Package platform loads deploy/platform.yaml and compiles it into a Railway
// Infrastructure as Code graph for SubFrame's stateless web service.
package platform

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"

	"go.yaml.in/yaml/v3"
)

// Profiles lists the supported environment topologies in deploy order.
var Profiles = [][]string{
	{"production"},
	{"staging", "production"},
	{"staging", "qa", "production"},
}

// Special values accepted by EnvSettings.PublicURL.
const (
	RailwayDomain = "railway"
	ManualValue   = "manual"
)

// Config models deploy/platform.yaml.
type Config struct {
	Version        int                    `yaml:"version"`
	Project        string                 `yaml:"project"`
	Workspace      string                 `yaml:"workspace"`
	Repo           string                 `yaml:"repo"`
	Environments   Environments           `yaml:"environments"`
	Region         string                 `yaml:"region"`
	PerEnvironment map[string]EnvSettings `yaml:"per_environment"`
	Resources      Resources              `yaml:"resources"`
	Unmanaged      []string               `yaml:"unmanaged_variables"`
}

// Environments decodes either a YAML list or a comma-separated string.
type Environments []string

// UnmarshalYAML implements yaml.Unmarshaler.
func (environments *Environments) UnmarshalYAML(node *yaml.Node) error {
	var list []string
	if node.Kind == yaml.ScalarNode {
		for item := range strings.SplitSeq(node.Value, ",") {
			if trimmed := strings.TrimSpace(item); trimmed != "" {
				list = append(list, trimmed)
			}
		}
	} else if err := node.Decode(&list); err != nil {
		return err
	}
	*environments = list
	return nil
}

// EnvSettings holds per-environment origin overrides.
type EnvSettings struct {
	PublicURL string `yaml:"public_url"`
}

// Resources holds per-service container caps.
type Resources struct {
	Web Size `yaml:"web"`
}

// Size defines one service's replica count and per-replica limits.
type Size struct {
	CPU      float64 `yaml:"cpu"`
	MemoryMB int     `yaml:"memory_mb"`
	Replicas int     `yaml:"replicas"`
}

const (
	defaultWebMemoryMB = 512
	minCPU             = 0.1
	maxCPU             = 32
	minMemoryMB        = 64
	maxMemoryMB        = 32 * 1024
	maxReplicas        = 50
)

var (
	defaults = Config{
		Version:      1,
		Project:      "subframe",
		Environments: Environments{"production"},
		Resources: Resources{
			Web: Size{CPU: 1, MemoryMB: defaultWebMemoryMB, Replicas: 1},
		},
	}
	projectName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9 ._-]{0,31}$`)
	httpsOrigin = regexp.MustCompile(`^https://[A-Za-z0-9.-]+(:[0-9]+)?$`)
	varPattern  = regexp.MustCompile(`^([A-Za-z0-9 ._-]+/)?[A-Za-z_*][A-Za-z0-9_*]*$`)
)

// Load reads, decodes, and validates deploy/platform.yaml from path.
func Load(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, err
	}
	return Parse(data)
}

// Parse decodes platform.yaml, applies defaults, and rejects unknown fields.
func Parse(data []byte) (Config, error) {
	cfg := defaults
	cfg.Resources = Resources{}
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	decoder.KnownFields(true)
	if err := decoder.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("platform.yaml: %w", err)
	}
	cfg.Resources.Web = cfg.Resources.Web.or(defaults.Resources.Web)
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// WithEnvOverrides applies non-mutating runtime overrides from PLATFORM_* env vars.
func (config Config) WithEnvOverrides(getenv func(string) string) Config {
	if value := strings.TrimSpace(getenv("PLATFORM_PROJECT")); value != "" {
		config.Project = value
	}
	if value := strings.TrimSpace(getenv("PLATFORM_WORKSPACE")); value != "" {
		config.Workspace = value
	}
	if value := strings.TrimSpace(getenv("PLATFORM_REGION")); value != "" {
		config.Region = value
	}
	if raw := strings.TrimSpace(getenv("PLATFORM_ENVIRONMENTS")); raw != "" {
		var list Environments
		for item := range strings.SplitSeq(raw, ",") {
			if trimmed := strings.TrimSpace(item); trimmed != "" {
				list = append(list, trimmed)
			}
		}
		if len(list) > 0 {
			config.Environments = list
		}
	}
	return config
}

func (size Size) or(fallback Size) Size {
	if size.CPU == 0 {
		size.CPU = fallback.CPU
	}
	if size.MemoryMB == 0 {
		size.MemoryMB = fallback.MemoryMB
	}
	if size.Replicas == 0 {
		size.Replicas = fallback.Replicas
	}
	return size
}

// Validate checks every field in config and joins all validation errors.
func (config Config) Validate() error {
	var errs []error
	add := func(format string, values ...any) { errs = append(errs, fmt.Errorf(format, values...)) }

	if config.Version != 1 {
		add("version must be 1, got %d", config.Version)
	}
	if !projectName.MatchString(config.Project) {
		add("project must be a Railway project name (1..32 chars of letters, digits, space . _ -), got %q", config.Project)
	}
	if config.Repo != "" {
		add("repo must be empty (upload mode via make railway-up keeps repository visibility decoupled), got %q", config.Repo)
	}
	if !slices.ContainsFunc(Profiles, func(profile []string) bool { return slices.Equal(profile, config.Environments) }) {
		add("environments must be one of production | staging,production | staging,qa,production, got %q", strings.Join(config.Environments, ","))
	}
	for env, settings := range config.PerEnvironment {
		if !slices.Contains(config.Environments, env) {
			add("per_environment.%s: %q is not in environments", env, env)
		}
		origin := settings.PublicURL
		if origin != "" && origin != RailwayDomain && origin != ManualValue && !httpsOrigin.MatchString(origin) {
			add("per_environment.%s.public_url must be %q, an https origin (https://host) or %q, got %q", env, RailwayDomain, ManualValue, origin)
		}
	}
	web := config.Resources.Web
	if web.CPU < minCPU || web.CPU > maxCPU {
		add("resources.web.cpu must be between %g and %d vCPU, got %g", minCPU, maxCPU, web.CPU)
	}
	if web.MemoryMB < minMemoryMB || web.MemoryMB > maxMemoryMB {
		add("resources.web.memory_mb must be between %d and %d, got %d", minMemoryMB, maxMemoryMB, web.MemoryMB)
	}
	if web.Replicas < 1 || web.Replicas > maxReplicas {
		add("resources.web.replicas must be between 1 and %d, got %d", maxReplicas, web.Replicas)
	}
	for _, pattern := range config.Unmanaged {
		if !varPattern.MatchString(pattern) {
			add("unmanaged_variables: %q must be NAME, NAME_* or service/NAME", pattern)
		}
	}
	return errors.Join(errs...)
}

// Settings returns env's effective settings with defaults applied.
func (config Config) Settings(env string) EnvSettings {
	settings := config.PerEnvironment[env]
	if settings.PublicURL == "" {
		settings.PublicURL = RailwayDomain
	}
	return settings
}

// HandSet lists env's variables left untouched because platform.yaml marks them manual.
func (config Config) HandSet(env string) []string {
	if config.Settings(env).PublicURL == ManualValue {
		return []string{ServiceWeb + "/PUBLIC_URL"}
	}
	return nil
}

// Has reports whether env is listed in config.Environments.
func (config Config) Has(env string) bool { return slices.Contains(config.Environments, env) }
