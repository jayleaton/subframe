// Package config loads environment configuration once at startup plus route definitions.
package config

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"strings"
)

// Env is the deployment environment (APP_ENV).
type Env string

const (
	Development Env = "development"
	Test        Env = "test"
	Production  Env = "production"
)

const (
	// DefaultAppName is the product display name when APP_NAME is unset.
	DefaultAppName = "SubFrame"
	// DefaultPort is the default HTTP listen port.
	DefaultPort = "3000"
	// DefaultPublicURL is the canonical public origin when PUBLIC_URL is unset.
	DefaultPublicURL = "https://subframe.sh"
	// DefaultRepoURL is the repository URL linked from documentation pages.
	DefaultRepoURL = "https://github.com/jayleaton/recipe-kit"
	// DefaultDocsRoot is the root directory containing README.md, llms.txt, docs/, and skills/.
	DefaultDocsRoot = "."
)

// Config holds validated startup settings.
type Config struct {
	Env         Env
	AppName     string
	Addr        string
	PublicURL   *url.URL
	InternalURL *url.URL
	DocsRoot    string
	RepoURL     string
	Features    Features
}

// Load reads and validates environment variables.
func Load(getenv func(string) string) (Config, error) {
	var errs []error
	get := func(key, fallback string) string {
		if value := strings.TrimSpace(getenv(key)); value != "" {
			return value
		}
		return fallback
	}

	cfg := Config{
		Env:      Env(get("APP_ENV", string(Development))),
		AppName:  get("APP_NAME", DefaultAppName),
		DocsRoot: get("DOCS_ROOT", DefaultDocsRoot),
		RepoURL:  strings.TrimRight(get("REPO_URL", DefaultRepoURL), "/"),
	}
	switch cfg.Env {
	case Development, Test, Production:
	default:
		errs = append(errs, fmt.Errorf("APP_ENV must be development, test or production, got %q", cfg.Env))
	}

	port := get("PORT", DefaultPort)
	cfg.Addr = net.JoinHostPort("0.0.0.0", port)

	publicRaw := get("PUBLIC_URL", DefaultPublicURL)
	var err error
	if cfg.PublicURL, err = parseOrigin("PUBLIC_URL", publicRaw); err != nil {
		errs = append(errs, err)
	}
	internalRaw := get("INTERNAL_URL", publicRaw)
	if cfg.InternalURL, err = parseOrigin("INTERNAL_URL", internalRaw); err != nil {
		errs = append(errs, err)
	}

	repoPrivate := !strings.EqualFold(get("REPO_PRIVATE", "true"), "false")
	cfg.Features = FeaturesFor(cfg.Env, repoPrivate)

	if len(errs) > 0 {
		return Config{}, fmt.Errorf("invalid config: %w", errors.Join(errs...))
	}
	return cfg, nil
}

func parseOrigin(key, raw string) (*url.URL, error) {
	if raw == "" {
		return nil, fmt.Errorf("%s is required", key)
	}
	parsed, err := url.Parse(strings.TrimRight(raw, "/"))
	if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" || parsed.Path != "" {
		return nil, fmt.Errorf("%s must be an http(s) origin without a path, got %q", key, raw)
	}
	return parsed, nil
}
