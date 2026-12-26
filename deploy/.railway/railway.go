// Railway Infrastructure as Code entry point (Go authoring). The Railway CLI
// evaluates this file for one environment at a time:
//
//	railway config plan  --file deploy/.railway/railway.go --environment production
//	railway config apply --file deploy/.railway/railway.go --environment production
//
// Edit deploy/platform.yaml (desired state) or deploy/platform (graph mapping);
// run make railway-plan / make railway-apply to reconcile project, environments,
// domains, uploads, and health verification.
package main

import (
	"os"

	railway "github.com/railwayapp/railway-go-sdk"

	"github.com/jayleaton/recipe-kit/deploy/platform"
)

// Railway is called by the Railway CLI for the target environment.
func Railway(ctx railway.Context) platform.Project {
	path := os.Getenv("PLATFORM_CONFIG")
	if path == "" {
		path = "../platform.yaml"
	}
	cfg, err := platform.Load(path)
	if err != nil {
		panic(err)
	}
	cfg = cfg.WithEnvOverrides(os.Getenv)
	if err := cfg.Validate(); err != nil {
		panic(err)
	}
	project, err := cfg.Build(ctx.Environment)
	if err != nil {
		panic(err)
	}
	return project
}
