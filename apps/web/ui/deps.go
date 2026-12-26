package ui

import (
	"log/slog"
	"net/url"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
)

// Deps holds everything the UI needs from cmd/server.
type Deps struct {
	API       apiclient.Client
	Gate      *apiclient.Gate
	Features  config.Features
	AppName   string
	PublicURL *url.URL
	RepoURL   string
	Secure    bool
	Logger    *slog.Logger
}
