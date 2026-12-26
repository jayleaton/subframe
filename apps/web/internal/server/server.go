// Package server composes the HTTP handler: middleware, /healthz, the JSON API, and the UI.
package server

import (
	"log/slog"
	"net/http"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/internal/api"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
)

// Deps holds the wired server components.
type Deps struct {
	Config config.Config
	Log    *slog.Logger
	Site   *api.Site
	UI     http.Handler
}

// New composes the root HTTP handler. The JSON API and /healthz are hidden
// from browsers (apiOnly); browsers interact exclusively with the UI.
func New(deps Deps) http.Handler {
	apiMux := http.NewServeMux()
	deps.Site.Routes(apiMux)

	mux := http.NewServeMux()
	mux.Handle("GET "+config.APIRoutes.Healthz, apiOnly(healthz()))
	mux.Handle(apiPrefix, apiOnly(hideMethods(apiMux)))
	mux.Handle(strings.TrimSuffix(apiPrefix, "/"), http.NotFoundHandler())
	if deps.UI != nil {
		mux.Handle("/", deps.UI)
	}
	return securityHeaders(logRequests(deps.Log, recoverPanics(deps.Log, mux)))
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		header := writer.Header()
		header.Set("Cache-Control", "no-store")
		header.Set("X-Content-Type-Options", "nosniff")
		header.Set("X-Frame-Options", "DENY")
		next.ServeHTTP(writer, request)
	})
}

func healthz() http.HandlerFunc {
	return func(writer http.ResponseWriter, _ *http.Request) {
		api.WriteData(writer, http.StatusOK, map[string]string{"status": "ok"})
	}
}
