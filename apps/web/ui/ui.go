// Package ui serves server-rendered templ pages, Datastar SSE actions, and static assets.
package ui

import (
	"log/slog"
	"net/http"
	"net/url"

	"github.com/a-h/templ"
	"github.com/starfederation/datastar-go/datastar"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/ui/routes"
	"github.com/jayleaton/recipe-kit/apps/web/ui/static"
)

// UI serves HTML pages and Datastar SSE actions over apiclient.Client.
type UI struct {
	gate      *apiclient.Gate
	api       apiclient.Client
	features  config.Features
	appName   string
	publicURL *url.URL
	repoURL   string
	secure    bool
	log       *slog.Logger
	csrf      *http.CrossOriginProtection
}

// New constructs UI. API and Gate are required.
func New(deps Deps) *UI {
	if deps.API == nil || deps.Gate == nil {
		panic("ui.New: API and Gate are required")
	}
	app := &UI{
		gate:      deps.Gate,
		api:       deps.API,
		features:  deps.Features,
		appName:   deps.AppName,
		publicURL: deps.PublicURL,
		repoURL:   deps.RepoURL,
		secure:    deps.Secure,
		log:       deps.Logger,
		csrf:      http.NewCrossOriginProtection(),
	}
	if app.appName == "" {
		app.appName = config.DefaultAppName
	}
	if app.log == nil {
		app.log = slog.Default()
	}
	return app
}

// Mux is the ServeMux interface accepted by Routes.
type Mux interface {
	Handle(pattern string, handler http.Handler)
}

// Routes registers all pages, Datastar actions, crawler files, and static assets.
func (app *UI) Routes(mux Mux) {
	page := func(policy apiclient.Policy, pattern string, handler handlerFunc) {
		mux.Handle(pattern, app.route(policy, handler))
	}
	action := func(policy apiclient.Policy, pattern string, handler handlerFunc) {
		mux.Handle(pattern, app.csrf.Handler(app.actionForm(app.route(policy, handler))))
	}

	mux.Handle("GET "+routes.Static, static.Handler())
	mux.Handle("GET /favicon.ico", app.rootAsset(static.FaviconICOFile, "image/x-icon"))
	mux.Handle("GET /favicon.svg", app.rootAsset(static.FaviconSVGFile, "image/svg+xml"))
	mux.Handle("GET /apple-touch-icon.png", app.rootAsset(static.TouchIconFile, "image/png"))
	mux.Handle("GET /og-card.png", app.rootAsset(static.OGCardFile, "image/png"))

	page(apiclient.Public, "GET /{$}", app.home)
	page(apiclient.Public, "GET "+config.AppRoutes.DocsMarkdown, app.docsMarkdown)
	page(apiclient.Public, "GET /docs", app.docsRedirect)
	page(apiclient.Public, "GET /docs/{slug...}", app.docsPage)
	page(apiclient.Public, "GET "+config.AppRoutes.LLMsTxt, app.llmsTxt)
	page(apiclient.Public, "GET "+config.AppRoutes.RobotsTxt, app.robotsTxt)
	page(apiclient.Public, "GET "+config.AppRoutes.SitemapXML, app.sitemapXML)

	action(apiclient.Public, "POST "+routes.ActionSearch, app.searchDocs)
	action(apiclient.Public, "POST "+routes.ActionScaffold, app.selectScaffold)

	page(apiclient.Public, "GET /", app.notFound)
}

// Handler returns the production HTTP handler wrapped with browser security headers.
func (app *UI) Handler() http.Handler {
	mux := http.NewServeMux()
	app.Routes(mux)
	return secure(mux, app.secure)
}

func isDatastar(request *http.Request) bool {
	return request.Header.Get("Datastar-Request") == "true"
}

func (app *UI) render(writer http.ResponseWriter, request *http.Request, status int, component templ.Component) {
	writer.Header().Set("Content-Type", "text/html; charset=utf-8")
	writer.WriteHeader(status)
	if err := component.Render(request.Context(), writer); err != nil {
		app.log.ErrorContext(request.Context(), "ui: render", "path", request.URL.Path, "err", err)
	}
}

func (app *UI) patch(writer http.ResponseWriter, request *http.Request, status int, fallback templ.Component, fragments ...templ.Component) {
	if !isDatastar(request) {
		app.render(writer, request, status, fallback)
		return
	}
	sse := datastar.NewSSE(writer, request)
	for _, component := range fragments {
		if err := sse.PatchElementTempl(component); err != nil {
			app.log.WarnContext(request.Context(), "ui: patch", "path", request.URL.Path, "err", err)
			return
		}
	}
}
