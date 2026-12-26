package api

//go:generate go tool mockgen -source=site.go -destination=mocks/site.go -package=mocks

import (
	"context"
	"net/http"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/internal/validate"
)

// CatalogService is the consumer-defined port for landing page and scaffold operations.
type CatalogService interface {
	Landing(ctx context.Context) services.LandingView
	SelectScaffold(ctx context.Context, languageID string) (services.ScaffoldSelection, error)
}

// DocsService is the consumer-defined port for documentation and search operations.
type DocsService interface {
	ListPages(ctx context.Context) []services.DocSummary
	GetPage(ctx context.Context, pagePath string) (services.DocPage, error)
	GetMarkdown(ctx context.Context, markdownPath string) (string, error)
	GetLLMsTxt(ctx context.Context) string
	Search(ctx context.Context, query string, limit int) services.SearchResponse
	SitemapPaths(ctx context.Context) []string
}

// Site registers the JSON API endpoints for SubFrame's landing page, scaffolds, and docs.
type Site struct {
	catalog CatalogService
	docs    DocsService
	gate    *access.Gate

	landing      Endpoint[NoInput, services.LandingView]
	scaffold     Endpoint[validate.SelectLanguage, services.ScaffoldSelection]
	docsList     Endpoint[NoInput, []services.DocSummary]
	docsPage     Endpoint[validate.GetDoc, services.DocPage]
	docsMarkdown Endpoint[validate.GetDoc, apiclient.MarkdownDocument]
	docsSearch   Endpoint[validate.SearchDocs, services.SearchResponse]
	llmsTxt      Endpoint[NoInput, apiclient.MarkdownDocument]
	sitemap      Endpoint[NoInput, []string]
}

// NewSite constructs the Site API endpoints.
func NewSite(catalog CatalogService, docs DocsService, gate *access.Gate) *Site {
	site := &Site{
		catalog: catalog,
		docs:    docs,
		gate:    gate,
	}
	site.landing = Endpoint[NoInput, services.LandingView]{
		Method: http.MethodGet,
		Path:   config.APIRoutes.Landing,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, _ NoInput) (services.LandingView, error) {
			return site.catalog.Landing(request.Context()), nil
		},
	}
	site.scaffold = Endpoint[validate.SelectLanguage, services.ScaffoldSelection]{
		Method: http.MethodPost,
		Path:   config.APIRoutes.Scaffold,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, input validate.SelectLanguage) (services.ScaffoldSelection, error) {
			return site.catalog.SelectScaffold(request.Context(), input.Language)
		},
	}
	site.docsList = Endpoint[NoInput, []services.DocSummary]{
		Method: http.MethodGet,
		Path:   config.APIRoutes.DocsList,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, _ NoInput) ([]services.DocSummary, error) {
			return site.docs.ListPages(request.Context()), nil
		},
	}
	site.docsPage = Endpoint[validate.GetDoc, services.DocPage]{
		Method: http.MethodPost,
		Path:   config.APIRoutes.DocsPage,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, input validate.GetDoc) (services.DocPage, error) {
			return site.docs.GetPage(request.Context(), input.Path)
		},
	}
	site.docsMarkdown = Endpoint[validate.GetDoc, apiclient.MarkdownDocument]{
		Method: http.MethodPost,
		Path:   config.APIRoutes.DocsMarkdown,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, input validate.GetDoc) (apiclient.MarkdownDocument, error) {
			content, err := site.docs.GetMarkdown(request.Context(), input.Path)
			return apiclient.MarkdownDocument{Content: content}, err
		},
	}
	site.docsSearch = Endpoint[validate.SearchDocs, services.SearchResponse]{
		Method: http.MethodPost,
		Path:   config.APIRoutes.DocsSearch,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, input validate.SearchDocs) (services.SearchResponse, error) {
			return site.docs.Search(request.Context(), input.Query, input.Limit), nil
		},
	}
	site.llmsTxt = Endpoint[NoInput, apiclient.MarkdownDocument]{
		Method: http.MethodGet,
		Path:   config.APIRoutes.LLMsTxt,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, _ NoInput) (apiclient.MarkdownDocument, error) {
			return apiclient.MarkdownDocument{Content: site.docs.GetLLMsTxt(request.Context())}, nil
		},
	}
	site.sitemap = Endpoint[NoInput, []string]{
		Method: http.MethodGet,
		Path:   config.APIRoutes.Sitemap,
		Policy: access.Public,
		Handle: func(request *http.Request, _ access.Caller, _ NoInput) ([]string, error) {
			return site.docs.SitemapPaths(request.Context()), nil
		},
	}
	return site
}

// Routes mounts every Site endpoint onto mux.
func (site *Site) Routes(mux *http.ServeMux) {
	mux.Handle(site.landing.Pattern(), site.landing.Serve(site.gate))
	mux.Handle(site.scaffold.Pattern(), site.scaffold.Serve(site.gate))
	mux.Handle(site.docsList.Pattern(), site.docsList.Serve(site.gate))
	mux.Handle(site.docsPage.Pattern(), site.docsPage.Serve(site.gate))
	mux.Handle(site.docsMarkdown.Pattern(), site.docsMarkdown.Serve(site.gate))
	mux.Handle(site.docsSearch.Pattern(), site.docsSearch.Serve(site.gate))
	mux.Handle(site.llmsTxt.Pattern(), site.llmsTxt.Serve(site.gate))
	mux.Handle(site.sitemap.Pattern(), site.sitemap.Serve(site.gate))
}
