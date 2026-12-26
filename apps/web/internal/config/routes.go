package config

import "net/url"

// AppRoutes holds HTML and text page routes served by apps/web/ui.
var AppRoutes = struct {
	Home, Architecture, Receipts string
	Docs, DocsGettingStarted     string
	DocsABI, DocsLifecycle       string
	DocsVerification             string
	DocsMarkdown                 string
	LLMsTxt, RobotsTxt           string
	SitemapXML                   string
}{
	Home:               "/",
	Architecture:       "/#architecture",
	Receipts:           "/#receipts",
	Docs:               "/docs/",
	DocsGettingStarted: "/docs/guide/getting-started/",
	DocsABI:            "/docs/agent/abi-contract/",
	DocsLifecycle:      "/docs/agent/request-lifecycle/",
	DocsVerification:   "/docs/guide/verification-and-benchmarking/",
	DocsMarkdown:       "/docs.md",
	LLMsTxt:            "/llms.txt",
	RobotsTxt:          "/robots.txt",
	SitemapXML:         "/sitemap.xml",
}

// APIRoutes holds the JSON API endpoints under /api/core/v1 plus /healthz.
var APIRoutes = struct {
	Landing      string
	Scaffold     string
	DocsList     string
	DocsPage     string
	DocsMarkdown string
	DocsSearch   string
	LLMsTxt      string
	Sitemap      string
	Healthz      string
}{
	Landing:      "/api/core/v1/landing",
	Scaffold:     "/api/core/v1/scaffold",
	DocsList:     "/api/core/v1/docs",
	DocsPage:     "/api/core/v1/docs/page",
	DocsMarkdown: "/api/core/v1/docs/markdown",
	DocsSearch:   "/api/core/v1/docs/search",
	LLMsTxt:      "/api/core/v1/llms",
	Sitemap:      "/api/core/v1/sitemap",
	Healthz:      "/healthz",
}

// Absolute joins a root-relative path onto origin.
func Absolute(origin *url.URL, path string) string {
	if origin == nil {
		return path
	}
	return origin.JoinPath(path).String()
}
