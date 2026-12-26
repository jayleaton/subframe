package api

import (
	"context"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
)

// Client implements apiclient.Client in-process by calling each api.Endpoint directly.
type Client struct {
	site *Site
}

var _ apiclient.Client = (*Client)(nil)

// NewClient constructs the in-process API client for apps/web/ui.
func NewClient(site *Site) *Client {
	return &Client{site: site}
}

// Landing returns landing page metadata, scaffolds, architecture, and receipts.
func (client *Client) Landing(ctx context.Context) (apiclient.LandingView, error) {
	return client.site.landing.Call(ctx, client.site.gate, NoInput{})
}

// SelectScaffold selects the requested starter language.
func (client *Client) SelectScaffold(ctx context.Context, input apiclient.SelectLanguage) (apiclient.ScaffoldSelection, error) {
	return client.site.scaffold.Call(ctx, client.site.gate, input)
}

// ListDocs returns the navigation summaries for all docs pages.
func (client *Client) ListDocs(ctx context.Context) ([]apiclient.DocSummary, error) {
	return client.site.docsList.Call(ctx, client.site.gate, NoInput{})
}

// GetDoc returns one rendered documentation page.
func (client *Client) GetDoc(ctx context.Context, input apiclient.GetDoc) (apiclient.DocPage, error) {
	return client.site.docsPage.Call(ctx, client.site.gate, input)
}

// GetDocMarkdown returns raw rewritten Markdown for one documentation page.
func (client *Client) GetDocMarkdown(ctx context.Context, input apiclient.GetDoc) (apiclient.MarkdownDocument, error) {
	return client.site.docsMarkdown.Call(ctx, client.site.gate, input)
}

// GetLLMsTxt returns the processed llms.txt document.
func (client *Client) GetLLMsTxt(ctx context.Context) (apiclient.MarkdownDocument, error) {
	return client.site.llmsTxt.Call(ctx, client.site.gate, NoInput{})
}

// SearchDocs executes a scored documentation search query.
func (client *Client) SearchDocs(ctx context.Context, input apiclient.SearchDocs) (apiclient.SearchResponse, error) {
	return client.site.docsSearch.Call(ctx, client.site.gate, input)
}

// SitemapPaths returns all indexable site paths.
func (client *Client) SitemapPaths(ctx context.Context) ([]string, error) {
	return client.site.sitemap.Call(ctx, client.site.gate, NoInput{})
}
