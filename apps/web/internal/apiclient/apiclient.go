// Package apiclient is the API contract that apps/web/ui calls in-process.
// It carries no net/http imports: api.Client implements Client over api.Endpoint.Call.
package apiclient

import (
	"context"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/internal/validate"
)

// Client is the site and documentation API consumed by apps/web/ui.
type Client interface {
	Landing(ctx context.Context) (LandingView, error)
	SelectScaffold(ctx context.Context, input SelectLanguage) (ScaffoldSelection, error)
	ListDocs(ctx context.Context) ([]DocSummary, error)
	GetDoc(ctx context.Context, input GetDoc) (DocPage, error)
	GetDocMarkdown(ctx context.Context, input GetDoc) (MarkdownDocument, error)
	GetLLMsTxt(ctx context.Context) (MarkdownDocument, error)
	SearchDocs(ctx context.Context, input SearchDocs) (SearchResponse, error)
	SitemapPaths(ctx context.Context) ([]string, error)
}

// MarkdownDocument is returned by raw Markdown and llms.txt endpoints.
type MarkdownDocument struct {
	Content string `json:"content"`
}

// Domain types re-exported from services so UI and API share one definition.
type (
	Brand             = services.Brand
	Language          = services.Language
	ArchitecturePart  = services.ArchitecturePart
	Receipt           = services.Receipt
	ScaffoldSelection = services.ScaffoldSelection
	LandingView       = services.LandingView
	Heading           = services.Heading
	DocSection        = services.DocSection
	DocSummary        = services.DocSummary
	DocPage           = services.DocPage
	TextPart          = services.TextPart
	SearchResult      = services.SearchResult
	SearchResponse    = services.SearchResponse
)

// Input types validated by the API layer.
type (
	SearchDocs      = validate.SearchDocs
	SelectLanguage  = validate.SelectLanguage
	GetDoc          = validate.GetDoc
	ValidationError = validate.Error
)

// Error sentinels matched with errors.Is.
var (
	ErrValidation       = services.ErrValidation
	ErrForbidden        = services.ErrForbidden
	ErrNotFound         = services.ErrNotFound
	ErrConflict         = services.ErrConflict
	ErrDocNotFound      = services.ErrDocNotFound
	ErrLanguageNotFound = services.ErrLanguageNotFound
)

// Route access types shared with the UI route wrapper.
type (
	Caller = access.Caller
	Policy = access.Policy
	Gate   = access.Gate
)

// Shipped access policies and errors.
var (
	Public       = access.Public
	SignedIn     = access.SignedIn
	ErrSignedOut = access.ErrSignedOut
	ErrDenied    = access.ErrDenied
)
