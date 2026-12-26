// Package view renders the SubFrame web pages and Datastar SSE fragments using packages/uikit.
package view

import (
	"context"
	"fmt"
	"net/http"
	"net/url"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/packages/uikit"
)

const (
	tocMinDepth = 2
	tocMaxDepth = 3
)

// State holds per-request rendering metadata injected by the UI route handler.
type State struct {
	AppName     string
	PublicURL   *url.URL
	RepoURL     string
	RepoPrivate bool
	Theme       string
	Path        string
}

type stateKey struct{}

// WithState attaches layout state to ctx.
func WithState(ctx context.Context, state State) context.Context {
	return context.WithValue(ctx, stateKey{}, state)
}

// StateFrom reads layout state from ctx.
func StateFrom(ctx context.Context) State {
	state, _ := ctx.Value(stateKey{}).(State)
	return state
}

// ThemeFrom reads the persisted theme cookie.
func ThemeFrom(request *http.Request) string { return uikit.ThemeFrom(request) }

// PageMeta describes page-specific metadata for ShellLayout.
type PageMeta struct {
	Title       string
	Description string
	Path        string
	BodyClass   string
	IsDocs      bool
	Index       bool
}

// DocGroup groups navigation summaries under a sidebar heading.
type DocGroup struct {
	Name  string
	Items []apiclient.DocSummary
}

// GroupDocs preserves group order while grouping documentation summaries for the sidebar.
func GroupDocs(docs []apiclient.DocSummary) []DocGroup {
	groups := make([]DocGroup, 0)
	byName := map[string]int{}
	for _, item := range docs {
		index, ok := byName[item.Group]
		if !ok {
			index = len(groups)
			byName[item.Group] = index
			groups = append(groups, DocGroup{Name: item.Group})
		}
		groups[index].Items = append(groups[index].Items, item)
	}
	return groups
}

// TocHeadings filters headings to h2 and h3 for the right-hand table of contents.
func TocHeadings(headings []apiclient.Heading) []apiclient.Heading {
	out := make([]apiclient.Heading, 0, len(headings))
	for _, heading := range headings {
		if heading.Depth >= tocMinDepth && heading.Depth <= tocMaxDepth {
			out = append(out, heading)
		}
	}
	return out
}

// FormatDocNumber formats a 1-based page number as two zero-padded digits.
func FormatDocNumber(number int) string {
	return fmt.Sprintf("%02d", number)
}

// TocDepthClass returns the CSS class for a TOC entry depth.
func TocDepthClass(depth int) string {
	return fmt.Sprintf("d%d", depth)
}

// AbsoluteURL joins path onto the configured PublicURL.
func AbsoluteURL(state State, path string) string {
	return config.Absolute(state.PublicURL, path)
}
