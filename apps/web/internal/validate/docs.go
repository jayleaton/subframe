package validate

import (
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	// MaxSearchQueryRunes bounds documentation search input length.
	MaxSearchQueryRunes = 200
	// MaxSearchLimit caps results per search call.
	MaxSearchLimit = 50
	// MaxDocPathLength bounds lookup paths for documentation pages.
	MaxDocPathLength = 256
)

var allowedLanguages = []string{"rust", "c", "cpp", "zig"}

// SearchDocs validates a documentation search query.
type SearchDocs struct {
	Query string `json:"query"`
	Limit int    `json:"limit,omitempty"`
}

// Validate checks SearchDocs shape constraints.
func (input *SearchDocs) Validate() error {
	input.Query = strings.TrimSpace(input.Query)
	fields := Fields{}
	fields.Add(utf8.RuneCountInString(input.Query) > MaxSearchQueryRunes, "query", "must be 200 characters or fewer")
	fields.Add(input.Limit < 0 || input.Limit > MaxSearchLimit, "limit", "must be between 0 and 50")
	return fields.Err()
}

// SelectLanguage validates a starter scaffold language selection.
type SelectLanguage struct {
	Language string `json:"language"`
}

// Validate checks that Language is one of the supported starter templates.
func (input *SelectLanguage) Validate() error {
	input.Language = strings.ToLower(strings.TrimSpace(input.Language))
	fields := Fields{}
	fields.Add(!slices.Contains(allowedLanguages, input.Language), "language", "must be one of rust, c, cpp, zig")
	return fields.Err()
}

// GetDoc validates a documentation page path lookup.
type GetDoc struct {
	Path string `json:"path"`
}

// Validate checks that Path is a non-empty root-relative docs path without traversal.
func (input *GetDoc) Validate() error {
	input.Path = strings.TrimSpace(input.Path)
	fields := Fields{}
	fields.Add(input.Path == "", "path", "is required")
	fields.Add(len(input.Path) > MaxDocPathLength, "path", "is too long")
	fields.Add(strings.Contains(input.Path, "..") || strings.ContainsRune(input.Path, '\\'), "path", "must not contain path traversal")
	return fields.Err()
}
