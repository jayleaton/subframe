package services

//go:generate go tool mockgen -source=docs.go -destination=mocks/docs.go -package=mocks

import (
	"context"
	"fmt"
	"net/url"
	"path"
	"regexp"
	"slices"
	"sort"
	"strings"
)

// ContentStore is the consumer-defined port DocsService reads repository docs from.
type ContentStore interface {
	ReadFile(relativePath string) ([]byte, error)
	ReadDir(relativePath string) ([]string, error)
	Exists(relativePath string) bool
}

// Heading is an anchorable heading extracted from a documentation page.
type Heading struct {
	ID    string `json:"id"`
	Text  string `json:"text"`
	Depth int    `json:"depth"`
}

// DocSection is a searchable heading-bounded section within a page.
type DocSection struct {
	ID      string `json:"id"`
	Heading string `json:"heading"`
	Text    string `json:"text"`
}

// DocSummary is the compact navigation entry for a documentation page.
type DocSummary struct {
	Number   int    `json:"number"`
	Source   string `json:"source"`
	Path     string `json:"path"`
	Group    string `json:"group"`
	NavTitle string `json:"navTitle"`
	Title    string `json:"title"`
}

// DocPage is a rendered documentation page with navigation and table of contents metadata.
type DocPage struct {
	Number       int          `json:"number"`
	Source       string       `json:"source"`
	Path         string       `json:"path"`
	MarkdownPath string       `json:"markdownPath"`
	SourceURL    string       `json:"sourceUrl"`
	Group        string       `json:"group"`
	NavTitle     string       `json:"navTitle"`
	Title        string       `json:"title"`
	Description  string       `json:"description"`
	Markdown     string       `json:"markdown"`
	HTML         string       `json:"html"`
	Headings     []Heading    `json:"headings"`
	Sections     []DocSection `json:"sections"`
	Previous     *DocSummary  `json:"previous,omitempty"`
	Next         *DocSummary  `json:"next,omitempty"`
}

// TextPart represents a plain or highlighted segment inside a search match.
type TextPart struct {
	Text      string `json:"text"`
	Highlight bool   `json:"highlight,omitempty"`
}

// SearchResult is one ranked documentation section matching a user query.
type SearchResult struct {
	Page        string     `json:"page"`
	Group       string     `json:"group"`
	Title       string     `json:"title"`
	URL         string     `json:"url"`
	TitleParts  []TextPart `json:"titleParts"`
	ExcerptPart []TextPart `json:"excerptParts"`
}

// SearchResponse is returned by DocsService.Search.
type SearchResponse struct {
	Query   string         `json:"query"`
	Status  string         `json:"status"`
	Results []SearchResult `json:"results"`
}

// DocsOptions configures documentation loading and link resolution.
type DocsOptions struct {
	RepoURL     string
	RepoPrivate bool
	VerifyLinks bool
}

type docEntry struct {
	source string
	path   string
	group  string
}

type searchItem struct {
	page  string
	group string
	title string
	url   string
	text  string
}

// DocsService loads, renders, and searches repository documentation from root docs/ and skills/.
type DocsService struct {
	pages      []DocPage
	byPath     map[string]DocPage
	byMarkdown map[string]string
	summaries  []DocSummary
	llmsTxt    string
	index      []searchItem
}

const (
	maxMetaDescription  = 200
	metaDescriptionTrim = 197
	frontmatterGroups   = 3
	linkFullEnd         = 1
	linkHrefStart       = 2
	linkHrefEnd         = 3
	linkTitleStart      = 4
	linkTitleEnd        = 5
)

var (
	guideOrder = []string{"getting-started", "writing-a-core", "rust-embedding", "primitives"}
	refOrder   = []string{
		"abi-contract",
		"any-language-abi",
		"cli-and-manifest",
		"request-lifecycle",
		"extensibility-recipes",
		"failure-modes",
		"verification",
	}
	acronyms           = map[string]string{"abi": "ABI", "cli": "CLI"}
	entityPattern      = regexp.MustCompile(`&#?\w+;`)
	schemePattern      = regexp.MustCompile(`^[a-zA-Z][a-zA-Z0-9+.-]*:`)
	mdLinkPattern      = regexp.MustCompile(`\]\(([^)\s]+)([ \t]+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\)`)
	fileExtPattern     = regexp.MustCompile(`\.\w+$|LICENSE$`)
	frontmatterFieldRe = regexp.MustCompile(`^(\w+):\s*"?(.*?)"?$`)
	firstParaPattern   = regexp.MustCompile(`<p>([\s\S]*?)</p>`)
)

// NewDocsService loads all documentation pages from store and builds the search index.
func NewDocsService(store ContentStore, options DocsOptions) (*DocsService, error) {
	entries, err := listEntries(store)
	if err != nil {
		return nil, err
	}
	pageBySource := make(map[string]string, len(entries))
	for _, entry := range entries {
		pageBySource[entry.source] = entry.path
	}

	service := &DocsService{
		pages:      make([]DocPage, 0, len(entries)),
		byPath:     make(map[string]DocPage, len(entries)),
		byMarkdown: make(map[string]string, len(entries)),
		summaries:  make([]DocSummary, 0, len(entries)),
	}

	for index, entry := range entries {
		rawBytes, readErr := store.ReadFile(entry.source)
		if readErr != nil {
			return nil, fmt.Errorf("read %s: %w", entry.source, readErr)
		}
		body, fields := parseFrontmatter(string(rawBytes))
		rewritten, linkErr := rewriteMarkdown(store, entry.source, body, pageBySource, options)
		if linkErr != nil {
			return nil, linkErr
		}
		renderedHTML, headings, renderErr := renderMarkdown(rewritten)
		if renderErr != nil {
			return nil, fmt.Errorf("render %s: %w", entry.source, renderErr)
		}

		title := entry.source
		for _, heading := range headings {
			if heading.Depth == 1 {
				title = heading.Text
				break
			}
		}
		description := fields["description"]
		if description == "" {
			if paraMatch := firstParaPattern.FindStringSubmatch(renderedHTML); len(paraMatch) > 1 {
				description = collapseSpaces(stripHTML(paraMatch[1]))
			}
		}
		description = trimMetaDescription(description)

		navTitle := deriveNavTitle(entry)
		mdPath := strings.TrimSuffix(entry.path, "/") + ".md"
		sections := splitSections(renderedHTML, title)

		if options.RepoPrivate && options.RepoURL != "" {
			renderedHTML = labelRepoLinks(renderedHTML, options.RepoURL)
		}
		markdownOut := rewritten
		if options.RepoPrivate && options.RepoURL != "" && strings.Contains(markdownOut, options.RepoURL) {
			markdownOut = strings.TrimRight(markdownOut, "\n") +
				"\n\n> The repository is private for now. Links to " + options.RepoURL + " need access.\n"
		}

		page := DocPage{
			Number:       index + 1,
			Source:       entry.source,
			Path:         entry.path,
			MarkdownPath: mdPath,
			SourceURL:    sourceURL(options.RepoURL, entry.source),
			Group:        entry.group,
			NavTitle:     navTitle,
			Title:        title,
			Description:  description,
			Markdown:     markdownOut,
			HTML:         renderedHTML,
			Headings:     headings,
			Sections:     sections,
		}
		service.pages = append(service.pages, page)
		service.summaries = append(service.summaries, DocSummary{
			Number:   page.Number,
			Source:   page.Source,
			Path:     page.Path,
			Group:    page.Group,
			NavTitle: page.NavTitle,
			Title:    page.Title,
		})
		if entry.source == "llms.txt" {
			service.llmsTxt = markdownOut
		}
	}

	for index := range service.pages {
		if index > 0 {
			prev := service.summaries[index-1]
			service.pages[index].Previous = &prev
		}
		if index+1 < len(service.pages) {
			next := service.summaries[index+1]
			service.pages[index].Next = &next
		}
		page := service.pages[index]
		service.byPath[page.Path] = page
		service.byMarkdown[page.MarkdownPath] = page.Markdown
		for _, section := range page.Sections {
			service.index = append(service.index, searchItem{
				page:  page.NavTitle,
				group: page.Group,
				title: section.Heading,
				url:   page.Path + "#" + section.ID,
				text:  section.Text,
			})
		}
	}

	return service, nil
}

// ListPages returns the ordered navigation summaries for every documentation page.
func (service *DocsService) ListPages(_ context.Context) []DocSummary {
	return slices.Clone(service.summaries)
}

// GetPage returns a rendered documentation page by canonical path (with or without trailing slash).
func (service *DocsService) GetPage(_ context.Context, pagePath string) (DocPage, error) {
	normalized := normalizeDocPath(pagePath)
	page, ok := service.byPath[normalized]
	if !ok {
		return DocPage{}, ErrDocNotFound
	}
	return page, nil
}

// GetMarkdown returns the raw rewritten Markdown for a `.md` route.
func (service *DocsService) GetMarkdown(_ context.Context, markdownPath string) (string, error) {
	cleanPath := "/" + strings.TrimLeft(strings.TrimSpace(markdownPath), "/")
	content, ok := service.byMarkdown[cleanPath]
	if !ok {
		return "", ErrDocNotFound
	}
	return content, nil
}

// GetLLMsTxt returns the processed root llms.txt document.
func (service *DocsService) GetLLMsTxt(_ context.Context) string {
	return service.llmsTxt
}

// SitemapPaths returns all indexable root-relative paths for sitemap.xml.
func (service *DocsService) SitemapPaths(_ context.Context) []string {
	paths := make([]string, 0, len(service.pages)+1)
	paths = append(paths, "/")
	for _, page := range service.pages {
		paths = append(paths, page.Path)
	}
	return paths
}

func listEntries(store ContentStore) ([]docEntry, error) {
	entries := []docEntry{{source: "README.md", path: "/docs/", group: "Start"}}

	guides, err := listMarkdownSlugs(store, "docs/guide", guideOrder)
	if err != nil {
		return nil, err
	}
	for _, slug := range guides {
		entries = append(entries, docEntry{
			source: "docs/guide/" + slug + ".md",
			path:   "/docs/guide/" + slug + "/",
			group:  "Guides",
		})
	}

	references, err := listMarkdownSlugs(store, "docs/agent", refOrder)
	if err != nil {
		return nil, err
	}
	for _, slug := range references {
		entries = append(entries, docEntry{
			source: "docs/agent/" + slug + ".md",
			path:   "/docs/agent/" + slug + "/",
			group:  "Reference",
		})
	}

	skillDirs, err := store.ReadDir("skills")
	if err != nil {
		return nil, fmt.Errorf("read skills directory: %w", err)
	}
	sort.Strings(skillDirs)
	for _, name := range skillDirs {
		skillSource := "skills/" + name + "/SKILL.md"
		if store.Exists(skillSource) {
			entries = append(entries, docEntry{
				source: skillSource,
				path:   "/docs/skills/" + name + "/",
				group:  "Agent skills",
			})
		}
	}

	entries = append(entries, docEntry{source: "llms.txt", path: "/docs/llms/", group: "Agent skills"})
	return entries, nil
}

func listMarkdownSlugs(store ContentStore, dir string, order []string) ([]string, error) {
	names, err := store.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read %s directory: %w", dir, err)
	}
	slugs := make([]string, 0, len(names))
	for _, name := range names {
		if strings.HasSuffix(name, ".md") {
			slugs = append(slugs, strings.TrimSuffix(name, ".md"))
		}
	}
	rankOf := func(slug string) int {
		if idx := slices.Index(order, slug); idx >= 0 {
			return idx
		}
		return len(order)
	}
	sort.Slice(slugs, func(left, right int) bool {
		leftRank, rightRank := rankOf(slugs[left]), rankOf(slugs[right])
		if leftRank != rightRank {
			return leftRank < rightRank
		}
		return slugs[left] < slugs[right]
	})
	return slugs, nil
}

func parseFrontmatter(text string) (string, map[string]string) {
	fields := map[string]string{}
	if !strings.HasPrefix(text, "---\n") {
		return text, fields
	}
	rest := text[len("---\n"):]
	endIndex := strings.Index(rest, "\n---\n")
	if endIndex < 0 {
		return text, fields
	}
	block := rest[:endIndex]
	for line := range strings.SplitSeq(block, "\n") {
		match := frontmatterFieldRe.FindStringSubmatch(line)
		if len(match) == frontmatterGroups {
			fields[match[1]] = match[2]
		}
	}
	return rest[endIndex+len("\n---\n"):], fields
}

func rewriteMarkdown(store ContentStore, source, text string, pages map[string]string, options DocsOptions) (string, error) {
	codeRanges := markdownCodeRanges([]byte(text))
	matches := mdLinkPattern.FindAllStringSubmatchIndex(text, -1)
	if len(matches) == 0 {
		return text, nil
	}
	var builder strings.Builder
	builder.Grow(len(text))
	cursor := 0
	for _, match := range matches {
		fullStart, fullEnd := match[0], match[linkFullEnd]
		if overlapsRanges(fullStart, fullEnd, codeRanges) {
			continue
		}
		href := text[match[linkHrefStart]:match[linkHrefEnd]]
		resolved, err := resolveLink(store, source, href, pages, options)
		if err != nil {
			return "", err
		}
		titleSuffix := ""
		if match[linkTitleStart] >= 0 {
			titleSuffix = text[match[linkTitleStart]:match[linkTitleEnd]]
		}
		builder.WriteString(text[cursor:fullStart])
		builder.WriteString("](")
		builder.WriteString(resolved)
		builder.WriteString(titleSuffix)
		builder.WriteByte(')')
		cursor = fullEnd
	}
	builder.WriteString(text[cursor:])
	return builder.String(), nil
}

func resolveLink(store ContentStore, source, href string, pages map[string]string, options DocsOptions) (string, error) {
	if schemePattern.MatchString(href) {
		if err := assertSafeURL(href); err != nil {
			return "", err
		}
		return href, nil
	}
	target, anchor, hasAnchor := strings.Cut(href, "#")
	hash := ""
	if hasAnchor {
		hash = "#" + anchor
	}
	if target == "" {
		return hash, nil
	}
	joined := path.Clean(path.Join(path.Dir(source), target))
	joined = strings.TrimSuffix(joined, "/")
	if pagePath, ok := pages[joined]; ok {
		return pagePath + hash, nil
	}
	if options.VerifyLinks && !store.Exists(joined) {
		return "", fmt.Errorf("%s: link to missing file %s", source, href)
	}
	return sourceURL(options.RepoURL, joined) + hash, nil
}

func assertSafeURL(href string) error {
	if entityPattern.MatchString(href) {
		return fmt.Errorf("character entity in markdown URL: %s", href)
	}
	parsed, err := url.Parse(href)
	if err != nil {
		return fmt.Errorf("invalid markdown URL %s: %w", href, err)
	}
	switch strings.ToLower(parsed.Scheme) {
	case "", "http", "https", "mailto":
		return nil
	default:
		return fmt.Errorf("unsafe URL scheme in markdown: %s", href)
	}
}

func sourceURL(repoURL, relativePath string) string {
	if relativePath == "" {
		return repoURL
	}
	kind := "tree"
	if fileExtPattern.MatchString(relativePath) {
		kind = "blob"
	}
	return strings.TrimRight(repoURL, "/") + "/" + kind + "/main/" + relativePath
}

func deriveNavTitle(entry docEntry) string {
	switch entry.source {
	case "README.md":
		return "Overview"
	case "llms.txt":
		return "llms.txt"
	}
	if entry.group == "Agent skills" {
		return path.Base(path.Dir(entry.source))
	}
	base := strings.TrimSuffix(path.Base(entry.source), ".md")
	words := strings.Split(base, "-")
	for index, word := range words {
		if replacement, ok := acronyms[word]; ok {
			words[index] = replacement
		}
	}
	label := strings.Join(words, " ")
	if label == "" {
		return label
	}
	return strings.ToUpper(label[:1]) + label[1:]
}

func normalizeDocPath(rawPath string) string {
	trimmed := strings.TrimSpace(rawPath)
	if trimmed == "" || trimmed == "/docs" || trimmed == "docs" {
		return "/docs/"
	}
	if !strings.HasPrefix(trimmed, "/") {
		trimmed = "/" + trimmed
	}
	if !strings.HasSuffix(trimmed, "/") {
		trimmed += "/"
	}
	return trimmed
}

func trimMetaDescription(text string) string {
	runes := []rune(text)
	if len(runes) <= maxMetaDescription {
		return text
	}
	return strings.TrimRight(string(runes[:metaDescriptionTrim]), " \t\n") + "..."
}
