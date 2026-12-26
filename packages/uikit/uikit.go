// Package uikit provides shared templ components and design tokens.
// Components take plain strings and values and never import apps/.
package uikit

import (
	"fmt"
	"net/http"
	"strings"
)

// ThemeCookie stores the explicit dark or light theme preference.
const ThemeCookie = "theme"

// ThemeFrom reads the theme cookie: "dark", "light", or "" (follow system).
func ThemeFrom(request *http.Request) string {
	cookie, err := request.Cookie(ThemeCookie)
	if err == nil && (cookie.Value == "dark" || cookie.Value == "light") {
		return cookie.Value
	}
	return ""
}

// ThemeToggleExpr flips data-theme and persists the theme cookie via Datastar.
const ThemeToggleExpr = `const root = document.documentElement;` +
	` const dark = root.dataset.theme ? root.dataset.theme === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;` +
	` const next = dark ? 'light' : 'dark';` +
	` root.dataset.theme = next;` +
	` document.cookie = '` + ThemeCookie + `=' + next + '; path=/; max-age=31536000; samesite=lax' + (location.protocol === 'https:' ? '; secure' : '')`

// PostForm builds a Datastar expression that posts the enclosing form.
func PostForm(path string) string {
	return fmt.Sprintf("@post('%s', {contentType: 'form'})", jsPath(path))
}

// Post builds a Datastar expression that posts signals as JSON.
func Post(path string) string {
	return fmt.Sprintf("@post('%s')", jsPath(path))
}

// Get builds a Datastar expression for a GET SSE stream.
func Get(path string) string {
	return fmt.Sprintf("@get('%s')", jsPath(path))
}

func jsPath(path string) string {
	return strings.NewReplacer(
		`\`, `\\`,
		`'`, `\'`,
		"\n", `\n`,
		"\r", `\r`,
	).Replace(path)
}

// Document describes the HTML document head and shell attributes.
type Document struct {
	Lang           string
	Title          string
	Description    string
	SiteName       string
	CanonicalURL   string
	OGImageURL     string
	OGImageAlt     string
	Index          bool
	Theme          string
	BodyClass      string
	CSSURL         string
	DatastarURL    string
	SiteScriptURL  string
	FaviconICOURL  string
	FaviconSVGURL  string
	TouchIconURL   string
	PreloadFontURL string
}

// HeaderProps configures the top site navigation bar.
type HeaderProps struct {
	BrandName    string
	HomeHref     string
	ArchHref     string
	ReceiptsHref string
	DocsHref     string
	RepoURL      string
	RepoPrivate  bool
	IsDocs       bool
}

// FooterProps configures the bottom site footer.
type FooterProps struct {
	BrandName   string
	DocsHref    string
	LLMsHref    string
	RepoURL     string
	RepoPrivate bool
	IsDocs      bool
}

// SearchProps configures the docs search dialog.
type SearchProps struct {
	Action string
	Prompt string
}
