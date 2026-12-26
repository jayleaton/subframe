// Package static embeds browser assets and composes the cache-busted site stylesheet.
package static

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"net/http"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/ui/routes"
	"github.com/jayleaton/recipe-kit/packages/uikit"
)

const (
	// DatastarVersion is the pinned Datastar client bundle version.
	DatastarVersion = "1.0.4"
	// DatastarFile is the embedded Datastar module script filename.
	DatastarFile = "datastar-1.0.4.js"
	// SiteScriptFile is the progressive-enhancement client script filename.
	SiteScriptFile = "site.js"
	// CSSFile is the composed site stylesheet served at /static/site.css.
	CSSFile = "site.css"
	// FaviconICOFile is the 32x32 ICO favicon filename.
	FaviconICOFile = "favicon.ico"
	// FaviconSVGFile is the SVG favicon filename.
	FaviconSVGFile = "favicon.svg"
	// TouchIconFile is the 180x180 Apple touch icon filename.
	TouchIconFile = "apple-touch-icon.png"
	// OGCardFile is the 1200x630 Open Graph PNG card filename.
	OGCardFile = "og-card.png"
	// PreloadFontFile is the primary display font preloaded in <head>.
	PreloadFontFile = "fonts/space-grotesk.woff2"
)

const versionHashBytes = 8

//go:embed datastar-1.0.4.js site.js favicon.ico favicon.svg apple-touch-icon.png og-card.png fonts/*
var assetFS embed.FS

//go:embed code.css chrome.css landing.css docs.css
var stylesFS embed.FS

//go:embed subframe-hero-explainer.svg
var heroExplainerSVG string

var (
	combinedCSS []byte
	versions    map[string]string
)

func init() {
	combinedCSS = buildSiteCSS()
	versions = map[string]string{
		CSSFile: shortHash(combinedCSS),
	}
	_ = fs.WalkDir(assetFS, ".", func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		data, readErr := assetFS.ReadFile(path)
		if readErr != nil {
			return readErr
		}
		versions[path] = shortHash(data)
		return nil
	})
}

func buildSiteCSS() []byte {
	var out bytes.Buffer
	out.Write(uikit.ThemeCSS())
	out.WriteByte('\n')
	out.Write(uikit.BaseCSS())
	for _, name := range []string{"code.css", "chrome.css", "landing.css", "docs.css"} {
		data, err := stylesFS.ReadFile(name)
		if err != nil {
			continue
		}
		out.WriteByte('\n')
		out.Write(data)
	}
	return out.Bytes()
}

func shortHash(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:versionHashBytes])
}

// HeroExplainerSVG returns the CSP-clean animated hero assembly SVG markup.
func HeroExplainerSVG() string { return heroExplainerSVG }

// URL returns the cache-busted /static/... path for an embedded asset.
func URL(name string) string {
	return routes.Static + name + "?v=" + versions[name]
}

// ReadAsset reads an embedded root-served asset such as favicon.ico or og-card.png.
func ReadAsset(name string) ([]byte, error) {
	return assetFS.ReadFile(name)
}

// Handler serves embedded assets and the composed stylesheet under /static/.
func Handler() http.Handler {
	fileServer := http.StripPrefix(routes.Static, http.FileServerFS(assetFS))
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		name := strings.TrimPrefix(request.URL.Path, routes.Static)
		version, ok := versions[name]
		if !ok {
			http.NotFound(writer, request)
			return
		}
		if queryVersion := request.URL.Query().Get("v"); queryVersion != "" && queryVersion == version {
			writer.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		} else {
			writer.Header().Set("Cache-Control", "public, max-age=604800")
		}
		if name == CSSFile {
			writer.Header().Set("Content-Type", "text/css; charset=utf-8")
			writer.WriteHeader(http.StatusOK)
			_, _ = writer.Write(combinedCSS)
			return
		}
		fileServer.ServeHTTP(writer, request)
	})
}
