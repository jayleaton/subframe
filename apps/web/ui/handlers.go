package ui

import (
	"encoding/xml"
	"errors"
	"net/http"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/ui/static"
	"github.com/jayleaton/recipe-kit/apps/web/ui/view"
)

func (app *UI) home(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	landing, err := app.api.Landing(request.Context())
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	app.render(writer, request, http.StatusOK, view.LandingPage(landing))
}

func (app *UI) docsRedirect(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	http.Redirect(writer, request, config.AppRoutes.Docs, http.StatusMovedPermanently)
}

func (app *UI) docsPage(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	requestPath := request.URL.Path
	if strings.HasSuffix(requestPath, ".md") {
		app.serveMarkdown(writer, request, requestPath)
		return
	}
	if !strings.HasSuffix(requestPath, "/") {
		if _, err := app.api.GetDoc(request.Context(), apiclient.GetDoc{Path: requestPath + "/"}); err == nil {
			http.Redirect(writer, request, requestPath+"/", http.StatusMovedPermanently)
			return
		}
	}
	doc, err := app.api.GetDoc(request.Context(), apiclient.GetDoc{Path: requestPath})
	if err != nil {
		if isNotFoundOrInvalid(err) {
			app.render(writer, request, http.StatusNotFound, view.NotFoundPage())
			return
		}
		app.apiFailed(writer, request, err)
		return
	}
	docs, err := app.api.ListDocs(request.Context())
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	app.render(writer, request, http.StatusOK, view.DocsPage(docs, doc))
}

func (app *UI) docsMarkdown(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	app.serveMarkdown(writer, request, request.URL.Path)
}

func (app *UI) serveMarkdown(writer http.ResponseWriter, request *http.Request, markdownPath string) {
	doc, err := app.api.GetDocMarkdown(request.Context(), apiclient.GetDoc{Path: markdownPath})
	if err != nil {
		if isNotFoundOrInvalid(err) {
			app.render(writer, request, http.StatusNotFound, view.NotFoundPage())
			return
		}
		app.apiFailed(writer, request, err)
		return
	}
	writer.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write([]byte(doc.Content))
}

func isNotFoundOrInvalid(err error) bool {
	var validationErr *apiclient.ValidationError
	return errors.Is(err, apiclient.ErrDocNotFound) ||
		errors.Is(err, apiclient.ErrValidation) ||
		errors.As(err, &validationErr)
}

func (app *UI) llmsTxt(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	doc, err := app.api.GetLLMsTxt(request.Context())
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	writer.Header().Set("Content-Type", "text/plain; charset=utf-8")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write([]byte(doc.Content))
}

func (app *UI) robotsTxt(writer http.ResponseWriter, _ *http.Request, _ apiclient.Caller) {
	body := "User-agent: *\nAllow: /\nSitemap: " + config.Absolute(app.publicURL, config.AppRoutes.SitemapXML) + "\n"
	writer.Header().Set("Content-Type", "text/plain; charset=utf-8")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write([]byte(body))
}

type sitemapURLSet struct {
	XMLName xml.Name     `xml:"urlset"`
	XMLNS   string       `xml:"xmlns,attr"`
	URLs    []sitemapURL `xml:"url"`
}

type sitemapURL struct {
	Loc string `xml:"loc"`
}

func (app *UI) sitemapXML(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	paths, err := app.api.SitemapPaths(request.Context())
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	entries := make([]sitemapURL, 0, len(paths))
	for _, itemPath := range paths {
		entries = append(entries, sitemapURL{Loc: config.Absolute(app.publicURL, itemPath)})
	}
	payload := sitemapURLSet{
		XMLNS: "http://www.sitemaps.org/schemas/sitemap/0.9",
		URLs:  entries,
	}
	data, err := xml.Marshal(payload)
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	writer.Header().Set("Content-Type", "application/xml; charset=utf-8")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write([]byte(xml.Header))
	_, _ = writer.Write(data)
	_, _ = writer.Write([]byte("\n"))
}

func (app *UI) searchDocs(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	query := request.PostFormValue("query")
	response, err := app.api.SearchDocs(request.Context(), apiclient.SearchDocs{Query: query})
	if err != nil {
		var validationErr *apiclient.ValidationError
		if errors.As(err, &validationErr) {
			app.patch(
				writer,
				request,
				http.StatusUnprocessableEntity,
				view.NotFoundPage(),
				view.SearchStatus("Search query is too long. Try a shorter phrase."),
				view.SearchResults(nil),
			)
			return
		}
		app.apiFailed(writer, request, err)
		return
	}
	app.patch(
		writer,
		request,
		http.StatusOK,
		view.SearchResults(response.Results),
		view.SearchStatus(response.Status),
		view.SearchResults(response.Results),
	)
}

func (app *UI) selectScaffold(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	language := request.PostFormValue("lang")
	selection, err := app.api.SelectScaffold(request.Context(), apiclient.SelectLanguage{Language: language})
	if err != nil {
		var validationErr *apiclient.ValidationError
		if errors.As(err, &validationErr) || errors.Is(err, apiclient.ErrLanguageNotFound) {
			http.Redirect(writer, request, config.AppRoutes.Home, http.StatusSeeOther)
			return
		}
		app.apiFailed(writer, request, err)
		return
	}
	landing, err := app.api.Landing(request.Context())
	if err != nil {
		app.apiFailed(writer, request, err)
		return
	}
	landing.Scaffold = selection
	app.patch(
		writer,
		request,
		http.StatusOK,
		view.LandingPage(landing),
		view.StarterBox(selection),
	)
}

func (app *UI) notFound(writer http.ResponseWriter, request *http.Request, _ apiclient.Caller) {
	app.render(writer, request, http.StatusNotFound, view.NotFoundPage())
}

func (app *UI) rootAsset(name, contentType string) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		data, err := static.ReadAsset(name)
		if err != nil {
			http.NotFound(writer, nil)
			return
		}
		writer.Header().Set("Content-Type", contentType)
		writer.Header().Set("Cache-Control", "public, max-age=604800")
		writer.WriteHeader(http.StatusOK)
		_, _ = writer.Write(data)
	})
}
