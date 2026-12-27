package ui

import (
	"errors"
	"mime"
	"net/http"
	"net/url"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/ui/view"
)

// maxActionBody caps form-encoded UI action request bodies at 64 KiB.
const maxActionBody = 64 << 10

type handlerFunc func(writer http.ResponseWriter, request *http.Request, caller apiclient.Caller)

// actionForm rejects non-form content types (including multipart/form-data) and caps the body
// before parsing form values so unauthenticated requests cannot spill temp files to disk.
func (app *UI) actionForm(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		contentType := strings.TrimSpace(request.Header.Get("Content-Type"))
		if contentType == "" {
			if request.Body == nil || request.Body == http.NoBody || request.ContentLength == 0 {
				request.PostForm = url.Values{}
				next.ServeHTTP(writer, request)
				return
			}
			http.Error(writer, http.StatusText(http.StatusUnsupportedMediaType), http.StatusUnsupportedMediaType)
			return
		}
		mediaType, _, err := mime.ParseMediaType(contentType)
		if err != nil || mediaType != "application/x-www-form-urlencoded" {
			http.Error(writer, http.StatusText(http.StatusUnsupportedMediaType), http.StatusUnsupportedMediaType)
			return
		}
		request.Body = http.MaxBytesReader(writer, request.Body, maxActionBody)
		if err := request.ParseForm(); err != nil {
			var maxBytesErr *http.MaxBytesError
			if errors.As(err, &maxBytesErr) {
				http.Error(writer, http.StatusText(http.StatusRequestEntityTooLarge), http.StatusRequestEntityTooLarge)
				return
			}
			http.Error(writer, http.StatusText(http.StatusBadRequest), http.StatusBadRequest)
			return
		}
		next.ServeHTTP(writer, request)
	})
}

// route is the single UI route wrapper enforcing access policy and injecting layout state.
func (app *UI) route(policy apiclient.Policy, handler handlerFunc) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		writer.Header().Add("Vary", "Cookie")
		caller, request, err := app.gate.Admit(request, policy)
		if err != nil {
			app.apiFailed(writer, request, err)
			return
		}
		ctx := view.WithState(request.Context(), view.State{
			AppName:     app.appName,
			PublicURL:   app.publicURL,
			RepoURL:     app.repoURL,
			RepoPrivate: app.features.RepoPrivate,
			Theme:       view.ThemeFrom(request),
			Path:        request.URL.Path,
		})
		handler(writer, request.WithContext(ctx), caller)
	})
}

func (app *UI) apiFailed(writer http.ResponseWriter, request *http.Request, err error) {
	ctx := request.Context()
	switch {
	case errors.Is(err, apiclient.ErrSignedOut):
		http.Error(writer, http.StatusText(http.StatusUnauthorized), http.StatusUnauthorized)
	case errors.Is(err, apiclient.ErrDenied):
		app.log.InfoContext(ctx, "ui: access denied", "path", request.URL.Path, "err", err)
		http.Error(writer, http.StatusText(http.StatusForbidden), http.StatusForbidden)
	default:
		app.log.ErrorContext(ctx, "ui: request failed", "path", request.URL.Path, "err", err)
		http.Error(writer, http.StatusText(http.StatusInternalServerError), http.StatusInternalServerError)
	}
}
