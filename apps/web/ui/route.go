package ui

import (
	"errors"
	"net/http"

	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/ui/view"
)

type handlerFunc func(writer http.ResponseWriter, request *http.Request, caller apiclient.Caller)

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
