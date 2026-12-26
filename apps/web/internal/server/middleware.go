package server

import (
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/jayleaton/recipe-kit/apps/web/internal/api"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
)

const apiPrefix = "/api/"

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (recorder *statusRecorder) WriteHeader(code int) {
	recorder.status = code
	recorder.ResponseWriter.WriteHeader(code)
}

// Unwrap lets http.ResponseController reach Flush for Datastar SSE streams.
func (recorder *statusRecorder) Unwrap() http.ResponseWriter { return recorder.ResponseWriter }

func logRequests(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		start := time.Now()
		recorder := &statusRecorder{ResponseWriter: writer, status: http.StatusOK}
		next.ServeHTTP(recorder, request)
		level := slog.LevelInfo
		if request.URL.Path == config.APIRoutes.Healthz {
			level = slog.LevelDebug
		}
		logger.Log(request.Context(), level, "request",
			"method", request.Method,
			"path", request.URL.Path,
			"status", recorder.status,
			"ms", float64(time.Since(start).Microseconds())/float64(time.Millisecond/time.Microsecond),
		)
	})
}

func recoverPanics(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		defer func() {
			if value := recover(); value != nil {
				if err, ok := value.(error); ok && errors.Is(err, http.ErrAbortHandler) {
					panic(value)
				}
				logger.ErrorContext(request.Context(), "panic", "method", request.Method, "path", request.URL.Path, "panic", value)
				if strings.HasPrefix(request.URL.Path, apiPrefix) {
					api.WriteError(writer, http.StatusInternalServerError, "Internal server error", nil)
					return
				}
				http.Error(writer, http.StatusText(http.StatusInternalServerError), http.StatusInternalServerError)
			}
		}()
		next.ServeHTTP(writer, request)
	})
}

func apiOnly(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if fromBrowser(request) {
			http.NotFound(writer, request)
			return
		}
		next.ServeHTTP(writer, request)
	})
}

func fromBrowser(request *http.Request) bool {
	header := request.Header
	return header.Get("Sec-Fetch-Site") != "" ||
		header.Get("Sec-Fetch-Mode") != "" ||
		header.Get("Sec-Fetch-Dest") != "" ||
		header.Get("Origin") != "" ||
		header.Get("Referer") != "" ||
		strings.Contains(header.Get("Accept"), "text/html")
}

func hideMethods(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		next.ServeHTTP(&methodHider{ResponseWriter: writer, request: request}, request)
	})
}

type methodHider struct {
	http.ResponseWriter
	request *http.Request
	hidden  bool
}

func (hider *methodHider) WriteHeader(code int) {
	if code != http.StatusMethodNotAllowed {
		hider.ResponseWriter.WriteHeader(code)
		return
	}
	hider.hidden = true
	hider.Header().Del("Allow")
	http.NotFound(hider.ResponseWriter, hider.request)
}

func (hider *methodHider) Write(data []byte) (int, error) {
	if hider.hidden {
		return len(data), nil
	}
	return hider.ResponseWriter.Write(data)
}

func (hider *methodHider) Unwrap() http.ResponseWriter { return hider.ResponseWriter }
