package ui

import (
	"crypto/rand"
	"encoding/base64"
	"net/http"
	"strings"

	"github.com/a-h/templ"
)

const nonceBytes = 18

func contentSecurityPolicy(nonce string) string {
	return "default-src 'none'; " +
		"script-src 'self' 'nonce-" + nonce + "'; " +
		"style-src 'self'; " +
		"img-src 'self' data:; " +
		"font-src 'self'; " +
		"connect-src 'self'; " +
		"manifest-src 'self'; " +
		"form-action 'self'; " +
		"frame-ancestors 'none'; " +
		"base-uri 'none'; " +
		"object-src 'none'"
}

func secure(next http.Handler, hsts bool) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		nonce := newNonce()
		header := writer.Header()
		header.Set("Content-Security-Policy", contentSecurityPolicy(nonce))
		header.Set("X-Content-Type-Options", "nosniff")
		header.Set("X-Frame-Options", "DENY")
		header.Set("Referrer-Policy", "strict-origin-when-cross-origin")
		header.Set("Permissions-Policy", "accelerometer=(), browsing-topics=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), microphone=(), payment=(), usb=()")
		header.Set("Cross-Origin-Opener-Policy", "same-origin")
		header.Set("Cross-Origin-Resource-Policy", "same-origin")
		header.Set("Cache-Control", "no-store")
		if hsts {
			header.Set("Strict-Transport-Security", "max-age=63072000; includeSubDomains")
		}
		next.ServeHTTP(&noStore{ResponseWriter: writer}, request.WithContext(templ.WithNonce(request.Context(), nonce)))
	})
}

type noStore struct {
	http.ResponseWriter
	done bool
}

func (store *noStore) header() {
	if store.done {
		return
	}
	store.done = true
	contentType := store.Header().Get("Content-Type")
	if strings.HasPrefix(contentType, "text/html") || strings.HasPrefix(contentType, "text/event-stream") {
		store.Header().Set("Cache-Control", "no-store")
	}
}

func (store *noStore) WriteHeader(code int) {
	store.header()
	store.ResponseWriter.WriteHeader(code)
}

func (store *noStore) Write(data []byte) (int, error) {
	store.header()
	return store.ResponseWriter.Write(data)
}

// FlushError lets http.ResponseController flush SSE streams through noStore.
func (store *noStore) FlushError() error {
	store.header()
	return http.NewResponseController(store.ResponseWriter).Flush()
}

func (store *noStore) Unwrap() http.ResponseWriter { return store.ResponseWriter }

func newNonce() string {
	data := make([]byte, nonceBytes)
	_, _ = rand.Read(data)
	return base64.RawStdEncoding.EncodeToString(data)
}
