// Package api is the JSON API transport (/api/core/v1) and in-process apiclient implementation.
package api

import (
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"

	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/internal/validate"
)

// Envelope is the canonical response wrapper for every JSON endpoint.
type Envelope[Value any] struct {
	Data    *Value            `json:"data"`
	Error   *string           `json:"error"`
	Details map[string]string `json:"details,omitempty"`
}

// WriteData writes a success JSON envelope.
func WriteData[Value any](writer http.ResponseWriter, status int, data Value) {
	writeJSON(writer, status, Envelope[Value]{Data: &data})
}

// WriteError writes an error JSON envelope.
func WriteError(writer http.ResponseWriter, status int, message string, details map[string]string) {
	writeJSON(writer, status, Envelope[struct{}]{Error: &message, Details: details})
}

func writeErr(writer http.ResponseWriter, request *http.Request, err error) {
	var validationErr *validate.Error
	var serviceErr *services.Error
	switch {
	case errors.As(err, &validationErr):
		WriteError(writer, http.StatusBadRequest, "Invalid request data", validationErr.Fields)
	case errors.As(err, &serviceErr) && serviceErr.Kind != services.KindInternal:
		WriteError(writer, statusFor(serviceErr.Kind), serviceErr.Message, nil)
	default:
		slog.ErrorContext(request.Context(), "request failed", "method", request.Method, "path", request.URL.Path, "err", err)
		WriteError(writer, http.StatusInternalServerError, "Internal server error", nil)
	}
}

func statusFor(kind services.Kind) int {
	switch kind {
	case services.KindInvalid:
		return http.StatusBadRequest
	case services.KindUnauthorized:
		return http.StatusUnauthorized
	case services.KindForbidden:
		return http.StatusForbidden
	case services.KindNotFound:
		return http.StatusNotFound
	case services.KindConflict:
		return http.StatusConflict
	case services.KindRateLimited:
		return http.StatusTooManyRequests
	default:
		return http.StatusInternalServerError
	}
}

func writeJSON(writer http.ResponseWriter, status int, payload any) {
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(status)
	_ = json.NewEncoder(writer).Encode(payload)
}
