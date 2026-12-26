package api

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
	"github.com/jayleaton/recipe-kit/apps/web/internal/validate"
)

// maxBody caps JSON request bodies at 1 MiB.
const maxBody = 1 << 20

// Handler is a JSON endpoint function taking the admitted caller.
type Handler[Result any] func(request *http.Request, caller access.Caller) (Result, error)

// Route wraps handler with access gate admission, body cap, and JSON envelope encoding.
func Route[Result any](gate *access.Gate, policy access.Policy, handler Handler[Result]) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		caller, request, ok := admit(writer, request, gate, policy)
		if !ok {
			return
		}
		request.Body = http.MaxBytesReader(writer, request.Body, maxBody)
		data, err := handler(request, caller)
		if err != nil {
			writeErr(writer, request, err)
			return
		}
		WriteData(writer, http.StatusOK, data)
	})
}

func admit(writer http.ResponseWriter, request *http.Request, gate *access.Gate, policy access.Policy) (access.Caller, *http.Request, bool) {
	caller, request, err := gate.Admit(request, policy)
	switch {
	case err == nil:
		return caller, request, true
	case errors.Is(err, access.ErrSignedOut):
		WriteError(writer, http.StatusUnauthorized, "Unauthorized", nil)
	case errors.Is(err, access.ErrDenied):
		slog.InfoContext(request.Context(), "access denied", "method", request.Method, "path", request.URL.Path, "err", err)
		WriteError(writer, http.StatusForbidden, "Forbidden", nil)
	default:
		writeErr(writer, request, err)
	}
	return access.Caller{}, request, false
}

// NoInput is the input type for endpoints that take no JSON body.
type NoInput struct{}

// Validate accepts empty input.
func (*NoInput) Validate() error { return nil }

// Endpoint declares one API operation served over HTTP and invoked in-process by Client.
type Endpoint[Input any, Result any] struct {
	Method string
	Path   string
	Policy access.Policy
	Handle func(request *http.Request, caller access.Caller, input Input) (Result, error)
}

// Pattern returns the ServeMux pattern for this endpoint.
func (endpoint Endpoint[Input, Result]) Pattern() string {
	return endpoint.Method + " " + endpoint.Path
}

// Serve returns an http.Handler for this endpoint.
func (endpoint Endpoint[Input, Result]) Serve(gate *access.Gate) http.Handler {
	return Route(gate, endpoint.Policy, func(request *http.Request, caller access.Caller) (Result, error) {
		var input Input
		if _, none := any(input).(NoInput); !none {
			if err := validate.DecodeInto(request.Body, validator(&input)); err != nil {
				var zero Result
				return zero, err
			}
		}
		return endpoint.Handle(request, caller, input)
	})
}

// PathValue sets one {name} path parameter during in-process Endpoint.Call.
type PathValue struct {
	Name  string
	Value string
}

// Call runs endpoint in-process with the same gate admission and validation as HTTP Serve.
func (endpoint Endpoint[Input, Result]) Call(ctx context.Context, gate *access.Gate, input Input, values ...PathValue) (Result, error) {
	var zero Result
	path := endpoint.Path
	for _, value := range values {
		path = strings.Replace(path, "{"+value.Name+"}", value.Value, 1)
	}
	request, err := http.NewRequestWithContext(ctx, endpoint.Method, path, http.NoBody)
	if err != nil {
		return zero, err
	}
	for _, value := range values {
		request.SetPathValue(value.Name, value.Value)
	}
	caller, request, err := gate.Admit(request, endpoint.Policy)
	if err != nil {
		return zero, err
	}
	if err := validator(&input).Validate(); err != nil {
		return zero, err
	}
	return endpoint.Handle(request, caller, input)
}

func validator[Input any](input *Input) validate.Validator {
	if target, ok := any(input).(validate.Validator); ok {
		return target
	}
	panic("api: endpoint input type does not implement validate.Validator")
}
