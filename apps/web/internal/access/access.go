// Package access enforces coarse route-level access policies across transports.
package access

import (
	"context"
	"errors"
	"net/http"

	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
)

// Caller describes the request actor resolved by a Gate.
type Caller struct {
	UserID    string
	SessionID string
}

// SignedIn reports whether the request carries an authenticated session.
func (caller Caller) SignedIn() bool { return caller.SessionID != "" }

// Actor converts Caller to the transport-agnostic service actor.
func (caller Caller) Actor() services.Actor {
	return services.Actor{UserID: caller.UserID, SessionID: caller.SessionID}
}

// Resolver reads the caller from an incoming request.
type Resolver func(request *http.Request) (Caller, error)

// AnonymousResolver returns the zero Caller for public, unauthenticated deployments.
func AnonymousResolver(*http.Request) (Caller, error) { return Caller{}, nil }

var (
	// ErrSignedOut means the route requires a session and none is present.
	ErrSignedOut = errors.New("access: signed out")
	// ErrDenied means the caller is authenticated but refused by policy.
	ErrDenied = errors.New("access: denied")
)

// Policy decides whether caller may access request.
type Policy func(request *http.Request, caller Caller) error

// Public permits every caller.
func Public(*http.Request, Caller) error { return nil }

// SignedIn permits only authenticated callers.
func SignedIn(_ *http.Request, caller Caller) error {
	if !caller.SignedIn() {
		return ErrSignedOut
	}
	return nil
}

// Gate resolves callers and enforces route policies.
type Gate struct {
	resolve Resolver
}

// NewGate constructs a Gate using resolve (defaults to AnonymousResolver when nil).
func NewGate(resolve Resolver) *Gate {
	if resolve == nil {
		resolve = AnonymousResolver
	}
	return &Gate{resolve: resolve}
}

// Admit resolves the caller for request and enforces policy.
func (gate *Gate) Admit(request *http.Request, policy Policy) (Caller, *http.Request, error) {
	caller, err := gate.callerOf(request)
	if err != nil {
		return Caller{}, request, err
	}
	request = request.WithContext(context.WithValue(request.Context(), resolvedKey{}, resolved{gate: gate, caller: caller}))
	if err := policy(request, caller); err != nil {
		return caller, request, err
	}
	return caller, request, nil
}

type resolvedKey struct{}

type resolved struct {
	gate   *Gate
	caller Caller
}

func (gate *Gate) callerOf(request *http.Request) (Caller, error) {
	if earlier, ok := request.Context().Value(resolvedKey{}).(resolved); ok && earlier.gate == gate {
		return earlier.caller, nil
	}
	return gate.resolve(request)
}
