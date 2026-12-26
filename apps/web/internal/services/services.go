// Package services holds transport-agnostic business rules and consumer-defined ports.
package services

import "errors"

// Actor identifies the caller for a service operation.
type Actor struct {
	UserID    string
	SessionID string
}

// Kind classifies a service error for transport status mapping.
type Kind int

const (
	KindInternal Kind = iota
	KindInvalid
	KindUnauthorized
	KindForbidden
	KindNotFound
	KindConflict
	KindRateLimited
)

// Error is a business-rule error whose Message is safe to surface to callers.
type Error struct {
	Kind    Kind
	Message string
}

func (err *Error) Error() string { return err.Message }

// Kind sentinels match any Error with the same Kind via errors.Is.
var (
	ErrValidation  = &Error{Kind: KindInvalid, Message: "Invalid request"}
	ErrForbidden   = &Error{Kind: KindForbidden, Message: "Forbidden"}
	ErrNotFound    = &Error{Kind: KindNotFound, Message: "Not found"}
	ErrConflict    = &Error{Kind: KindConflict, Message: "Conflict"}
	ErrRateLimited = &Error{Kind: KindRateLimited, Message: "Too many requests"}

	ErrDocNotFound      = &Error{Kind: KindNotFound, Message: "Documentation page not found"}
	ErrLanguageNotFound = &Error{Kind: KindNotFound, Message: "Starter language not found"}
)

// Is matches kind sentinels against errors of the same Kind.
func (err *Error) Is(target error) bool {
	switch target {
	case ErrValidation, ErrForbidden, ErrNotFound, ErrConflict:
		return err.Kind == target.(*Error).Kind
	}
	return false
}

// KindOf returns the Kind of err, or KindInternal for unclassified errors.
func KindOf(err error) Kind {
	var serviceErr *Error
	if errors.As(err, &serviceErr) {
		return serviceErr.Kind
	}
	return KindInternal
}
