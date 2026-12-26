// Package apitest holds helpers shared across apps/web/internal/api handler tests.
package apitest

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
)

// AnonymousGate returns a Gate whose resolver yields the zero Caller.
func AnonymousGate() *access.Gate {
	return access.NewGate(access.AnonymousResolver)
}

// SignedInGate returns a Gate whose resolver yields an authenticated Caller.
func SignedInGate(userID, sessionID string) *access.Gate {
	return access.NewGate(func(*http.Request) (access.Caller, error) {
		return access.Caller{UserID: userID, SessionID: sessionID}, nil
	})
}

// DoJSON dispatches an HTTP request with an optional JSON payload against handler.
func DoJSON(test *testing.T, handler http.Handler, method, target string, payload any) *httptest.ResponseRecorder {
	test.Helper()
	var body bytes.Buffer
	if payload != nil {
		if err := json.NewEncoder(&body).Encode(payload); err != nil {
			test.Fatalf("encode request payload: %v", err)
		}
	}
	request := httptest.NewRequestWithContext(test.Context(), method, target, &body)
	if payload != nil {
		request.Header.Set("Content-Type", "application/json")
	}
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder
}

// DecodeBody unmarshals recorder's JSON response body into target.
func DecodeBody[Value any](test *testing.T, recorder *httptest.ResponseRecorder) Value {
	test.Helper()
	var value Value
	if err := json.Unmarshal(recorder.Body.Bytes(), &value); err != nil {
		test.Fatalf("decode response body %q: %v", recorder.Body.String(), err)
	}
	return value
}
