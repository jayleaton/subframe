// Package routes declares the UI-owned static asset and server action paths.
package routes

const (
	// Static is the URL prefix for embedded static assets.
	Static = "/static/"

	// ActionSearch is the Datastar SSE action route for live documentation search.
	ActionSearch = "/actions/search"

	// ActionScaffold is the Datastar SSE action route for starter language selection.
	ActionScaffold = "/actions/scaffold"
)
