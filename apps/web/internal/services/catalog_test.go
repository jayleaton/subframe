package services_test

import (
	"context"
	"errors"
	"testing"

	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
)

func TestCatalogServiceLanding(test *testing.T) {
	test.Parallel()
	service := services.NewCatalogService(services.CatalogOptions{
		AppName:     "SubFrame",
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
	})

	landing := service.Landing(context.Background())
	if landing.Brand.Name != "SubFrame" {
		test.Fatalf("expected brand SubFrame, got %q", landing.Brand.Name)
	}
	if !landing.Brand.RepoPrivate {
		test.Fatal("expected RepoPrivate true")
	}
	if landing.Scaffold.ActiveID != "rust" {
		test.Fatalf("expected default scaffold rust, got %q", landing.Scaffold.ActiveID)
	}
	if landing.Scaffold.Command != "subframe new my-core --lang rust" {
		test.Fatalf("unexpected default command %q", landing.Scaffold.Command)
	}
	if len(landing.Scaffold.Languages) != 4 {
		test.Fatalf("expected 4 languages, got %d", len(landing.Scaffold.Languages))
	}
	if len(landing.Architecture) != 3 {
		test.Fatalf("expected 3 architecture parts, got %d", len(landing.Architecture))
	}
	if len(landing.Receipts) != 2 {
		test.Fatalf("expected 2 receipts, got %d", len(landing.Receipts))
	}
}

func TestCatalogServiceSelectScaffold(test *testing.T) {
	test.Parallel()
	service := services.NewCatalogService(services.CatalogOptions{AppName: "SubFrame"})

	cases := []struct {
		input   string
		wantID  string
		wantCmd string
	}{
		{input: "rust", wantID: "rust", wantCmd: "subframe new my-core --lang rust"},
		{input: "C", wantID: "c", wantCmd: "subframe new my-core --lang c"},
		{input: " cpp ", wantID: "cpp", wantCmd: "subframe new my-core --lang cpp"},
		{input: "zig", wantID: "zig", wantCmd: "subframe new my-core --lang zig"},
	}

	for _, testCase := range cases {
		selection, err := service.SelectScaffold(context.Background(), testCase.input)
		if err != nil {
			test.Fatalf("SelectScaffold(%q) failed: %v", testCase.input, err)
		}
		if selection.ActiveID != testCase.wantID || selection.Command != testCase.wantCmd {
			test.Fatalf("SelectScaffold(%q) = (%q, %q), want (%q, %q)",
				testCase.input, selection.ActiveID, selection.Command, testCase.wantID, testCase.wantCmd)
		}
	}

	_, err := service.SelectScaffold(context.Background(), "python")
	if !errors.Is(err, services.ErrLanguageNotFound) {
		test.Fatalf("expected ErrLanguageNotFound, got %v", err)
	}
	if !errors.Is(err, services.ErrNotFound) {
		test.Fatalf("expected ErrNotFound kind match, got %v", err)
	}
}
