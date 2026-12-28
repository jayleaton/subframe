package api_test

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"go.uber.org/mock/gomock"

	"github.com/jayleaton/subframe/apps/web/internal/api"
	"github.com/jayleaton/subframe/apps/web/internal/api/apitest"
	"github.com/jayleaton/subframe/apps/web/internal/api/mocks"
	"github.com/jayleaton/subframe/apps/web/internal/config"
	"github.com/jayleaton/subframe/apps/web/internal/services"
	"github.com/jayleaton/subframe/apps/web/ui"
)

func newChromeTestHandler(test *testing.T, repoPrivate bool) (http.Handler, *mocks.MockCatalogService, *mocks.MockDocsService) {
	test.Helper()
	ctrl := gomock.NewController(test)
	catalogMock := mocks.NewMockCatalogService(ctrl)
	docsMock := mocks.NewMockDocsService(ctrl)
	gate := apitest.AnonymousGate()
	site := api.NewSite(catalogMock, docsMock, gate)
	publicURL, err := url.Parse(config.DefaultPublicURL)
	if err != nil {
		test.Fatalf("parse public URL: %v", err)
	}
	webUI := ui.New(ui.Deps{
		API:       api.NewClient(site),
		Gate:      gate,
		Features:  config.Features{RepoPrivate: repoPrivate},
		AppName:   config.DefaultAppName,
		PublicURL: publicURL,
		RepoURL:   config.DefaultRepoURL,
	})
	return webUI.Handler(), catalogMock, docsMock
}

func headerMarkup(test *testing.T, body string) string {
	test.Helper()
	start := strings.Index(body, "<header")
	end := strings.Index(body, "</header>")
	if start < 0 || end < start {
		test.Fatal("rendered page is missing a header")
	}
	return body[start:end]
}

func assertPublicChrome(test *testing.T, body string) {
	test.Helper()
	if !strings.Contains(headerMarkup(test, body), `href="`+config.DefaultRepoURL+`"`) {
		test.Fatal("header is missing the public GitHub link")
	}
	if strings.Contains(body, `class="lock"`) || strings.Contains(body, "private for now") {
		test.Fatal("public page rendered private-repository chrome")
	}
}

func TestLandingHeaderLinksPublicGitHub(test *testing.T) {
	test.Parallel()
	handler, catalogMock, _ := newChromeTestHandler(test, false)
	catalogMock.EXPECT().Landing(gomock.Any()).Return(services.LandingView{
		Brand: services.Brand{Name: config.DefaultAppName},
	})
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/", http.NoBody))
	if recorder.Code != http.StatusOK {
		test.Fatalf("GET / status = %d, want 200", recorder.Code)
	}
	assertPublicChrome(test, recorder.Body.String())
}

func TestDocsHeaderLinksPublicGitHub(test *testing.T) {
	test.Parallel()
	handler, _, docsMock := newChromeTestHandler(test, false)
	docsMock.EXPECT().GetPage(gomock.Any(), "/docs/guide/getting-started/").Return(services.DocPage{
		Number:       2,
		Source:       "docs/guide/getting-started.md",
		Path:         "/docs/guide/getting-started/",
		MarkdownPath: "/docs/guide/getting-started.md",
		SourceURL:    config.DefaultRepoURL + "/blob/main/docs/guide/getting-started.md",
		Group:        "Guides",
		NavTitle:     "Getting started",
		Title:        "Getting Started with SubFrame",
		HTML:         "<p>Start here.</p>",
	}, nil)
	docsMock.EXPECT().ListPages(gomock.Any()).Return([]services.DocSummary{{
		Path:     "/docs/",
		Group:    "Start",
		NavTitle: "Overview",
	}})
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/docs/guide/getting-started/", http.NoBody))
	if recorder.Code != http.StatusOK {
		test.Fatalf("GET docs status = %d, want 200", recorder.Code)
	}
	assertPublicChrome(test, recorder.Body.String())
}
