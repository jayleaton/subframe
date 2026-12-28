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

const chromeDocsPath = "/docs/guide/getting-started/"

func expectChromeDocs(docsMock *mocks.MockDocsService) {
	docsMock.EXPECT().GetPage(gomock.Any(), chromeDocsPath).Return(services.DocPage{
		Number:       2,
		Source:       "docs/guide/getting-started.md",
		Path:         chromeDocsPath,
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

func TestConfigRepoPrivateDefaultAndOverride(test *testing.T) {
	test.Parallel()
	cases := []struct {
		name        string
		repoPrivate string
		want        bool
	}{
		{name: "unset defaults public", repoPrivate: "", want: false},
		{name: "explicit false stays public", repoPrivate: "false", want: false},
		{name: "explicit true overrides private", repoPrivate: "true", want: true},
	}
	for _, testCase := range cases {
		test.Run(testCase.name, func(subtest *testing.T) {
			subtest.Parallel()
			cfg, err := config.Load(func(key string) string {
				if key == "REPO_PRIVATE" {
					return testCase.repoPrivate
				}
				return ""
			})
			if err != nil {
				subtest.Fatalf("config.Load: %v", err)
			}
			if cfg.Features.RepoPrivate != testCase.want {
				subtest.Fatalf("Features.RepoPrivate = %v, want %v", cfg.Features.RepoPrivate, testCase.want)
			}
		})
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

func TestLandingPrivateChromeOmitsGitHub(test *testing.T) {
	test.Parallel()
	handler, catalogMock, _ := newChromeTestHandler(test, true)
	catalogMock.EXPECT().Landing(gomock.Any()).Return(services.LandingView{
		Brand: services.Brand{Name: config.DefaultAppName},
	})
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/", http.NoBody))
	if recorder.Code != http.StatusOK {
		test.Fatalf("GET / status = %d, want 200", recorder.Code)
	}
	body := recorder.Body.String()
	if strings.Contains(body, `href="`+config.DefaultRepoURL+`"`) {
		test.Fatal("private landing page rendered a GitHub link")
	}
	if strings.Contains(body, `class="lock"`) {
		test.Fatal("private landing page rendered a lock icon")
	}
	if strings.Contains(body, "private for now") {
		test.Fatal("private landing page rendered the docs footer notice")
	}
}

func TestDocsHeaderLinksPublicGitHub(test *testing.T) {
	test.Parallel()
	handler, _, docsMock := newChromeTestHandler(test, false)
	expectChromeDocs(docsMock)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, chromeDocsPath, http.NoBody))
	if recorder.Code != http.StatusOK {
		test.Fatalf("GET docs status = %d, want 200", recorder.Code)
	}
	assertPublicChrome(test, recorder.Body.String())
}

func TestDocsPrivateChromeMarksLockedGitHub(test *testing.T) {
	test.Parallel()
	handler, _, docsMock := newChromeTestHandler(test, true)
	expectChromeDocs(docsMock)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, chromeDocsPath, http.NoBody))
	if recorder.Code != http.StatusOK {
		test.Fatalf("GET docs status = %d, want 200", recorder.Code)
	}
	body := recorder.Body.String()
	header := headerMarkup(test, body)
	if !strings.Contains(header, `href="`+config.DefaultRepoURL+`"`) {
		test.Fatal("private docs header is missing the locked GitHub link")
	}
	if !strings.Contains(header, `class="lock"`) {
		test.Fatal("private docs header is missing the lock icon")
	}
	if !strings.Contains(body, "The GitHub repository is private for now") {
		test.Fatal("private docs page is missing the private-repository footer notice")
	}
}
