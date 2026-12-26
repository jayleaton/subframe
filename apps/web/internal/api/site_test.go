package api_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"go.uber.org/mock/gomock"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api/apitest"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api/mocks"
	"github.com/jayleaton/recipe-kit/apps/web/internal/apiclient"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
)

func TestSiteHTTPRoutes(test *testing.T) {
	test.Parallel()
	ctrl := gomock.NewController(test)
	catalogMock := mocks.NewMockCatalogService(ctrl)
	docsMock := mocks.NewMockDocsService(ctrl)

	site := api.NewSite(catalogMock, docsMock, apitest.AnonymousGate())
	mux := http.NewServeMux()
	site.Routes(mux)

	catalogMock.EXPECT().Landing(gomock.Any()).Return(services.LandingView{
		Brand: services.Brand{Name: "SubFrame"},
	})
	landingRec := apitest.DoJSON(test, mux, http.MethodGet, config.APIRoutes.Landing, nil)
	if landingRec.Code != http.StatusOK {
		test.Fatalf("GET landing status = %d, want 200", landingRec.Code)
	}
	landingEnv := apitest.DecodeBody[api.Envelope[services.LandingView]](test, landingRec)
	if landingEnv.Data == nil || landingEnv.Data.Brand.Name != "SubFrame" || landingEnv.Error != nil {
		test.Fatalf("unexpected landing envelope: %+v", landingEnv)
	}

	catalogMock.EXPECT().SelectScaffold(gomock.Any(), "zig").Return(services.ScaffoldSelection{
		ActiveID: "zig",
		Command:  "subframe new my-core --lang zig",
	}, nil)
	scaffoldRec := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.Scaffold, map[string]string{"language": "zig"})
	if scaffoldRec.Code != http.StatusOK {
		test.Fatalf("POST scaffold status = %d, want 200", scaffoldRec.Code)
	}

	badScaffold := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.Scaffold, map[string]string{"language": "ruby"})
	if badScaffold.Code != http.StatusBadRequest {
		test.Fatalf("POST invalid scaffold status = %d, want 400", badScaffold.Code)
	}
	badEnv := apitest.DecodeBody[api.Envelope[struct{}]](test, badScaffold)
	if badEnv.Error == nil || badEnv.Details["language"] == "" {
		test.Fatalf("expected validation error details, got %+v", badEnv)
	}

	docsMock.EXPECT().ListPages(gomock.Any()).Return([]services.DocSummary{{Path: "/docs/", NavTitle: "Overview"}})
	listRec := apitest.DoJSON(test, mux, http.MethodGet, config.APIRoutes.DocsList, nil)
	if listRec.Code != http.StatusOK {
		test.Fatalf("GET docs status = %d, want 200", listRec.Code)
	}

	docsMock.EXPECT().GetPage(gomock.Any(), "/docs/missing/").Return(services.DocPage{}, services.ErrDocNotFound)
	missingRec := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.DocsPage, map[string]string{"path": "/docs/missing/"})
	if missingRec.Code != http.StatusNotFound {
		test.Fatalf("POST missing doc status = %d, want 404", missingRec.Code)
	}

	traversalRec := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.DocsPage, map[string]string{"path": "/docs/../etc/passwd"})
	if traversalRec.Code != http.StatusBadRequest {
		test.Fatalf("POST traversal doc status = %d, want 400", traversalRec.Code)
	}

	docsMock.EXPECT().Search(gomock.Any(), "kl-eval", 10).Return(services.SearchResponse{
		Query:   "kl-eval",
		Results: []services.SearchResult{{Title: "Verification", URL: "/docs/agent/verification/#kl-eval"}},
	})
	searchRec := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.DocsSearch, map[string]any{"query": "kl-eval", "limit": 10})
	if searchRec.Code != http.StatusOK {
		test.Fatalf("POST search status = %d, want 200", searchRec.Code)
	}

	tooLongSearch := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.DocsSearch, map[string]any{
		"query": strings.Repeat("a", 205),
	})
	if tooLongSearch.Code != http.StatusBadRequest {
		test.Fatalf("POST overlong search status = %d, want 400", tooLongSearch.Code)
	}

	docsMock.EXPECT().GetMarkdown(gomock.Any(), "/docs.md").Return("# Overview", nil)
	mdRec := apitest.DoJSON(test, mux, http.MethodPost, config.APIRoutes.DocsMarkdown, map[string]string{"path": "/docs.md"})
	if mdRec.Code != http.StatusOK {
		test.Fatalf("POST markdown status = %d, want 200", mdRec.Code)
	}

	docsMock.EXPECT().GetLLMsTxt(gomock.Any()).Return("# llms")
	llmsRec := apitest.DoJSON(test, mux, http.MethodGet, config.APIRoutes.LLMsTxt, nil)
	if llmsRec.Code != http.StatusOK {
		test.Fatalf("GET llms status = %d, want 200", llmsRec.Code)
	}

	docsMock.EXPECT().SitemapPaths(gomock.Any()).Return([]string{"/", "/docs/"})
	sitemapRec := apitest.DoJSON(test, mux, http.MethodGet, config.APIRoutes.Sitemap, nil)
	if sitemapRec.Code != http.StatusOK {
		test.Fatalf("GET sitemap status = %d, want 200", sitemapRec.Code)
	}
}

func TestRouteAccessEnforcement(test *testing.T) {
	test.Parallel()
	protected := api.Route(apitest.AnonymousGate(), access.SignedIn, func(*http.Request, access.Caller) (string, error) {
		return "secret", nil
	})
	unauthRec := apitest.DoJSON(test, protected, http.MethodGet, "/private", nil)
	if unauthRec.Code != http.StatusUnauthorized {
		test.Fatalf("anonymous request status = %d, want 401", unauthRec.Code)
	}

	denyPolicy := func(*http.Request, access.Caller) error { return access.ErrDenied }
	denied := api.Route(apitest.SignedInGate("user-1", "sess-1"), denyPolicy, func(*http.Request, access.Caller) (string, error) {
		return "secret", nil
	})
	deniedRec := httptest.NewRecorder()
	denied.ServeHTTP(deniedRec, httptest.NewRequest(http.MethodGet, "/admin", http.NoBody))
	if deniedRec.Code != http.StatusForbidden {
		test.Fatalf("denied request status = %d, want 403", deniedRec.Code)
	}
}

func TestInProcessClient(test *testing.T) {
	test.Parallel()
	ctrl := gomock.NewController(test)
	catalogMock := mocks.NewMockCatalogService(ctrl)
	docsMock := mocks.NewMockDocsService(ctrl)

	site := api.NewSite(catalogMock, docsMock, apitest.AnonymousGate())
	client := api.NewClient(site)
	ctx := context.Background()

	catalogMock.EXPECT().Landing(gomock.Any()).Return(services.LandingView{Brand: services.Brand{Name: "SubFrame"}})
	landing, err := client.Landing(ctx)
	if err != nil || landing.Brand.Name != "SubFrame" {
		test.Fatalf("client.Landing() = (%+v, %v)", landing, err)
	}

	if _, err := client.SelectScaffold(ctx, apiclient.SelectLanguage{Language: "invalid"}); err == nil {
		test.Fatal("expected validation error from SelectScaffold")
	}

	docsMock.EXPECT().GetPage(gomock.Any(), "/docs/unknown/").Return(services.DocPage{}, services.ErrDocNotFound)
	if _, err := client.GetDoc(ctx, apiclient.GetDoc{Path: "/docs/unknown/"}); !errors.Is(err, apiclient.ErrDocNotFound) {
		test.Fatalf("expected ErrDocNotFound, got %v", err)
	}

	for _, badPath := range []string{"/docs/foo..bar/", "/docs/" + strings.Repeat("a", 270) + "/"} {
		_, err := client.GetDoc(ctx, apiclient.GetDoc{Path: badPath})
		var validationErr *apiclient.ValidationError
		if !errors.As(err, &validationErr) {
			test.Fatalf("GetDoc(%q) err = %v, want *apiclient.ValidationError", badPath, err)
		}
	}
	for _, badMarkdownPath := range []string{"/docs/foo..bar.md", "/docs/" + strings.Repeat("a", 270) + ".md"} {
		_, err := client.GetDocMarkdown(ctx, apiclient.GetDoc{Path: badMarkdownPath})
		var validationErr *apiclient.ValidationError
		if !errors.As(err, &validationErr) {
			test.Fatalf("GetDocMarkdown(%q) err = %v, want *apiclient.ValidationError", badMarkdownPath, err)
		}
	}

	docsMock.EXPECT().Search(gomock.Any(), "abi", 0).Return(services.SearchResponse{Query: "abi"})
	searchRes, err := client.SearchDocs(ctx, apiclient.SearchDocs{Query: "  abi  "})
	if err != nil || searchRes.Query != "abi" {
		test.Fatalf("client.SearchDocs() = (%+v, %v)", searchRes, err)
	}
}
