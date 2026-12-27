package api_test

import (
	"bytes"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"testing"

	"go.uber.org/mock/gomock"

	"github.com/jayleaton/recipe-kit/apps/web/internal/api"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api/apitest"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api/mocks"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/ui"
	"github.com/jayleaton/recipe-kit/apps/web/ui/routes"
)

const (
	actionOversizedBytes  = 64<<10 + 1024
	actionMultipartBytes  = 2 << 20
	actionMultipartBorder = "subframe-test-boundary"
)

type panicOnReadBody struct {
	readCalled bool
}

func (body *panicOnReadBody) Read(_ []byte) (int, error) {
	body.readCalled = true
	return 0, io.EOF
}

func newTestUIHandler(test *testing.T) (http.Handler, *mocks.MockCatalogService, *mocks.MockDocsService) {
	test.Helper()
	ctrl := gomock.NewController(test)
	catalogMock := mocks.NewMockCatalogService(ctrl)
	docsMock := mocks.NewMockDocsService(ctrl)
	gate := apitest.AnonymousGate()
	site := api.NewSite(catalogMock, docsMock, gate)
	publicURL, err := url.Parse("https://subframe.sh")
	if err != nil {
		test.Fatalf("parse public URL: %v", err)
	}
	webUI := ui.New(ui.Deps{
		API:       api.NewClient(site),
		Gate:      gate,
		Features:  config.Features{RepoPrivate: true},
		AppName:   config.DefaultAppName,
		PublicURL: publicURL,
		RepoURL:   "https://github.com/jayleaton/recipe-kit",
	})
	return webUI.Handler(), catalogMock, docsMock
}

func assertTempDirEmpty(test *testing.T, tempDir string) {
	test.Helper()
	entries, err := os.ReadDir(tempDir)
	if err != nil {
		test.Fatalf("read temp dir %s: %v", tempDir, err)
	}
	if len(entries) != 0 {
		names := make([]string, 0, len(entries))
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		test.Fatalf("expected zero temp files in %s, found: %v", tempDir, names)
	}
}

//nolint:paralleltest // mutates TMPDIR via test.Setenv to verify zero multipart temp files on disk.
func TestUIActionsRejectMultipartAndOversizedBodies(test *testing.T) {
	tempDir := test.TempDir()
	test.Setenv("TMPDIR", tempDir)

	handler, _, _ := newTestUIHandler(test)
	actionPaths := []string{routes.ActionSearch, routes.ActionScaffold}

	for _, actionPath := range actionPaths {
		test.Run("multipart-unread:"+actionPath, func(subtest *testing.T) {
			probeBody := &panicOnReadBody{}
			request := httptest.NewRequest(http.MethodPost, actionPath, probeBody)
			request.Header.Set("Content-Type", "multipart/form-data; boundary="+actionMultipartBorder)
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusUnsupportedMediaType {
				subtest.Fatalf("POST %s multipart status = %d, want 415", actionPath, recorder.Code)
			}
			if probeBody.readCalled {
				subtest.Fatalf("POST %s multipart read request body before rejecting", actionPath)
			}
			assertTempDirEmpty(subtest, tempDir)
		})

		test.Run("unsupported-content-type:"+actionPath, func(subtest *testing.T) {
			request := httptest.NewRequest(http.MethodPost, actionPath, strings.NewReader(`{"query":"abi"}`))
			request.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusUnsupportedMediaType {
				subtest.Fatalf("POST %s json status = %d, want 415", actionPath, recorder.Code)
			}
			assertTempDirEmpty(subtest, tempDir)
		})

		test.Run("oversized-form:"+actionPath, func(subtest *testing.T) {
			oversized := "query=" + strings.Repeat("a", actionOversizedBytes)
			request := httptest.NewRequest(http.MethodPost, actionPath, strings.NewReader(oversized))
			request.Header.Set("Content-Type", "application/x-www-form-urlencoded")
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusRequestEntityTooLarge {
				subtest.Fatalf("POST %s oversized form status = %d, want 413", actionPath, recorder.Code)
			}
			assertTempDirEmpty(subtest, tempDir)
		})
	}

	server := httptest.NewServer(handler)
	defer server.Close()
	client := server.Client()

	var multipartPayload bytes.Buffer
	writer := multipart.NewWriter(&multipartPayload)
	part, err := writer.CreateFormFile("upload", "big.bin")
	if err != nil {
		test.Fatalf("create multipart part: %v", err)
	}
	if _, err := part.Write(bytes.Repeat([]byte("x"), actionMultipartBytes)); err != nil {
		test.Fatalf("write multipart payload: %v", err)
	}
	if err := writer.Close(); err != nil {
		test.Fatalf("close multipart writer: %v", err)
	}
	multipartContentType := writer.FormDataContentType()

	for _, actionPath := range actionPaths {
		test.Run("http-server-multipart:"+actionPath, func(subtest *testing.T) {
			request, reqErr := http.NewRequest(http.MethodPost, server.URL+actionPath, bytes.NewReader(multipartPayload.Bytes()))
			if reqErr != nil {
				subtest.Fatalf("build multipart request: %v", reqErr)
			}
			request.Header.Set("Content-Type", multipartContentType)
			response, doErr := client.Do(request)
			if doErr != nil {
				subtest.Fatalf("send multipart request to %s: %v", actionPath, doErr)
			}
			_, _ = io.Copy(io.Discard, response.Body)
			_ = response.Body.Close()
			if response.StatusCode != http.StatusUnsupportedMediaType {
				subtest.Fatalf("HTTP POST %s multipart status = %d, want 415", actionPath, response.StatusCode)
			}
			assertTempDirEmpty(subtest, tempDir)
		})

		test.Run("http-server-oversized:"+actionPath, func(subtest *testing.T) {
			oversized := "query=" + strings.Repeat("b", actionOversizedBytes)
			request, reqErr := http.NewRequest(http.MethodPost, server.URL+actionPath, strings.NewReader(oversized))
			if reqErr != nil {
				subtest.Fatalf("build oversized request: %v", reqErr)
			}
			request.Header.Set("Content-Type", "application/x-www-form-urlencoded; charset=utf-8")
			response, doErr := client.Do(request)
			if doErr != nil {
				subtest.Fatalf("send oversized request to %s: %v", actionPath, doErr)
			}
			_, _ = io.Copy(io.Discard, response.Body)
			_ = response.Body.Close()
			if response.StatusCode != http.StatusRequestEntityTooLarge {
				subtest.Fatalf("HTTP POST %s oversized status = %d, want 413", actionPath, response.StatusCode)
			}
			assertTempDirEmpty(subtest, tempDir)
		})
	}
}

func TestUIActionsAcceptValidFormRequests(test *testing.T) {
	test.Parallel()
	handler, catalogMock, docsMock := newTestUIHandler(test)

	docsMock.EXPECT().Search(gomock.Any(), "kl-eval", 0).Return(services.SearchResponse{
		Query: "kl-eval",
		Results: []services.SearchResult{{
			Page:       "Verification",
			Group:      "Reference",
			Title:      "Verification",
			URL:        "/docs/agent/verification/#kl-eval",
			TitleParts: []services.TextPart{{Text: "Verification"}},
		}},
	})
	searchReq := httptest.NewRequest(http.MethodPost, routes.ActionSearch, strings.NewReader("query=kl-eval"))
	searchReq.Header.Set("Content-Type", "application/x-www-form-urlencoded; charset=utf-8")
	searchReq.Header.Set("Datastar-Request", "true")
	searchRec := httptest.NewRecorder()
	handler.ServeHTTP(searchRec, searchReq)
	if searchRec.Code != http.StatusOK {
		test.Fatalf("POST %s valid form status = %d, want 200", routes.ActionSearch, searchRec.Code)
	}
	if !strings.Contains(searchRec.Body.String(), "Verification") {
		test.Fatalf("POST %s body missing search result: %s", routes.ActionSearch, searchRec.Body.String())
	}

	catalogMock.EXPECT().SelectScaffold(gomock.Any(), "zig").Return(services.ScaffoldSelection{
		ActiveID: "zig",
		Command:  "subframe new my-core --lang zig",
	}, nil)
	catalogMock.EXPECT().Landing(gomock.Any()).Return(services.LandingView{
		Brand: services.Brand{Name: "SubFrame"},
	})
	scaffoldReq := httptest.NewRequest(http.MethodPost, routes.ActionScaffold, strings.NewReader("lang=zig"))
	scaffoldReq.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	scaffoldReq.Header.Set("Datastar-Request", "true")
	scaffoldRec := httptest.NewRecorder()
	handler.ServeHTTP(scaffoldRec, scaffoldReq)
	if scaffoldRec.Code != http.StatusOK {
		test.Fatalf("POST %s valid form status = %d, want 200", routes.ActionScaffold, scaffoldRec.Code)
	}
	if !strings.Contains(scaffoldRec.Body.String(), "subframe new my-core --lang zig") {
		test.Fatalf("POST %s body missing scaffold command: %s", routes.ActionScaffold, scaffoldRec.Body.String())
	}
}
