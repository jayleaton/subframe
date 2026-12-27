package services_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"go.uber.org/mock/gomock"

	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services/mocks"
)

func setupFixtureStore(test *testing.T, files map[string]string, dirs map[string][]string) *mocks.MockContentStore {
	test.Helper()
	ctrl := gomock.NewController(test)
	store := mocks.NewMockContentStore(ctrl)

	store.EXPECT().ReadDir(gomock.Any()).DoAndReturn(func(dir string) ([]string, error) {
		return dirs[dir], nil
	}).AnyTimes()
	store.EXPECT().Exists(gomock.Any()).DoAndReturn(func(filePath string) bool {
		_, ok := files[filePath]
		return ok
	}).AnyTimes()
	store.EXPECT().ReadFile(gomock.Any()).DoAndReturn(func(filePath string) ([]byte, error) {
		content, ok := files[filePath]
		if !ok {
			return nil, errors.New("missing file: " + filePath)
		}
		return []byte(content), nil
	}).AnyTimes()
	return store
}

func baseFixtureDocs() (map[string]string, map[string][]string) {
	files := map[string]string{
		"README.md":                       "# SubFrame\n\nOverview paragraph with [ABI](docs/agent/abi-contract.md) and [Header](include/subframe_core.h).\n",
		"docs/guide/getting-started.md":   "# Getting Started\n\nRun `subframe new my-core`.\n\n## Next Steps\n\n```rust\nfn main() {}\n```\n",
		"docs/agent/abi-contract.md":      "# ABI Contract\n\n## Core Lifecycle\n\nUse `slot_commit_batch` carefully.\n\n| Flag | Value |\n| --- | --- |\n| A | 1 |\n",
		"skills/subframe-verify/SKILL.md": "---\ndescription: Verify cores with kl-eval.\n---\n# SubFrame Verify\n\nRun `kl-eval` on every core.\n",
		"llms.txt":                        "# SubFrame Index\n\n- [ABI](docs/agent/abi-contract.md)\n",
		"include/subframe_core.h":         "// header",
	}
	dirs := map[string][]string{
		"docs/guide": {"getting-started.md"},
		"docs/agent": {"abi-contract.md"},
		"skills":     {"subframe-verify"},
	}
	return files, dirs
}

func TestDocsServiceLoadAndNavigation(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	store := setupFixtureStore(test, files, dirs)

	service, err := services.NewDocsService(store, services.DocsOptions{
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
		VerifyLinks: true,
	})
	if err != nil {
		test.Fatalf("NewDocsService failed: %v", err)
	}

	summaries := service.ListPages(context.Background())
	if len(summaries) != 5 {
		test.Fatalf("expected 5 docs pages, got %d", len(summaries))
	}
	if summaries[0].NavTitle != "Overview" || summaries[0].Path != "/docs/" {
		test.Fatalf("unexpected first summary: %+v", summaries[0])
	}
	if summaries[2].NavTitle != "ABI contract" {
		test.Fatalf("expected acronym title ABI contract, got %q", summaries[2].NavTitle)
	}

	overview, err := service.GetPage(context.Background(), "/docs")
	if err != nil {
		test.Fatalf("GetPage(/docs) failed: %v", err)
	}
	if !strings.Contains(overview.HTML, `href="/docs/agent/abi-contract/"`) {
		test.Fatalf("expected rewritten internal doc link in HTML: %s", overview.HTML)
	}
	if !strings.Contains(overview.HTML, `(private repository)`) {
		test.Fatalf("expected private repository lock label in HTML: %s", overview.HTML)
	}
	if strings.Contains(overview.Description, "(private repository)") {
		test.Fatalf("private repository label leaked into Description: %q", overview.Description)
	}
	for _, section := range overview.Sections {
		if strings.Contains(section.Text, "(private repository)") {
			test.Fatalf("private repository label leaked into section %q: %q", section.ID, section.Text)
		}
	}
	if privateSearch := service.Search(context.Background(), "private repository", 5); len(privateSearch.Results) != 0 {
		test.Fatalf("private repository label leaked into search index: %+v", privateSearch.Results)
	}
	if overview.Previous != nil || overview.Next == nil || overview.Next.Path != "/docs/guide/getting-started/" {
		test.Fatalf("unexpected overview pager: prev=%+v next=%+v", overview.Previous, overview.Next)
	}

	skillDoc, err := service.GetPage(context.Background(), "/docs/skills/subframe-verify/")
	if err != nil {
		test.Fatalf("GetPage(skill) failed: %v", err)
	}
	if skillDoc.Description != "Verify cores with kl-eval." {
		test.Fatalf("expected frontmatter description, got %q", skillDoc.Description)
	}

	markdown, err := service.GetMarkdown(context.Background(), "/docs.md")
	if err != nil {
		test.Fatalf("GetMarkdown(/docs.md) failed: %v", err)
	}
	if !strings.Contains(markdown, "The repository is private for now") {
		test.Fatalf("expected private note in markdown: %s", markdown)
	}

	if _, err := service.GetPage(context.Background(), "/docs/does-not-exist/"); !errors.Is(err, services.ErrDocNotFound) {
		test.Fatalf("expected ErrDocNotFound, got %v", err)
	}
	if _, err := service.GetMarkdown(context.Background(), "/docs/missing.md"); !errors.Is(err, services.ErrDocNotFound) {
		test.Fatalf("expected ErrDocNotFound for markdown, got %v", err)
	}

	sitemap := service.SitemapPaths(context.Background())
	if len(sitemap) != 6 || sitemap[0] != "/" {
		test.Fatalf("unexpected sitemap paths: %v", sitemap)
	}
	if !strings.Contains(service.GetLLMsTxt(context.Background()), "/docs/agent/abi-contract/") {
		test.Fatalf("expected rewritten llms.txt link, got %s", service.GetLLMsTxt(context.Background()))
	}
}

func TestDocsServiceSearch(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	store := setupFixtureStore(test, files, dirs)

	service, err := services.NewDocsService(store, services.DocsOptions{
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
		VerifyLinks: true,
	})
	if err != nil {
		test.Fatalf("NewDocsService failed: %v", err)
	}

	empty := service.Search(context.Background(), "   ", 0)
	if len(empty.Results) != 0 || !strings.Contains(empty.Status, "kl-eval") {
		test.Fatalf("unexpected empty search response: %+v", empty)
	}

	hit := service.Search(context.Background(), "slot_commit_batch", 5)
	if len(hit.Results) != 1 {
		test.Fatalf("expected 1 match for slot_commit_batch, got %d", len(hit.Results))
	}
	if hit.Results[0].URL != "/docs/agent/abi-contract/#core-lifecycle" {
		test.Fatalf("unexpected result URL: %q", hit.Results[0].URL)
	}
	if hit.Status != "" {
		test.Fatalf("expected empty status on match, got %q", hit.Status)
	}
	foundHighlight := false
	for _, part := range hit.Results[0].ExcerptPart {
		if part.Highlight && strings.EqualFold(part.Text, "slot_commit_batch") {
			foundHighlight = true
		}
	}
	if !foundHighlight {
		test.Fatalf("expected highlighted match in excerpt parts: %+v", hit.Results[0].ExcerptPart)
	}

	miss := service.Search(context.Background(), "nonexistent-symbol-xyz", 5)
	if len(miss.Results) != 0 || !strings.Contains(miss.Status, "Nothing matches") {
		test.Fatalf("unexpected miss search response: %+v", miss)
	}
}

func TestDocsServiceRejectsUnsafeLinksAndMissingFiles(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	files["README.md"] = "# Bad\n\n[Click](javascript:alert(1))\n"
	store := setupFixtureStore(test, files, dirs)

	if _, err := services.NewDocsService(store, services.DocsOptions{VerifyLinks: true}); err == nil {
		test.Fatal("expected unsafe javascript: scheme to fail")
	}

	missingFiles, missingDirs := baseFixtureDocs()
	missingFiles["README.md"] = "# Broken\n\n[Missing](docs/nope.md)\n"
	missingStore := setupFixtureStore(test, missingFiles, missingDirs)
	if _, err := services.NewDocsService(missingStore, services.DocsOptions{VerifyLinks: true}); err == nil {
		test.Fatal("expected broken relative link to fail when VerifyLinks is true")
	}
}

func TestDocsServiceTrimsMultibyteMetaDescriptionSafely(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	// Place multi-byte runes (em-dash and arrow) across the 197-rune truncation boundary.
	longParagraph := strings.Repeat("SubFrame—ABI↗ ", 20)
	files["README.md"] = "# SubFrame\n\n" + longParagraph + "\n"
	store := setupFixtureStore(test, files, dirs)

	service, err := services.NewDocsService(store, services.DocsOptions{
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
		VerifyLinks: true,
	})
	if err != nil {
		test.Fatalf("NewDocsService failed: %v", err)
	}

	overview, err := service.GetPage(context.Background(), "/docs/")
	if err != nil {
		test.Fatalf("GetPage(/docs/) failed: %v", err)
	}
	if !utf8.ValidString(overview.Description) {
		test.Fatalf("truncated description is invalid UTF-8: %q", overview.Description)
	}
	if !strings.HasSuffix(overview.Description, "...") {
		test.Fatalf("expected ellipsis suffix on truncated description: %q", overview.Description)
	}
	if runeCount := utf8.RuneCountInString(overview.Description); runeCount > 200 {
		test.Fatalf("expected truncated description <= 200 runes, got %d", runeCount)
	}
}

func TestDocsServicePreservesCodeFencesAndInlineCode(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	files["README.md"] = strings.Join([]string{
		"# SubFrame",
		"",
		"Read [ABI](docs/agent/abi-contract.md), [`slot_commit_batch`](docs/agent/abi-contract.md), and [Header](include/subframe_core.h \"ABI Header\").",
		"",
		"Inline examples: `rc = vtable[op](ctx);`, `table[0](std::ptr::null())`, and `` `[Missing](docs/nope.md)` ``.",
		"",
		"```c",
		"rc = vtable[op](ctx);",
		"table[0](std::ptr::null());",
		"// [Broken](docs/nope.md) and [Bad](javascript:alert(1))",
		"```",
		"",
		"~~~cpp",
		"auto result = dispatch[idx](std::move(state));",
		"~~~",
		"",
		"    indented = handlers[slot](ctx);",
		"",
	}, "\n")
	store := setupFixtureStore(test, files, dirs)

	service, err := services.NewDocsService(store, services.DocsOptions{
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
		VerifyLinks: true,
	})
	if err != nil {
		test.Fatalf("NewDocsService failed on code-fenced link-like text: %v", err)
	}

	overview, err := service.GetPage(context.Background(), "/docs/")
	if err != nil {
		test.Fatalf("GetPage(/docs/) failed: %v", err)
	}
	for _, want := range []string{
		`href="/docs/agent/abi-contract/"`,
		`<code>slot_commit_batch</code>`,
		`title="ABI Header"`,
		`https://github.com/jayleaton/recipe-kit/blob/main/include/subframe_core.h`,
	} {
		if !strings.Contains(overview.HTML, want) {
			test.Fatalf("expected %q in rendered HTML: %s", want, overview.HTML)
		}
	}
	for _, verbatim := range []string{
		"rc = vtable[op](ctx);",
		"table[0](std::ptr::null());",
		"// [Broken](docs/nope.md) and [Bad](javascript:alert(1))",
		"auto result = dispatch[idx](std::move(state));",
		"indented = handlers[slot](ctx);",
		"`rc = vtable[op](ctx);`",
		"`table[0](std::ptr::null())`",
	} {
		if !strings.Contains(overview.Markdown, verbatim) {
			test.Fatalf("code snippet %q was rewritten or lost in Markdown:\n%s", verbatim, overview.Markdown)
		}
	}
	for _, forbidden := range []string{
		"github.com/jayleaton/recipe-kit/tree/main/ctx",
		"github.com/jayleaton/recipe-kit/blob/main/docs/nope.md",
	} {
		if strings.Contains(overview.Markdown, forbidden) || strings.Contains(overview.HTML, forbidden) {
			test.Fatalf("code snippet was erroneously rewritten to %q", forbidden)
		}
	}
}

func TestDocsServiceRejectsUnsafeReferenceLinks(test *testing.T) {
	test.Parallel()
	files, dirs := baseFixtureDocs()
	files["README.md"] = "# Bad\n\n[Click][bad]\n\n[bad]: javascript:alert(1)\n"
	store := setupFixtureStore(test, files, dirs)

	if _, err := services.NewDocsService(store, services.DocsOptions{VerifyLinks: true}); err == nil {
		test.Fatal("expected unsafe reference-style javascript: link to fail")
	}
}

type testDirStore struct {
	root string
}

func (store testDirStore) ReadFile(relativePath string) ([]byte, error) {
	return os.ReadFile(filepath.Join(store.root, filepath.FromSlash(relativePath)))
}

func (store testDirStore) ReadDir(relativePath string) ([]string, error) {
	entries, err := os.ReadDir(filepath.Join(store.root, filepath.FromSlash(relativePath)))
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names, nil
}

func (store testDirStore) Exists(relativePath string) bool {
	_, err := os.Stat(filepath.Join(store.root, filepath.FromSlash(relativePath)))
	return err == nil
}

func TestDocsServiceLoadsRepositoryDocs(test *testing.T) {
	test.Parallel()
	repoRoot, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		test.Fatalf("resolve repo root: %v", err)
	}
	service, err := services.NewDocsService(testDirStore{root: repoRoot}, services.DocsOptions{
		RepoURL:     "https://github.com/jayleaton/recipe-kit",
		RepoPrivate: true,
		VerifyLinks: true,
	})
	if err != nil {
		test.Fatalf("NewDocsService failed on repository docs: %v", err)
	}
	if len(service.ListPages(context.Background())) == 0 {
		test.Fatal("expected repository docs to load at least one page")
	}
}
