package services

import (
	"context"
	"slices"
	"strings"
)

// Brand describes product naming and site metadata.
type Brand struct {
	Name        string   `json:"name"`
	CLI         string   `json:"cli"`
	Crate       string   `json:"crate"`
	Kind        string   `json:"kind"`
	HeaderFile  string   `json:"headerFile"`
	Headline    []string `json:"headline"`
	Description string   `json:"description"`
	RepoURL     string   `json:"repoUrl"`
	RepoPrivate bool     `json:"repoPrivate"`
}

// Language describes one CI-verified starter core language.
type Language struct {
	ID      string `json:"id"`
	Label   string `json:"label"`
	Command string `json:"command"`
	Build   string `json:"build"`
	Library string `json:"library"`
}

// ArchitecturePart describes one layer in the landing page architecture spread.
type ArchitecturePart struct {
	Code string `json:"code"`
	Name string `json:"name"`
	Text string `json:"text"`
}

// Receipt records a measured verification artifact shown on the landing page.
type Receipt struct {
	Value    string `json:"value"`
	Heading  string `json:"heading"`
	Detail   string `json:"detail"`
	LinkText string `json:"linkText"`
	LinkHref string `json:"linkHref"`
	Command  string `json:"command"`
	Revision string `json:"revision"`
	Date     string `json:"date"`
}

// ScaffoldSelection holds the active starter language and full language list.
type ScaffoldSelection struct {
	ActiveID  string     `json:"activeId"`
	Command   string     `json:"command"`
	Languages []Language `json:"languages"`
}

// LandingView contains all server-owned data rendered on the landing page.
type LandingView struct {
	Brand        Brand              `json:"brand"`
	Scaffold     ScaffoldSelection  `json:"scaffold"`
	Architecture []ArchitecturePart `json:"architecture"`
	Receipts     []Receipt          `json:"receipts"`
}

// CatalogOptions configures CatalogService.
type CatalogOptions struct {
	AppName     string
	RepoURL     string
	RepoPrivate bool
}

// CatalogService provides landing metadata, starter scaffolds, and measured receipts.
type CatalogService struct {
	brand        Brand
	languages    []Language
	architecture []ArchitecturePart
	receipts     []Receipt
}

// NewCatalogService creates a CatalogService with canonical SubFrame product facts.
func NewCatalogService(options CatalogOptions) *CatalogService {
	name := options.AppName
	if name == "" {
		name = "SubFrame"
	}
	const cliName = "subframe"
	brand := Brand{
		Name:        name,
		CLI:         cliName,
		Crate:       cliName,
		Kind:        "inference engine framework",
		HeaderFile:  cliName + "_core.h",
		Headline:    []string{"The Inference", "Engine", "Framework"},
		Description: "The inference engine framework (0.x pre-freeze): a Rust serving shell, a zero-overhead C11 v1.0-candidate step() ABI, opt-in GPU primitives and verification gates. You write the model core.",
		RepoURL:     options.RepoURL,
		RepoPrivate: options.RepoPrivate,
	}
	languages := []Language{
		{ID: "rust", Label: "Rust", Command: cliName + " new my-core --lang rust", Build: "cargo build", Library: "target/debug/libmy_core.so"},
		{ID: "c", Label: "C", Command: cliName + " new my-core --lang c", Build: "make", Library: "./libmy_core.so"},
		{ID: "cpp", Label: "C++", Command: cliName + " new my-core --lang cpp", Build: "make", Library: "./libmy_core.so"},
		{ID: "zig", Label: "Zig", Command: cliName + " new my-core --lang zig", Build: "zig build", Library: "zig-out/lib/libmy_core.so"},
	}
	architecture := []ArchitecturePart{
		{Code: "01.a", Name: "Transport", Text: "The Rust shell serves text HTTP/SSE with Hugging Face tokenizers and minijinja chat templates, failing closed (HTTP 400) on unsupported multimodal or schema inputs."},
		{Code: "01.b", Name: "Scheduler", Text: "Continuous batching keeps slots busy. Speculative decoding and prefix caching share the same serving loop. Multi-rank launch and HTTP vision are planned for v1.1."},
		{Code: "01.c", Name: "GPU", Text: "Opt into CUDA, HIP or Metal primitives, or bring your own kernels."},
	}
	receipts := []Receipt{
		{
			Value:    "0",
			Heading:  "Heap allocations per tick",
			Detail:   "Measured on steady-state scheduler decode and verify ticks. Excludes request setup, teardown, HTTP and your core.",
			LinkText: "Measurement scope ↗",
			LinkHref: "/docs/agent/request-lifecycle/",
			Command:  "cargo test --offline --locked -p rk-scheduler --test zero_alloc_scheduler -- --nocapture",
			Revision: "a6aa08e",
			Date:     "2026-12-26",
		},
		{
			Value:    "11/11",
			Heading:  "Gates caught their planted faults",
			Detail:   "Each gate gets a deliberately broken response from a stand-in server. If a gate lets its fault through, the harness fails the build.",
			LinkText: "Run verification ↗",
			LinkHref: "/docs/guide/verification-and-benchmarking/",
			Command:  "PYTHONPATH=testkit/src python3 -m recipe_testkit selftest",
			Revision: "a6aa08e",
			Date:     "2026-12-26",
		},
	}
	return &CatalogService{
		brand:        brand,
		languages:    languages,
		architecture: architecture,
		receipts:     receipts,
	}
}

// Landing returns the landing page data with the default starter language active.
func (service *CatalogService) Landing(_ context.Context) LandingView {
	selection := ScaffoldSelection{
		ActiveID:  service.languages[0].ID,
		Command:   service.languages[0].Command,
		Languages: slices.Clone(service.languages),
	}
	return LandingView{
		Brand:        service.brand,
		Scaffold:     selection,
		Architecture: slices.Clone(service.architecture),
		Receipts:     slices.Clone(service.receipts),
	}
}

// SelectScaffold selects the requested starter language and returns the updated state.
func (service *CatalogService) SelectScaffold(_ context.Context, languageID string) (ScaffoldSelection, error) {
	normalized := strings.ToLower(strings.TrimSpace(languageID))
	for _, language := range service.languages {
		if language.ID == normalized {
			return ScaffoldSelection{
				ActiveID:  language.ID,
				Command:   language.Command,
				Languages: slices.Clone(service.languages),
			}, nil
		}
	}
	return ScaffoldSelection{}, ErrLanguageNotFound
}
