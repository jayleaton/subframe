// Command namelint fails on single-character identifiers in Go and .templ sources.
package main

import (
	"go/ast"
	"go/token"
	"strings"
	"unicode/utf8"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/analysis/singlechecker"
)

const hint = "use a descriptive name: writer, request, test, index, service, caller"

var analyzer = &analysis.Analyzer{
	Name: "namelint",
	Doc:  "reports single-character identifiers",
	Run:  run,
}

func main() { singlechecker.Main(analyzer) }

func run(pass *analysis.Pass) (any, error) {
	skipped := map[*token.File]bool{}
	templFiles := map[*token.File]bool{}
	for _, file := range pass.Files {
		tokenFile := pass.Fset.File(file.Pos())
		if strings.HasSuffix(tokenFile.Name(), "_templ.go") {
			templFiles[tokenFile] = true
		} else if ast.IsGenerated(file) {
			skipped[tokenFile] = true
		}
	}
	for ident := range pass.TypesInfo.Defs {
		if ident.Name == "_" || utf8.RuneCountInString(ident.Name) != 1 {
			continue
		}
		tokenFile := pass.Fset.File(ident.Pos())
		switch {
		case skipped[tokenFile]:
		case templFiles[tokenFile]:
			pass.Reportf(ident.Pos(), "single-character name %q in the .templ source of this file: %s", ident.Name, hint)
		default:
			pass.Reportf(ident.Pos(), "single-character name %q: %s", ident.Name, hint)
		}
	}
	return nil, nil
}
