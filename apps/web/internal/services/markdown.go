package services

import (
	"bytes"
	"fmt"
	"html"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"github.com/alecthomas/chroma/v2"
	chromahtml "github.com/alecthomas/chroma/v2/formatters/html"
	"github.com/alecthomas/chroma/v2/lexers"
	"github.com/alecthomas/chroma/v2/styles"
	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	extast "github.com/yuin/goldmark/extension/ast"
	"github.com/yuin/goldmark/renderer"
	"github.com/yuin/goldmark/text"
	"github.com/yuin/goldmark/util"
)

const (
	wrappedCodeLines  = 2
	sectionHeadingMin = 1
	sectionHeadingMax = 4
	renderPriority    = 100
	anchorTagGroups   = 4
)

type byteRange struct {
	start int
	stop  int
}

var (
	languageAliases = map[string]string{
		"sh":   "bash",
		"toml": "ini",
		"c++":  "cpp",
	}
	languageTitles = map[string]string{
		"bash": "Shell",
		"c":    "C",
		"cpp":  "C++",
		"ini":  "TOML",
		"json": "JSON",
		"rust": "Rust",
		"zig":  "Zig",
		"go":   "Go",
	}
	htmlTagPattern   = regexp.MustCompile(`<[^>]+>`)
	buttonPattern    = regexp.MustCompile(`<button[\s\S]*?</button>`)
	blockEndPattern  = regexp.MustCompile(`</(p|li|td|th|tr|pre)>`)
	headingSplitRe   = regexp.MustCompile(`<h([1-4]) id="([^"]+)">([\s\S]*?)</h[1-4]>`)
	anchorTagPattern = regexp.MustCompile(`(<a [^>]*href="([^"]*)"[^>]*>)([\s\S]*?)</a>`)
	spaceRunPattern  = regexp.MustCompile(`\s+`)
)

const lockMarkup = `<svg class="lock" viewBox="0 0 12 14" aria-hidden="true">` +
	`<path d="M3 6V4a3 3 0 0 1 6 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/>` +
	`<path d="M1 6h10v7H1z" fill="currentColor"/></svg><span class="sr"> (private repository)</span>`

type docRenderer struct {
	headings []Heading
	seen     map[string]int
}

func markdownCodeRanges(source []byte) []byteRange {
	engine := goldmark.New(goldmark.WithExtensions(extension.GFM))
	doc := engine.Parser().Parse(text.NewReader(source))
	var ranges []byteRange
	_ = ast.Walk(doc, func(node ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		switch current := node.(type) {
		case *ast.FencedCodeBlock:
			if current.Info != nil {
				ranges = append(ranges, byteRange{start: current.Info.Segment.Start, stop: current.Info.Segment.Stop})
			}
			lines := current.Lines()
			for index := range lines.Len() {
				seg := lines.At(index)
				ranges = append(ranges, byteRange{start: seg.Start, stop: seg.Stop})
			}
			return ast.WalkSkipChildren, nil
		case *ast.CodeBlock:
			lines := current.Lines()
			for index := range lines.Len() {
				seg := lines.At(index)
				ranges = append(ranges, byteRange{start: seg.Start, stop: seg.Stop})
			}
			return ast.WalkSkipChildren, nil
		case *ast.CodeSpan:
			minStart, maxStop := -1, -1
			for child := current.FirstChild(); child != nil; child = child.NextSibling() {
				if textNode, ok := child.(*ast.Text); ok {
					if minStart < 0 || textNode.Segment.Start < minStart {
						minStart = textNode.Segment.Start
					}
					if textNode.Segment.Stop > maxStop {
						maxStop = textNode.Segment.Stop
					}
				}
			}
			if minStart >= 0 && maxStop > minStart {
				ranges = append(ranges, byteRange{start: minStart, stop: maxStop})
			}
			return ast.WalkSkipChildren, nil
		}
		return ast.WalkContinue, nil
	})
	return ranges
}

func overlapsRanges(start, stop int, ranges []byteRange) bool {
	for _, span := range ranges {
		if start < span.stop && stop > span.start {
			return true
		}
	}
	return false
}

func validateASTLinks(doc ast.Node) error {
	return ast.Walk(doc, func(node ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		var dest string
		switch current := node.(type) {
		case *ast.Link:
			dest = string(current.Destination)
		case *ast.Image:
			dest = string(current.Destination)
		default:
			return ast.WalkContinue, nil
		}
		if schemePattern.MatchString(dest) {
			if err := assertSafeURL(dest); err != nil {
				return ast.WalkStop, err
			}
		}
		return ast.WalkContinue, nil
	})
}

func renderMarkdown(source string) (string, []Heading, error) {
	state := &docRenderer{seen: map[string]int{}}
	engine := goldmark.New(
		goldmark.WithExtensions(extension.GFM),
		goldmark.WithRendererOptions(
			renderer.WithNodeRenderers(util.Prioritized(state, renderPriority)),
		),
	)
	src := []byte(source)
	doc := engine.Parser().Parse(text.NewReader(src))
	if err := validateASTLinks(doc); err != nil {
		return "", nil, err
	}
	var out bytes.Buffer
	if err := engine.Renderer().Render(&out, src, doc); err != nil {
		return "", nil, err
	}
	return out.String(), state.headings, nil
}

func (state *docRenderer) RegisterFuncs(reg renderer.NodeRendererFuncRegisterer) {
	reg.Register(ast.KindHeading, state.renderHeading)
	reg.Register(ast.KindFencedCodeBlock, state.renderFencedCodeBlock)
	reg.Register(ast.KindCodeBlock, state.renderIndentedCodeBlock)
	reg.Register(extast.KindTable, state.renderTable)
}

func (state *docRenderer) renderHeading(writer util.BufWriter, source []byte, node ast.Node, entering bool) (ast.WalkStatus, error) {
	heading := node.(*ast.Heading)
	tag := "h" + strconv.Itoa(heading.Level)
	if entering {
		plainText := extractPlainText(heading, source)
		base := slugify(plainText)
		count := state.seen[base]
		state.seen[base] = count + 1
		id := base
		if count > 0 {
			id = fmt.Sprintf("%s-%d", base, count)
		}
		state.headings = append(state.headings, Heading{ID: id, Text: plainText, Depth: heading.Level})
		_, _ = writer.WriteString(`<` + tag + ` id="` + html.EscapeString(id) + `">`)
		if heading.Level > 1 {
			_, _ = writer.WriteString(`<a class="anchor" href="#` + html.EscapeString(id) + `">`)
		}
		return ast.WalkContinue, nil
	}
	if heading.Level > 1 {
		_, _ = writer.WriteString(`</a>`)
	}
	_, _ = writer.WriteString(`</` + tag + ">\n")
	return ast.WalkContinue, nil
}

func (state *docRenderer) renderFencedCodeBlock(writer util.BufWriter, source []byte, node ast.Node, entering bool) (ast.WalkStatus, error) {
	if !entering {
		return ast.WalkContinue, nil
	}
	block := node.(*ast.FencedCodeBlock)
	lang := strings.ToLower(strings.TrimSpace(string(block.Language(source))))
	code := readBlockLines(block.Lines(), source)
	_, _ = writer.WriteString(renderCodeBlock(code, lang))
	return ast.WalkSkipChildren, nil
}

func (state *docRenderer) renderIndentedCodeBlock(writer util.BufWriter, source []byte, node ast.Node, entering bool) (ast.WalkStatus, error) {
	if !entering {
		return ast.WalkContinue, nil
	}
	block := node.(*ast.CodeBlock)
	code := readBlockLines(block.Lines(), source)
	_, _ = writer.WriteString(renderCodeBlock(code, "text"))
	return ast.WalkSkipChildren, nil
}

func (state *docRenderer) renderTable(writer util.BufWriter, _ []byte, _ ast.Node, entering bool) (ast.WalkStatus, error) {
	if entering {
		_, _ = writer.WriteString(`<div class="table" tabindex="0" role="region" aria-label="Table"><table>`)
	} else {
		_, _ = writer.WriteString("</table></div>\n")
	}
	return ast.WalkContinue, nil
}

func readBlockLines(lines *text.Segments, source []byte) string {
	var builder strings.Builder
	for index := range lines.Len() {
		segment := lines.At(index)
		builder.Write(segment.Value(source))
	}
	return strings.TrimSuffix(builder.String(), "\n")
}

func renderCodeBlock(code, lang string) string {
	canonical := lang
	if alias, ok := languageAliases[lang]; ok {
		canonical = alias
	}
	title := "Text"
	if known, ok := languageTitles[canonical]; ok {
		title = known
	}
	lineCount := strings.Count(code, "\n") + 1
	wrapped := lineCount <= wrappedCodeLines

	var builder strings.Builder
	if wrapped {
		builder.WriteString(`<div class="code wrapped">`)
	} else {
		builder.WriteString(`<div class="code"><div class="code-label">` + html.EscapeString(title) + `</div>`)
	}
	builder.WriteString(`<button class="code-copy" type="button" data-copy aria-label="Copy code">Copy</button>`)
	builder.WriteString(`<pre tabindex="0"><code>` + highlightCode(code, canonical) + "</code></pre></div>\n")
	return builder.String()
}

func highlightCode(code, lang string) string {
	if lang == "" || lang == "text" {
		return html.EscapeString(code)
	}
	lexer := lexers.Get(lang)
	if lexer == nil {
		return html.EscapeString(code)
	}
	lexer = chroma.Coalesce(lexer)
	iterator, err := lexer.Tokenise(nil, code)
	if err != nil {
		return html.EscapeString(code)
	}
	formatter := chromahtml.New(
		chromahtml.PreventSurroundingPre(true),
		chromahtml.WithClasses(true),
		chromahtml.ClassPrefix("tok-"),
	)
	var out bytes.Buffer
	if err := formatter.Format(&out, styles.Fallback, iterator); err != nil {
		return html.EscapeString(code)
	}
	return out.String()
}

func extractPlainText(node ast.Node, source []byte) string {
	var builder strings.Builder
	_ = ast.Walk(node, func(child ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		switch current := child.(type) {
		case *ast.Text:
			builder.Write(current.Segment.Value(source))
			if current.SoftLineBreak() {
				builder.WriteByte(' ')
			}
		case *ast.CodeSpan:
			for part := current.FirstChild(); part != nil; part = part.NextSibling() {
				if textNode, ok := part.(*ast.Text); ok {
					builder.Write(textNode.Segment.Value(source))
				}
			}
			return ast.WalkSkipChildren, nil
		}
		return ast.WalkContinue, nil
	})
	return collapseSpaces(builder.String())
}

func slugify(text string) string {
	var builder strings.Builder
	for _, char := range strings.ToLower(text) {
		switch {
		case unicode.IsLetter(char) || unicode.IsNumber(char) || char == '_' || char == '-':
			builder.WriteRune(char)
		case unicode.IsSpace(char):
			builder.WriteByte(' ')
		}
	}
	trimmed := strings.TrimSpace(builder.String())
	return strings.ReplaceAll(trimmed, " ", "-")
}

func splitSections(renderedHTML, fallbackTitle string) []DocSection {
	matches := headingSplitRe.FindAllStringSubmatchIndex(renderedHTML, -1)
	if len(matches) == 0 {
		return []DocSection{{
			ID:      slugify(fallbackTitle),
			Heading: fallbackTitle,
			Text:    cleanSectionBody(renderedHTML),
		}}
	}
	sections := make([]DocSection, 0, len(matches))
	for index, match := range matches {
		depth, _ := strconv.Atoi(renderedHTML[match[2]:match[3]])
		if depth < sectionHeadingMin || depth > sectionHeadingMax {
			continue
		}
		id := renderedHTML[match[4]:match[5]]
		heading := stripHTML(renderedHTML[match[6]:match[7]])
		bodyStart := match[1]
		bodyEnd := len(renderedHTML)
		if index+1 < len(matches) {
			bodyEnd = matches[index+1][0]
		}
		sections = append(sections, DocSection{
			ID:      id,
			Heading: collapseSpaces(heading),
			Text:    cleanSectionBody(renderedHTML[bodyStart:bodyEnd]),
		})
	}
	return sections
}

func cleanSectionBody(fragment string) string {
	withoutButtons := buttonPattern.ReplaceAllString(fragment, "")
	spaced := blockEndPattern.ReplaceAllString(withoutButtons, " ")
	return collapseSpaces(stripHTML(spaced))
}

func stripHTML(input string) string {
	return html.UnescapeString(htmlTagPattern.ReplaceAllString(input, ""))
}

func collapseSpaces(input string) string {
	return strings.TrimSpace(spaceRunPattern.ReplaceAllString(input, " "))
}

func labelRepoLinks(renderedHTML, repoURL string) string {
	return anchorTagPattern.ReplaceAllStringFunc(renderedHTML, func(link string) string {
		match := anchorTagPattern.FindStringSubmatch(link)
		if len(match) < anchorTagGroups {
			return link
		}
		openTag, href, content := match[1], match[2], match[3]
		if !strings.HasPrefix(href, repoURL) {
			return link
		}
		return openTag + content + lockMarkup + "</a>"
	})
}
