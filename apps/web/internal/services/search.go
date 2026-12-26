package services

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

const (
	defaultSearchLimit  = 12
	titleHitScore       = 10
	titlePrefixScore    = 5
	pageHitScore        = 4
	maxBodyHitScore     = 5
	excerptLeadContext  = 40
	excerptWindowRunes  = 150
	highlightMultiplier = 2
	defaultSearchPrompt = `Try "kl-eval", "slot_commit_batch" or an error message.`
)

// Search ranks documentation sections matching every whitespace-separated term in query.
func (service *DocsService) Search(_ context.Context, query string, limit int) SearchResponse {
	trimmed := strings.TrimSpace(query)
	if limit <= 0 {
		limit = defaultSearchLimit
	}
	terms := strings.Fields(strings.ToLower(trimmed))
	if len(terms) == 0 {
		return SearchResponse{
			Query:   trimmed,
			Status:  defaultSearchPrompt,
			Results: []SearchResult{},
		}
	}

	type scoredItem struct {
		item   searchItem
		points int
	}
	matches := make([]scoredItem, 0, limit)
	for _, item := range service.index {
		points := scoreItem(item, terms)
		if points > 0 {
			matches = append(matches, scoredItem{item: item, points: points})
		}
	}
	sort.SliceStable(matches, func(left, right int) bool {
		return matches[left].points > matches[right].points
	})
	if len(matches) > limit {
		matches = matches[:limit]
	}

	results := make([]SearchResult, 0, len(matches))
	for _, match := range matches {
		snippet := buildExcerpt(match.item.text, terms)
		results = append(results, SearchResult{
			Page:        match.item.page,
			Group:       match.item.group,
			Title:       match.item.title,
			URL:         match.item.url,
			TitleParts:  highlightParts(match.item.title, terms),
			ExcerptPart: highlightParts(snippet, terms),
		})
	}
	status := ""
	if len(results) == 0 {
		status = fmt.Sprintf(`Nothing matches %q. Try fewer or shorter words.`, trimmed)
	}
	return SearchResponse{
		Query:   trimmed,
		Status:  status,
		Results: results,
	}
}

func scoreItem(item searchItem, terms []string) int {
	title := strings.ToLower(item.title)
	page := strings.ToLower(item.page)
	body := strings.ToLower(item.text)
	total := 0
	for _, term := range terms {
		points := 0
		if strings.Contains(title, term) {
			points += titleHitScore
		}
		if strings.HasPrefix(title, term) {
			points += titlePrefixScore
		}
		if strings.Contains(page, term) {
			points += pageHitScore
		}
		bodyHits := min(strings.Count(body, term), maxBodyHitScore)
		points += bodyHits
		if points == 0 {
			return 0
		}
		total += points
	}
	return total
}

func buildExcerpt(text string, terms []string) string {
	lower := strings.ToLower(text)
	at := 0
	if len(terms) > 0 {
		if found := strings.Index(lower, terms[0]); found > 0 {
			at = found
		}
	}
	runes := []rune(text)
	byteOffset := 0
	runeAt := 0
	for idx, char := range runes {
		if byteOffset >= at {
			runeAt = idx
			break
		}
		byteOffset += len(string(char))
	}
	start := max(0, runeAt-excerptLeadContext)
	end := min(len(runes), start+excerptWindowRunes)
	prefix := ""
	if start > 0 {
		prefix = "..."
	}
	suffix := ""
	if end < len(runes) {
		suffix = "..."
	}
	return prefix + string(runes[start:end]) + suffix
}

func highlightParts(text string, terms []string) []TextPart {
	if text == "" || len(terms) == 0 {
		return []TextPart{{Text: text}}
	}
	escaped := make([]string, 0, len(terms))
	for _, term := range terms {
		if term != "" {
			escaped = append(escaped, regexp.QuoteMeta(term))
		}
	}
	if len(escaped) == 0 {
		return []TextPart{{Text: text}}
	}
	matcher := regexp.MustCompile("(?i)(" + strings.Join(escaped, "|") + ")")
	locs := matcher.FindAllStringIndex(text, -1)
	if len(locs) == 0 {
		return []TextPart{{Text: text}}
	}
	parts := make([]TextPart, 0, len(locs)*highlightMultiplier+1)
	cursor := 0
	for _, loc := range locs {
		if loc[0] > cursor {
			parts = append(parts, TextPart{Text: text[cursor:loc[0]]})
		}
		parts = append(parts, TextPart{Text: text[loc[0]:loc[1]], Highlight: true})
		cursor = loc[1]
	}
	if cursor < len(text) {
		parts = append(parts, TextPart{Text: text[cursor:]})
	}
	return parts
}
