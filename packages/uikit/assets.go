package uikit

import _ "embed"

//go:embed theme.css
var themeCSS []byte

//go:embed base.css
var baseCSS []byte

// ThemeCSS returns the design token stylesheet.
func ThemeCSS() []byte { return themeCSS }

// BaseCSS returns the shared base typography and utility stylesheet.
func BaseCSS() []byte { return baseCSS }
