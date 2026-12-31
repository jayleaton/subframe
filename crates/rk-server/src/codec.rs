//! Pluggable output codec port (`OutputCodec` / `OutputCodecStream`) for assistant reasoning
//! splitting and tool-call extraction across both streaming SSE and buffered JSON chat responses.

use crate::channel_framing::{ChannelFramingStripper, strip_channel_framing};
use crate::tools::{StreamToolDelta, StreamingToolParser, ToolCallOutput, extract_tool_calls};
use rk_tokenizer::{ThinkSplitter, ThinkTags, split_think_with_tags_in_think};

/// Incremental delta emitted by [`OutputCodecStream`] for one decoded text chunk.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OutputStreamDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(usize, ToolCallOutput)>,
}

impl OutputStreamDelta {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }
}

/// Complete parsed assistant message returned by [`OutputCodec::parse_buffered`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCallOutput>,
}

/// Per-request inputs controlling reasoning/channel splitting and tool-call parsing.
#[derive(Debug, Clone, Copy)]
pub struct OutputParseConfig<'a> {
    pub allow_tools: bool,
    pub think_tags: Option<&'a ThinkTags>,
    pub prompt_text: &'a str,
}

/// Per-request stateful streaming parser returned by [`OutputCodec::new_stream`].
pub trait OutputCodecStream: Send {
    /// Consume the next decoded text chunk and emit any ready reasoning, visible content,
    /// or structured tool calls.
    fn push(&mut self, piece: &str) -> OutputStreamDelta;

    /// Flush any held trailing bytes at end-of-stream or stop-sequence termination.
    fn finish(&mut self) -> OutputStreamDelta;

    /// Whether at least one structured tool call was emitted during this stream.
    fn has_tool_calls(&self) -> bool;
}

/// Port for assistant output framing (reasoning/channel splitting + tool-call extraction).
///
/// The shipped [`DefaultOutputCodec`] implements SubFrame's built-in `ThinkSplitter` and
/// `StreamingToolParser` (`<tool_call>`, `<function=...>`, `<[ns:]function_calls>`, and
/// `[TOOL_CALLS]`). Custom adapters can implement alternative wire formats without patching
/// `rk-server`.
pub trait OutputCodec: Send + Sync {
    /// Whether this codec advertises reasoning/thinking support in `GET /v1/models` given the
    /// active server/tokenizer `think_tags`.
    fn supports_thinking(&self, think_tags: Option<&ThinkTags>) -> bool {
        think_tags.is_some()
    }

    /// Construct a per-request streaming output parser for SSE chat responses.
    fn new_stream(&self, cfg: &OutputParseConfig<'_>) -> Box<dyn OutputCodecStream>;

    /// Parse a complete buffered chat response (`stream: false`).
    ///
    /// Default implementation drives [`Self::new_stream`] so custom codecs only need to implement
    /// streaming parsing once unless they require distinct buffered behavior.
    fn parse_buffered(&self, raw_text: &str, cfg: &OutputParseConfig<'_>) -> ParsedOutput {
        let mut stream = self.new_stream(cfg);
        let mut delta = stream.push(raw_text);
        let tail = stream.finish();
        delta.reasoning.push_str(&tail.reasoning);
        delta.content.push_str(&tail.content);
        delta.tool_calls.extend(tail.tool_calls);
        let reasoning_content = (!delta.reasoning.is_empty()).then_some(delta.reasoning);
        let content = if cfg.allow_tools {
            delta.content.trim().to_string()
        } else {
            delta.content
        };
        let tool_calls = delta.tool_calls.into_iter().map(|(_, tc)| tc).collect();
        ParsedOutput {
            reasoning_content,
            content,
            tool_calls,
        }
    }
}

/// Default [`OutputCodec`] adapter combining SubFrame's `ThinkSplitter` and `StreamingToolParser`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultOutputCodec;

struct DefaultOutputCodecStream {
    think: ThinkSplitter,
    channel: ChannelFramingStripper,
    tool_parser: StreamingToolParser,
}

impl OutputCodecStream for DefaultOutputCodecStream {
    fn push(&mut self, piece: &str) -> OutputStreamDelta {
        let d = self.think.push(piece);
        let visible = if !d.content.is_empty() {
            self.channel.push(&d.content)
        } else {
            String::new()
        };
        let td = if !visible.is_empty() {
            self.tool_parser.push(&visible)
        } else {
            StreamToolDelta::default()
        };
        OutputStreamDelta {
            reasoning: d.reasoning,
            content: td.content,
            tool_calls: td.tool_calls,
        }
    }

    fn finish(&mut self) -> OutputStreamDelta {
        let d = self.think.finish();
        let mut visible = if !d.content.is_empty() {
            self.channel.push(&d.content)
        } else {
            String::new()
        };
        visible.push_str(&self.channel.finish());
        let mut td = if !visible.is_empty() {
            self.tool_parser.push(&visible)
        } else {
            StreamToolDelta::default()
        };
        let td2 = self.tool_parser.finish();
        td.content.push_str(&td2.content);
        td.tool_calls.extend(td2.tool_calls);
        OutputStreamDelta {
            reasoning: d.reasoning,
            content: td.content,
            tool_calls: td.tool_calls,
        }
    }

    fn has_tool_calls(&self) -> bool {
        self.tool_parser.has_tool_calls()
    }
}

fn detect_think_open_in_prompt(prompt_text: &str, think_tags: Option<&ThinkTags>) -> bool {
    think_tags.is_some_and(|t| {
        let open_trimmed = t.open.trim_end();
        prompt_text.ends_with(&t.open)
            || (!open_trimmed.is_empty() && prompt_text.trim_end().ends_with(open_trimmed))
    })
}

impl OutputCodec for DefaultOutputCodec {
    fn new_stream(&self, cfg: &OutputParseConfig<'_>) -> Box<dyn OutputCodecStream> {
        let think_open_in_prompt = detect_think_open_in_prompt(cfg.prompt_text, cfg.think_tags);
        Box::new(DefaultOutputCodecStream {
            think: ThinkSplitter::from_option_in_think(
                cfg.think_tags.cloned(),
                think_open_in_prompt,
            ),
            channel: ChannelFramingStripper::new(),
            tool_parser: StreamingToolParser::new(cfg.allow_tools),
        })
    }

    fn parse_buffered(&self, raw_text: &str, cfg: &OutputParseConfig<'_>) -> ParsedOutput {
        let think_open_in_prompt = detect_think_open_in_prompt(cfg.prompt_text, cfg.think_tags);
        let (reasoning_content, visible) =
            split_think_with_tags_in_think(raw_text, cfg.think_tags, think_open_in_prompt);
        let cleaned = strip_channel_framing(&visible);
        let (content, tool_calls) = extract_tool_calls(&cleaned, cfg.allow_tools);
        ParsedOutput {
            reasoning_content,
            content,
            tool_calls,
        }
    }
}
