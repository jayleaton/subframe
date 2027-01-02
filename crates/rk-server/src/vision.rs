//! OpenAI multimodal `image_url` HTTP ingress: strict parsing, safe image resolution
//! (data URI + http(s) URL), and vision-span placement.

use crate::types::{ApiError, IncomingChatMessage};
use crate::vision_image::resolve_one;
use rk_scheduler::VisionPayload;
use rk_tokenizer::{ChatMessage, Tokenizer};
use serde_json::Value;

/// Reserved text placeholder inserted for each `image_url` part before chat-template rendering.
pub const IMAGE_PLACEHOLDER: &str = "<|subframe_image|>";
/// Maximum number of `image_url` parts accepted in one chat request.
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Maximum aggregate decoded/fetched image bytes per request.
pub const MAX_TOTAL_IMAGE_BYTES: usize = 32 * 1024 * 1024;

/// One validated `image_url` reference awaiting resolution.
#[derive(Debug, Clone)]
pub struct ImageRef {
    pub url: String,
}

/// Chat message content after text/image_url extraction (image parts become placeholders).
#[derive(Debug, Clone)]
pub struct ExtractedChatContent {
    pub text: String,
    pub images: Vec<ImageRef>,
}

/// Normalized chat messages plus ordered image references for one request.
#[derive(Debug, Clone)]
pub struct NormalizedChat {
    pub messages: Vec<ChatMessage>,
    pub images: Vec<ImageRef>,
}

/// Decoded image payload ready to cross the ABI vision extension.
#[derive(Debug, Clone)]
pub struct ResolvedImage {
    pub dtype: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub data: Vec<u8>,
}

fn bad_image(message: impl Into<String>) -> ApiError {
    ApiError::bad_request(message, Some("messages"))
}

fn reject_reserved_placeholder(text: &str) -> Result<(), ApiError> {
    if text.contains(IMAGE_PLACEHOLDER) {
        return Err(bad_image(format!(
            "text content must not contain the reserved image placeholder `{IMAGE_PLACEHOLDER}`"
        )));
    }
    Ok(())
}

/// Normalize chat messages for the vision-capable chat ingress path.
pub fn normalize_chat_messages(
    incoming: &[IncomingChatMessage],
) -> Result<NormalizedChat, ApiError> {
    let mut messages = Vec::with_capacity(incoming.len());
    let mut images = Vec::new();
    for m in incoming {
        let extracted = extract_chat_content(m.content.as_ref())?;
        if images.len() + extracted.images.len() > MAX_IMAGES_PER_REQUEST {
            return Err(bad_image(format!(
                "at most {MAX_IMAGES_PER_REQUEST} image_url parts are supported per request"
            )));
        }
        images.extend(extracted.images);
        messages.push(ChatMessage {
            role: m.role.clone(),
            content: extracted.text,
            tool_call_id: m.tool_call_id.clone(),
            tool_calls: m.tool_calls.clone().unwrap_or_default(),
        });
    }
    Ok(NormalizedChat { messages, images })
}

/// Extract text and `image_url` references from one message's content value.
pub fn extract_chat_content(content: Option<&Value>) -> Result<ExtractedChatContent, ApiError> {
    let Some(val) = content else {
        return Ok(ExtractedChatContent {
            text: String::new(),
            images: Vec::new(),
        });
    };
    match val {
        Value::Null => Ok(ExtractedChatContent {
            text: String::new(),
            images: Vec::new(),
        }),
        Value::String(s) => {
            reject_reserved_placeholder(s)?;
            Ok(ExtractedChatContent {
                text: s.clone(),
                images: Vec::new(),
            })
        }
        Value::Array(parts) => {
            let mut pieces = Vec::with_capacity(parts.len());
            let mut images = Vec::new();
            for part in parts {
                let Some(obj) = part.as_object() else {
                    return Err(bad_image(
                        "content parts must be objects with `type: \"text\"` or `type: \"image_url\"`",
                    ));
                };
                let Some(kind) = obj.get("type").and_then(Value::as_str) else {
                    return Err(bad_image("content part must include a string `type` field"));
                };
                match kind {
                    "text" => {
                        let Some(text) = obj.get("text").and_then(Value::as_str) else {
                            return Err(bad_image(
                                "text content part must include a string `text` field",
                            ));
                        };
                        reject_reserved_placeholder(text)?;
                        pieces.push(text.to_string());
                    }
                    "image_url" => {
                        let Some(img_obj) = obj.get("image_url").and_then(Value::as_object) else {
                            return Err(bad_image(
                                "image_url content part must include an `image_url` object with a string `url`",
                            ));
                        };
                        let Some(url) = img_obj.get("url").and_then(Value::as_str) else {
                            return Err(bad_image(
                                "image_url content part must include a string `image_url.url`",
                            ));
                        };
                        if url.is_empty() {
                            return Err(bad_image("image_url.url must be a non-empty string"));
                        }
                        if let Some(detail) = img_obj.get("detail") {
                            match detail.as_str() {
                                Some("auto" | "low" | "high") => {}
                                _ => {
                                    return Err(bad_image(
                                        "image_url.detail must be \"auto\", \"low\", or \"high\"",
                                    ));
                                }
                            }
                        }
                        images.push(ImageRef {
                            url: url.to_string(),
                        });
                        pieces.push(IMAGE_PLACEHOLDER.to_string());
                    }
                    other => {
                        return Err(bad_image(format!(
                            "unsupported content part type `{other}`; supported types are `text` and `image_url`"
                        )));
                    }
                }
            }
            Ok(ExtractedChatContent {
                text: pieces.join(" "),
                images,
            })
        }
        _ => Err(bad_image(
            "message content must be a string, array of text/image_url parts, or null",
        )),
    }
}

/// Resolve all image references in order, enforcing per-image and aggregate limits.
pub async fn resolve_images(refs: &[ImageRef]) -> Result<Vec<ResolvedImage>, ApiError> {
    if refs.len() > MAX_IMAGES_PER_REQUEST {
        return Err(bad_image(format!(
            "at most {MAX_IMAGES_PER_REQUEST} image_url parts are supported per request"
        )));
    }
    let mut out = Vec::with_capacity(refs.len());
    let mut total = 0usize;
    for r in refs {
        let img = resolve_one(&r.url).await?;
        total = total
            .checked_add(img.data.len())
            .ok_or_else(|| bad_image("image payload size overflow"))?;
        if total > MAX_TOTAL_IMAGE_BYTES {
            return Err(bad_image(format!(
                "image payloads exceed the {MAX_TOTAL_IMAGE_BYTES}-byte request limit"
            )));
        }
        out.push(img);
    }
    Ok(out)
}

/// Convert resolved images into ABI vision payloads placed at their prompt placeholder positions.
pub fn build_vision_payloads(
    resolved: Vec<ResolvedImage>,
    prompt_text: &str,
    prompt_tokens_len: usize,
    tokenizer: &dyn Tokenizer,
    bos_added: bool,
) -> Result<Vec<VisionPayload>, ApiError> {
    if resolved.is_empty() {
        return Ok(Vec::new());
    }
    let occurrences: Vec<usize> = prompt_text
        .match_indices(IMAGE_PLACEHOLDER)
        .map(|(idx, _)| idx)
        .collect();
    if occurrences.len() != resolved.len() {
        return Err(ApiError::bad_request(
            format!(
                "chat template rendered {} image placeholders for {} image_url parts",
                occurrences.len(),
                resolved.len()
            ),
            Some("chat_template"),
        ));
    }
    let offsets = tokenizer.encode_with_offsets(prompt_text);
    let bos_shift = usize::from(bos_added);
    let mut out = Vec::with_capacity(resolved.len());
    for (img, byte_idx) in resolved.into_iter().zip(occurrences) {
        let token_pos = match &offsets {
            Some(spans) => spans
                .iter()
                .position(|&(_, _, end)| end > byte_idx)
                .unwrap_or(spans.len()),
            None => tokenizer.encode(&prompt_text[..byte_idx]).len(),
        };
        let insert_token_pos = token_pos.saturating_add(bos_shift).min(prompt_tokens_len) as u32;
        out.push(VisionPayload {
            dtype: img.dtype,
            width: img.width,
            height: img.height,
            channels: img.channels,
            insert_token_pos,
            data: img.data,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rk_abi::SF_DTYPE_U8;
    use rk_tokenizer::{ByteTokenizer, MockTokenizer};
    use serde_json::json;

    fn sample_image() -> ResolvedImage {
        ResolvedImage {
            dtype: SF_DTYPE_U8,
            width: 4,
            height: 5,
            channels: 3,
            data: vec![1, 2, 3],
        }
    }

    #[test]
    fn extracts_text_and_image_parts_in_order() {
        let content = json!([
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "low"}},
            {"type": "text", "text": "after"}
        ]);
        let out = extract_chat_content(Some(&content)).expect("extract");
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].url, "data:image/png;base64,AA==");
        assert_eq!(out.text, format!("before {IMAGE_PLACEHOLDER} after"));

        let bad = json!([{"type": "image_url", "data": "s"}]);
        assert!(extract_chat_content(Some(&bad)).is_err());
        let audio = json!([{"type": "input_audio", "data": "s"}]);
        assert!(extract_chat_content(Some(&audio)).is_err());
        let reserved = json!(format!("user {IMAGE_PLACEHOLDER} text"));
        assert!(extract_chat_content(Some(&reserved)).is_err());
    }

    #[test]
    fn places_vision_spans_at_placeholder_token_offsets() {
        let prompt = format!("hi {IMAGE_PLACEHOLDER} bye");
        let byte_pos = prompt.find(IMAGE_PLACEHOLDER).expect("placeholder");
        let byte_tok = ByteTokenizer;
        let payloads = build_vision_payloads(
            vec![sample_image()],
            &prompt,
            prompt.len(),
            &byte_tok,
            false,
        )
        .expect("payloads");
        assert_eq!(payloads[0].insert_token_pos as usize, byte_pos);

        let mock = MockTokenizer;
        let expected = mock.encode(&prompt[..byte_pos]).len();
        let payloads = build_vision_payloads(
            vec![sample_image()],
            &prompt,
            mock.encode(&prompt).len(),
            &mock,
            true,
        )
        .expect("payloads");
        assert_eq!(payloads[0].insert_token_pos as usize, expected + 1);
    }
}
