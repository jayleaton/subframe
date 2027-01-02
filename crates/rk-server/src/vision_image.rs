//! Safe image resolution for HTTP vision ingress: data URI decoding, bounded http(s)
//! fetching, and PNG/JPEG/WebP/GIF header metadata extraction.

use crate::types::ApiError;
use crate::vision::ResolvedImage;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rk_abi::SF_DTYPE_U8;
use std::sync::OnceLock;
use std::time::Duration;

/// Maximum decoded/fetched bytes for one image.
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum length of a `data:` URI string before decoding.
pub const MAX_DATA_URI_LEN: usize = 12 * 1024 * 1024;
/// Maximum length of an `http(s)` image URL.
pub const MAX_URL_LEN: usize = 4096;
/// Maximum accepted image width or height in pixels.
pub const MAX_IMAGE_DIMENSION: u32 = 8192;
/// Maximum accepted image pixel count.
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REDIRECTS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageFormat {
    Png,
    Jpeg,
    WebP,
    Gif,
}

impl ImageFormat {
    fn from_media_type(media: &str) -> Option<Self> {
        match media {
            "image/png" => Some(Self::Png),
            "image/jpeg" | "image/jpg" => Some(Self::Jpeg),
            "image/webp" => Some(Self::WebP),
            "image/gif" => Some(Self::Gif),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ImageMeta {
    format: ImageFormat,
    width: u32,
    height: u32,
    channels: u32,
}

fn bad_image(message: impl Into<String>) -> ApiError {
    ApiError::bad_request(message, Some("messages"))
}

pub(crate) async fn resolve_one(url: &str) -> Result<ResolvedImage, ApiError> {
    if url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        return decode_data_uri(url);
    }
    let is_http = url
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || url
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"));
    if is_http {
        return fetch_url(url).await;
    }
    Err(bad_image(
        "image_url.url must be a data: URI or an http(s) URL",
    ))
}

fn decode_data_uri(url: &str) -> Result<ResolvedImage, ApiError> {
    if url.len() > MAX_DATA_URI_LEN {
        return Err(bad_image(format!(
            "image_url data URI exceeds the {MAX_DATA_URI_LEN}-byte limit"
        )));
    }
    let rest = &url[5..];
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| bad_image("image_url data URI must contain a `,` separator"))?;
    let mut meta_parts = meta.split(';');
    let media = meta_parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let format = ImageFormat::from_media_type(&media).ok_or_else(|| {
        bad_image(format!(
            "unsupported image media type `{media}`; supported types are png, jpeg, webp, gif"
        ))
    })?;
    if !meta_parts.any(|p| p.trim().eq_ignore_ascii_case("base64")) {
        return Err(bad_image(
            "image_url data URI must be base64-encoded (`;base64,`)",
        ));
    }
    let max_encoded = MAX_IMAGE_BYTES
        .div_ceil(3)
        .saturating_mul(4)
        .saturating_add(1024);
    if payload.len() > max_encoded {
        return Err(bad_image(format!(
            "image_url payload exceeds the {MAX_IMAGE_BYTES}-byte image limit"
        )));
    }
    let cleaned: Vec<u8> = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let data = STANDARD
        .decode(&cleaned)
        .map_err(|_| bad_image("image_url data URI contains invalid base64 data"))?;
    finish_image(data, format)
}

fn finish_image(data: Vec<u8>, declared: ImageFormat) -> Result<ResolvedImage, ApiError> {
    if data.is_empty() {
        return Err(bad_image("image payload is empty"));
    }
    if data.len() > MAX_IMAGE_BYTES {
        return Err(bad_image(format!(
            "image payload exceeds the {MAX_IMAGE_BYTES}-byte image limit"
        )));
    }
    let meta = parse_image_meta(&data)?;
    if meta.format != declared {
        return Err(bad_image(
            "image payload format does not match its declared media type",
        ));
    }
    Ok(ResolvedImage {
        dtype: SF_DTYPE_U8,
        width: meta.width,
        height: meta.height,
        channels: meta.channels,
        data,
    })
}

fn validate_meta(
    format: ImageFormat,
    width: u32,
    height: u32,
    channels: u32,
) -> Result<ImageMeta, ApiError> {
    if width == 0 || height == 0 {
        return Err(bad_image("image dimensions must be non-zero"));
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(bad_image(format!(
            "image dimensions {width}x{height} exceed the {MAX_IMAGE_DIMENSION}-pixel limit"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(bad_image(format!(
            "image pixel count {pixels} exceeds the {MAX_IMAGE_PIXELS}-pixel limit"
        )));
    }
    if !(1..=4).contains(&channels) {
        return Err(bad_image("image channel count must be between 1 and 4"));
    }
    Ok(ImageMeta {
        format,
        width,
        height,
        channels,
    })
}

fn parse_image_meta(data: &[u8]) -> Result<ImageMeta, ApiError> {
    if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        if data.len() < 33 || u32::from_be_bytes([data[8], data[9], data[10], data[11]]) != 13 {
            return Err(bad_image("image_url PNG payload has an invalid IHDR chunk"));
        }
        if &data[12..16] != b"IHDR" {
            return Err(bad_image("image_url PNG payload is missing IHDR"));
        }
        let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        let bit_depth = data[24];
        if !(1..=16).contains(&bit_depth) {
            return Err(bad_image("image_url PNG payload has an invalid bit depth"));
        }
        let channels = match data[25] {
            0 => 1,
            2 => 3,
            3 => 1,
            4 => 2,
            6 => 4,
            _ => {
                return Err(bad_image(
                    "image_url PNG payload has an unsupported color type",
                ));
            }
        };
        return validate_meta(ImageFormat::Png, width, height, channels);
    }
    if data.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2usize;
        while i + 4 <= data.len() {
            if data[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                break;
            }
            let marker = data[i];
            i += 1;
            if marker == 0x00 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
                continue;
            }
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if i + 2 > data.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > data.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof {
                if seg_len < 8 {
                    return Err(bad_image("image_url JPEG SOF segment is truncated"));
                }
                let height = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                let width = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                let channels = u32::from(data[i + 7]);
                return validate_meta(ImageFormat::Jpeg, width, height, channels);
            }
            i += seg_len;
        }
        return Err(bad_image("image_url JPEG payload has no SOF frame header"));
    }
    if data.len() >= 16 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        match &data[12..16] {
            b"VP8X" => {
                if data.len() < 30 {
                    return Err(bad_image("image_url WebP VP8X payload is truncated"));
                }
                let flags = data[20];
                let width = 1 + u32::from_le_bytes([data[24], data[25], data[26], 0]);
                let height = 1 + u32::from_le_bytes([data[27], data[28], data[29], 0]);
                let channels = if flags & 0x10 != 0 { 4 } else { 3 };
                return validate_meta(ImageFormat::WebP, width, height, channels);
            }
            b"VP8 " => {
                if data.len() < 30 || data[23..26] != [0x9D, 0x01, 0x2A] {
                    return Err(bad_image("image_url WebP VP8 payload is invalid"));
                }
                let width = u32::from(u16::from_le_bytes([data[26], data[27]]) & 0x3FFF);
                let height = u32::from(u16::from_le_bytes([data[28], data[29]]) & 0x3FFF);
                return validate_meta(ImageFormat::WebP, width, height, 3);
            }
            b"VP8L" => {
                if data.len() < 25 || data[20] != 0x2F {
                    return Err(bad_image("image_url WebP VP8L payload is invalid"));
                }
                let bits = u32::from_le_bytes([data[21], data[22], data[23], data[24]]);
                let width = (bits & 0x3FFF) + 1;
                let height = ((bits >> 14) & 0x3FFF) + 1;
                let channels = if (bits >> 28) & 1 != 0 { 4 } else { 3 };
                return validate_meta(ImageFormat::WebP, width, height, channels);
            }
            _ => return Err(bad_image("image_url WebP payload has an unsupported chunk")),
        }
    }
    if data.len() >= 10 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        let width = u32::from(u16::from_le_bytes([data[6], data[7]]));
        let height = u32::from(u16::from_le_bytes([data[8], data[9]]));
        return validate_meta(ImageFormat::Gif, width, height, 3);
    }
    Err(bad_image(
        "image_url payload is not a supported PNG, JPEG, WebP, or GIF image",
    ))
}

async fn fetch_url(url: &str) -> Result<ResolvedImage, ApiError> {
    if url.len() > MAX_URL_LEN {
        return Err(bad_image(format!(
            "image_url URL exceeds the {MAX_URL_LEN}-character limit"
        )));
    }
    let client = image_client()?;
    let mut resp = client
        .get(url)
        .header(
            reqwest::header::ACCEPT,
            "image/png, image/jpeg, image/webp, image/gif",
        )
        .send()
        .await
        .map_err(|_| bad_image("failed to fetch image_url"))?;
    if !resp.status().is_success() {
        return Err(bad_image(format!(
            "image_url fetch returned HTTP {}",
            resp.status().as_u16()
        )));
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let media = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let format = ImageFormat::from_media_type(&media).ok_or_else(|| {
        bad_image(format!(
            "image_url response Content-Type `{media}` is not a supported image type"
        ))
    })?;
    if let Some(len) = resp.content_length()
        && len > MAX_IMAGE_BYTES as u64
    {
        return Err(bad_image(format!(
            "image_url response exceeds the {MAX_IMAGE_BYTES}-byte image limit"
        )));
    }
    let mut data = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|_| bad_image("failed to read image_url response body"))?
    {
        if data.len().saturating_add(chunk.len()) > MAX_IMAGE_BYTES {
            return Err(bad_image(format!(
                "image_url response exceeds the {MAX_IMAGE_BYTES}-byte image limit"
            )));
        }
        data.extend_from_slice(&chunk);
    }
    finish_image(data, format)
}

fn image_client() -> Result<&'static reqwest::Client, ApiError> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    let built = reqwest::Client::builder()
        .timeout(FETCH_TIMEOUT)
        .connect_timeout(CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::limited(MAX_REDIRECTS))
        .build()
        .map_err(|_| ApiError::internal("failed to initialize image fetch client"))?;
    Ok(CLIENT.get_or_init(|| built))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_header(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&[8, color_type, 0, 0, 0]);
        out.extend_from_slice(&[0, 0, 0, 0]);
        out
    }

    #[test]
    fn parses_supported_image_headers() {
        let png = parse_image_meta(&png_header(56, 28, 2)).expect("png");
        assert_eq!((png.width, png.height, png.channels), (56, 28, 3));

        let mut jpeg = vec![
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 8, 0x00, 0x02, 0x00, 0x03, 3,
        ];
        jpeg.resize(21, 0);
        let jpg = parse_image_meta(&jpeg).expect("jpeg");
        assert_eq!((jpg.width, jpg.height, jpg.channels), (3, 2, 3));

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&4u16.to_le_bytes());
        gif.extend_from_slice(&5u16.to_le_bytes());
        gif.extend_from_slice(&[0, 0, 0, 0]);
        let g = parse_image_meta(&gif).expect("gif");
        assert_eq!((g.width, g.height, g.channels), (4, 5, 3));

        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&[0; 4]);
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"VP8X");
        webp.extend_from_slice(&[0; 4]);
        webp.push(0x10);
        webp.extend_from_slice(&[0, 0, 0]);
        webp.extend_from_slice(&[9, 0, 0]);
        webp.extend_from_slice(&[19, 0, 0]);
        let w = parse_image_meta(&webp).expect("webp");
        assert_eq!((w.width, w.height, w.channels), (10, 20, 4));
    }

    #[test]
    fn decodes_data_uri_and_rejects_invalid_inputs() {
        let png = png_header(4, 5, 2);
        let uri = format!("data:image/png;base64,{}", STANDARD.encode(&png));
        let img = decode_data_uri(&uri).expect("decode");
        assert_eq!((img.width, img.height, img.channels), (4, 5, 3));
        assert_eq!(img.data, png);

        assert!(decode_data_uri("data:image/png;base64,!!!").is_err());
        assert!(decode_data_uri("data:image/svg+xml;base64,AA==").is_err());
        assert!(decode_data_uri("data:image/png,AA==").is_err());
        assert!(decode_data_uri("data:image/png;base64,AA==").is_err());
    }
}
