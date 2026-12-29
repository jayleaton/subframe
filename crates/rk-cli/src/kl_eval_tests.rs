use super::*;

fn row(ids: &[u32], logits: &[f32], row_lse: f32) -> TopKRow {
    TopKRow {
        top_ids: ids.to_vec(),
        top_logits: logits.to_vec(),
        row_lse,
    }
}

#[test]
fn kld_controls_reversed_ids_and_missing_support() {
    let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let same = row_top_and_kld(&ctrl, &ctrl, Some(16), Some(16)).unwrap();
    assert_eq!((same.kl, same.missing_support), (0.0, 0));
    let rev_row = row(&[2, 1], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let rev = row_top_and_kld(&ctrl, &rev_row, Some(16), Some(16)).unwrap();
    assert!((rev.kl - 1.757_779_7).abs() < 1e-3);
    let lse = (2.0f64.exp() + 1.0f64.exp()).ln() as f32;
    let m_row = row(&[3, 4], &[2.0, 1.0], lse);
    let miss = row_top_and_kld(&ctrl, &m_row, Some(16), Some(16)).unwrap();
    assert!(miss.missing_support == 2 && miss.kl > 0.5 && miss.kl.is_finite());
}

#[test]
fn kld_rejects_empty_bad_width_duplicate_oob_nan_and_overflow() {
    let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let empty = row(&[], &[], 0.0);
    assert!(row_top_and_kld(&empty, &empty, Some(16), Some(16)).is_err());
    for bad in [
        row(&[1], &[-0.1], 0.0),
        row(&[1, 1], &[-0.7, -0.7], 0.0),
        row(&[1, 16], &[-0.1, -2.3], 0.0),
        row(&[1, 2], &[f32::NAN, 0.0], 0.0),
        row(&[1, 2], &[f32::INFINITY, 0.0], 0.0),
        row(&[1, 2], &[1e30, 0.0], 0.0),
    ] {
        assert!(row_top_and_kld(&ctrl, &bad, Some(16), Some(16)).is_err());
    }
    for doc in [
        json!({"rows":[{"top_ids":[1,2],"top_logits":[1e50,0.0],"row_lse":0.0}]}),
        json!({"rows":[{"top_ids":[1,"x"],"top_logits":[-0.1,-2.3],"row_lse":0.0}]}),
    ] {
        assert!(parse_http_trace(&doc).is_err());
    }
}

#[test]
fn decode_chunked_bytes_and_cli_flags() {
    let payload = "{\"sym\":\"€🚀\"}".as_bytes();
    let mut wire = Vec::new();
    for part in [&payload[..9], &payload[9..12], &payload[12..]] {
        wire.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
        wire.extend_from_slice(part);
        wire.extend_from_slice(b"\r\n");
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    let decoded = decode_chunked_bytes(&wire).unwrap();
    assert_eq!(std::str::from_utf8(&decoded).unwrap(), "{\"sym\":\"€🚀\"}");
    let bads: &[&[u8]] = &[
        b"",
        b"2\r\n{}\r\n",
        b"2\r\n{}",
        b"2\r\n{}EXTRA",
        b"2\r\n{}EXTRA\r\n0\r\n\r\n",
        b"2\r\n{}\r\n0\r\n",
    ];
    for bad in bads {
        assert!(decode_chunked_bytes(bad).is_err());
    }
    let args = [
        "--core",
        "mock",
        "--device",
        "2",
        "--tokens",
        "8",
        "--deterministic",
        "--json",
    ]
    .map(str::to_string);
    let cfg = parse_args(&args).unwrap().unwrap();
    assert_eq!(
        (cfg.device, cfg.tokens, cfg.deterministic),
        (Some(2), 8, Some(true))
    );
}
