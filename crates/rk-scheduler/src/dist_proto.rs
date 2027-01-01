//! Low-latency binary framing protocol for lockstep multi-rank TP/PP control-plane dispatch.
//!
//! All hot-path encoding and decoding writes directly into caller-owned reusable `Vec<u8>`
//! buffers with zero JSON and zero steady-state heap allocations.

use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub const PROTO_MAGIC: [u8; 4] = *b"SFCP";
pub const PROTO_VERSION: u32 = 2;
pub const HEADER_LEN: usize = 8;
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_HELLO_BYTES: usize = 4096;
pub const HELLO_READ_TIMEOUT: Duration = Duration::from_secs(2);

// Header flags
pub const FLAG_REQUIRE_ACK: u8 = 1 << 0;
pub const FLAG_RETURN_OUTPUT: u8 = 1 << 1;
pub const FLAG_HAS_CONFIDENCES: u8 = 1 << 2;
pub const FLAG_HAS_SLOT_SAMPLING: u8 = 1 << 3;

// Handshake opcodes
pub const OP_HELLO: u8 = 0x01;
pub const OP_WELCOME: u8 = 0x02;
pub const OP_READY: u8 = 0x03;

// Slot lifecycle opcodes
pub const OP_SLOT_ALLOC: u8 = 0x10;
pub const OP_SLOT_FREE: u8 = 0x11;
pub const OP_SLOT_RESET: u8 = 0x12;
pub const OP_SLOT_CLONE_COW: u8 = 0x13;
pub const OP_SLOT_SNAPSHOT: u8 = 0x14;
pub const OP_SLOT_COMMIT_BATCH: u8 = 0x15;
pub const OP_SLOT_ROLLBACK: u8 = 0x16;
pub const OP_SLOT_SPILL: u8 = 0x17;
pub const OP_SLOT_RESTORE: u8 = 0x18;

// Hot-path execution opcodes
pub const OP_STEP: u8 = 0x20;
pub const OP_COMMIT_AND_ABSORB: u8 = 0x21;

// External drafter opcodes
pub const OP_DRAFT_RESET_SLOT: u8 = 0x30;
pub const OP_DRAFT_CLONE_SLOT: u8 = 0x31;
pub const OP_DRAFT_ABSORB: u8 = 0x32;
pub const OP_DRAFT_PROPOSE: u8 = 0x33;
pub const OP_DRAFT_SPILL: u8 = 0x34;
pub const OP_DRAFT_RESTORE: u8 = 0x35;

// Vision span opcodes
pub const OP_VISION_ENCODE: u8 = 0x40;
pub const OP_VISION_SPAN_FREE: u8 = 0x41;

// Lifecycle / admin opcodes
pub const OP_RELOAD: u8 = 0x50;
pub const OP_SHUTDOWN: u8 = 0x5F;

// Follower -> Coordinator reply opcodes
pub const OP_ACK: u8 = 0x80;
pub const OP_STEP_OUTPUT: u8 = 0x82;
pub const OP_DRAFT_OUTPUT: u8 = 0x83;
pub const OP_ASYNC_ERROR: u8 = 0x8F;

/// Begin encoding a frame into a reusable byte buffer (reserves the 8-byte header).
#[inline]
pub fn begin_frame(buf: &mut Vec<u8>, opcode: u8, flags: u8) {
    buf.clear();
    buf.extend_from_slice(&[opcode, flags, 0, 0, 0, 0, 0, 0]);
}

/// Finalize the 8-byte frame header with the exact payload length.
#[inline]
pub fn finish_frame(buf: &mut [u8]) {
    debug_assert!(buf.len() >= HEADER_LEN);
    let payload_len = (buf.len() - HEADER_LEN) as u32;
    buf[4..8].copy_from_slice(&payload_len.to_le_bytes());
}

/// Mutate the frame flags byte in-place (zero copy / zero alloc for per-peer routing).
#[inline]
pub fn set_frame_flags(buf: &mut [u8], flags: u8) {
    debug_assert!(buf.len() >= HEADER_LEN);
    buf[1] = flags;
}

#[inline]
pub fn put_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

#[inline]
pub fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u32_slice(buf: &mut Vec<u8>, slice: &[u32]) {
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub fn put_u64_slice(buf: &mut Vec<u8>, slice: &[u64]) {
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub fn put_f32_slice(buf: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub fn put_bytes_u32_len(buf: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
}

/// Zero-allocation cursor over a received frame payload slice.
pub struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    #[inline]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub fn read_u8(&mut self) -> io::Result<u8> {
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "truncated u8"));
        };
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub fn read_u32(&mut self) -> io::Result<u32> {
        let end = self.pos + 4;
        if end > self.bytes.len() {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "truncated u32"));
        }
        let arr: [u8; 4] = self.bytes[self.pos..end].try_into().expect("4 bytes");
        self.pos = end;
        Ok(u32::from_le_bytes(arr))
    }

    #[inline]
    pub fn read_i32(&mut self) -> io::Result<i32> {
        let end = self.pos + 4;
        if end > self.bytes.len() {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "truncated i32"));
        }
        let arr: [u8; 4] = self.bytes[self.pos..end].try_into().expect("4 bytes");
        self.pos = end;
        Ok(i32::from_le_bytes(arr))
    }

    #[inline]
    pub fn read_u64(&mut self) -> io::Result<u64> {
        let end = self.pos + 8;
        if end > self.bytes.len() {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "truncated u64"));
        }
        let arr: [u8; 8] = self.bytes[self.pos..end].try_into().expect("8 bytes");
        self.pos = end;
        Ok(u64::from_le_bytes(arr))
    }

    #[inline]
    pub fn read_f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    pub fn read_exact_bytes(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "length overflow"))?;
        if end > self.bytes.len() {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "truncated bytes"));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    #[inline]
    pub fn read_u32_into(&mut self, dst: &mut [u32]) -> io::Result<()> {
        let byte_len = dst
            .len()
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "u32 slice overflow"))?;
        let raw = self.read_exact_bytes(byte_len)?;
        for (slot, &chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
            *slot = u32::from_le_bytes(chunk);
        }
        Ok(())
    }

    #[inline]
    pub fn read_u64_into(&mut self, dst: &mut [u64]) -> io::Result<()> {
        let byte_len = dst
            .len()
            .checked_mul(8)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "u64 slice overflow"))?;
        let raw = self.read_exact_bytes(byte_len)?;
        for (slot, &chunk) in dst.iter_mut().zip(raw.as_chunks::<8>().0) {
            *slot = u64::from_le_bytes(chunk);
        }
        Ok(())
    }

    #[inline]
    pub fn read_f32_into(&mut self, dst: &mut [f32]) -> io::Result<()> {
        let byte_len = dst
            .len()
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "f32 slice overflow"))?;
        let raw = self.read_exact_bytes(byte_len)?;
        for (slot, &chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
            *slot = f32::from_le_bytes(chunk);
        }
        Ok(())
    }

    pub fn read_string_u32(&mut self) -> io::Result<String> {
        let len = self.read_u32()? as usize;
        let raw = self.read_exact_bytes(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

/// Write a finalized frame buffer to `stream`.
#[inline]
pub fn write_frame(stream: &mut TcpStream, frame: &[u8]) -> io::Result<()> {
    stream.write_all(frame)
}

/// Read one framed message into `payload_buf` (resizing only if payload exceeds current capacity).
pub fn read_frame_into(stream: &mut TcpStream, payload_buf: &mut Vec<u8>) -> io::Result<(u8, u8)> {
    read_frame_into_bounded(stream, payload_buf, MAX_FRAME_BYTES)
}

/// Read one framed message into `payload_buf`, enforcing an explicit `max_bytes` payload cap.
pub fn read_frame_into_bounded(
    stream: &mut TcpStream,
    payload_buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<(u8, u8)> {
    let mut hdr = [0u8; HEADER_LEN];
    stream.read_exact(&mut hdr)?;
    let opcode = hdr[0];
    let flags = hdr[1];
    let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if payload_len > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("frame payload length {payload_len} exceeds max {max_bytes}"),
        ));
    }
    payload_buf.clear();
    if payload_buf.capacity() < payload_len {
        payload_buf.reserve(payload_len - payload_buf.capacity());
    }
    payload_buf.resize(payload_len, 0);
    if payload_len > 0 {
        stream.read_exact(payload_buf)?;
    }
    Ok((opcode, flags))
}

#[cfg(unix)]
fn peek_nonblocking_byte(stream: &mut TcpStream) -> io::Result<Option<usize>> {
    use std::os::fd::AsRawFd;
    let mut probe = 0u8;
    loop {
        // SAFETY: `stream` owns a live socket descriptor and `probe` is a valid 1-byte buffer.
        let rc = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                (&raw mut probe).cast::<libc::c_void>(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if rc >= 0 {
            return Ok(Some(rc as usize));
        }
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            continue;
        }
        if err.kind() == ErrorKind::WouldBlock {
            return Ok(None);
        }
        return Err(err);
    }
}

#[cfg(not(unix))]
fn peek_nonblocking_byte(stream: &mut TcpStream) -> io::Result<Option<usize>> {
    stream.set_nonblocking(true)?;
    let mut probe = [0u8; 1];
    let peek_res = stream.peek(&mut probe);
    let restore_res = stream.set_nonblocking(false);
    restore_res?;
    match peek_res {
        Ok(n) => Ok(Some(n)),
        Err(err) if err.kind() == ErrorKind::WouldBlock => Ok(None),
        Err(err) => Err(err),
    }
}

/// Non-blocking check for unsolicited follower error frames or TCP disconnect (`EOF`/`RST`).
///
/// Uses a single `MSG_PEEK | MSG_DONTWAIT` `recv` syscall on Unix without toggling `O_NONBLOCK`.
///
/// Returns:
/// - `Ok(None)` when the peer is healthy with no pending bytes (zero RTT wait).
/// - `Ok(Some((opcode, flags)))` when a frame arrived (payload stored in `payload_buf`).
/// - `Err(err)` when the peer disconnected (`UnexpectedEof`) or reset the connection.
pub fn poll_unsolicited_frame(
    stream: &mut TcpStream,
    payload_buf: &mut Vec<u8>,
    read_timeout: Duration,
) -> io::Result<Option<(u8, u8)>> {
    match peek_nonblocking_byte(stream)? {
        None => Ok(None),
        Some(0) => Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "peer closed control connection",
        )),
        Some(_) => {
            stream.set_read_timeout(Some(read_timeout))?;
            let hdr = read_frame_into(stream, payload_buf)?;
            Ok(Some(hdr))
        }
    }
}

/// Encode an `Ack` or `AsyncError` frame into `buf`.
pub fn encode_status_frame(buf: &mut Vec<u8>, opcode: u8, status: i32, value: u32, err_msg: &str) {
    begin_frame(buf, opcode, 0);
    put_i32(buf, status);
    put_u32(buf, value);
    put_bytes_u32_len(buf, err_msg.as_bytes());
    finish_frame(buf);
}

/// Decode an `Ack` or `AsyncError` payload from `payload`.
pub fn decode_status_payload(payload: &[u8]) -> io::Result<(i32, u32, String)> {
    let mut dec = Decoder::new(payload);
    let status = dec.read_i32()?;
    let value = dec.read_u32()?;
    let msg = dec.read_string_u32()?;
    Ok((status, value, msg))
}

/// Encode a v2 `Ready` frame advertising the follower's effective batch/seq/drafter limits.
pub fn encode_ready_frame(
    buf: &mut Vec<u8>,
    status: i32,
    err_msg: &str,
    max_batch_slots: u32,
    max_seq_len: u32,
    has_drafter: bool,
) {
    begin_frame(buf, OP_READY, 0);
    put_i32(buf, status);
    put_u32(buf, 0);
    put_bytes_u32_len(buf, err_msg.as_bytes());
    put_u32(buf, max_batch_slots);
    put_u32(buf, max_seq_len);
    put_u8(buf, u8::from(has_drafter));
    finish_frame(buf);
}

/// Decode a v2 `Ready` payload. Error statuses may omit trailing capacity metadata.
pub fn decode_ready_payload(payload: &[u8]) -> io::Result<(i32, String, u32, u32, bool)> {
    let mut dec = Decoder::new(payload);
    let status = dec.read_i32()?;
    let _reserved = dec.read_u32()?;
    let msg = dec.read_string_u32()?;
    if status != 0 {
        return Ok((status, msg, 0, 0, false));
    }
    let max_batch_slots = dec.read_u32()?;
    let max_seq_len = dec.read_u32()?;
    let has_drafter = dec.read_u8()? != 0;
    Ok((status, msg, max_batch_slots, max_seq_len, has_drafter))
}

/// Constant-time byte-slice comparison for rendezvous authentication tokens.
#[must_use]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn poll_unsolicited_frame_handles_idle_async_error_and_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut client = TcpStream::connect(addr).expect("connect");
        let (mut server, _) = listener.accept().expect("accept");

        let mut rx = Vec::new();
        assert_eq!(
            poll_unsolicited_frame(&mut client, &mut rx, Duration::from_secs(1)).expect("idle"),
            None
        );

        let mut tx = Vec::new();
        encode_status_frame(&mut tx, OP_ASYNC_ERROR, -5, 0, "boom");
        write_frame(&mut server, &tx).expect("write");

        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        let hdr = loop {
            match poll_unsolicited_frame(&mut client, &mut rx, Duration::from_secs(1))
                .expect("frame")
            {
                Some(hdr) => break hdr,
                None if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                None => panic!("frame did not arrive before deadline"),
            }
        };
        assert_eq!(hdr, (OP_ASYNC_ERROR, 0));
        let (status, _, msg) = decode_status_payload(&rx).expect("decode");
        assert_eq!(status, -5);
        assert_eq!(msg, "boom");

        drop(server);
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        let err = loop {
            match poll_unsolicited_frame(&mut client, &mut rx, Duration::from_secs(1)) {
                Ok(Some(_)) => panic!("unexpected frame before EOF"),
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(None) => panic!("EOF did not arrive before deadline"),
                Err(err) => break err,
            }
        };
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }
}
