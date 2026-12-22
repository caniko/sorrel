use std::borrow::Cow;

/// Python's json.dumps (used by HDMF-Zarr) permits non-finite numbers. Use
/// Zarr's string spelling, never a numeric substitute: clock and scale checks
/// must still reject non-finite values. Leave quoted text and raw integers alone.
pub(super) fn normalize(bytes: &[u8]) -> Cow<'_, [u8]> {
    let mut out = Vec::new();
    let (mut copied, mut i) = (0, 0);
    let mut quoted = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quoted => i += 1,
            b'"' => quoted = !quoted,
            b'N' | b'I' | b'-' if !quoted => {
                let tail = &bytes[i..];
                let token: &[u8] = match bytes[i] {
                    b'N' => b"NaN",
                    b'I' => b"Infinity",
                    _ => b"-Infinity",
                };
                if let Some(rest) = tail.strip_prefix(token) {
                    // Do not turn unquoted object keys into valid JSON.
                    if rest.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b':') {
                        out.extend_from_slice(&bytes[copied..i]);
                        out.push(b'"');
                        out.extend_from_slice(token);
                        out.push(b'"');
                        copied = i + token.len();
                        i = copied;
                        continue;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    if copied == 0 {
        Cow::Borrowed(bytes)
    } else {
        out.extend_from_slice(&bytes[copied..]);
        Cow::Owned(out)
    }
}
