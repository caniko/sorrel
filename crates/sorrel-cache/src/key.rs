use std::fmt;

/// A typed cache key for one kind of derived artifact.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CacheKey {
    /// Artifact class, e.g. `"amplitudes"` or `"pc_subspace"`.
    pub kind: &'static str,
    /// Bump when the artifact shape or computation changes observably.
    pub algo_version: u32,
    /// BLAKE3 digest over input identity, parameters, algorithm version, and
    /// journal head.
    pub fingerprint: Fingerprint,
}

impl CacheKey {
    /// Builds a key from an already-finished fingerprint.
    ///
    /// Callers should include `algo_version` in the [`FingerprintBuilder`] via
    /// [`FingerprintBuilder::add_algo_version`]. The field is repeated here so
    /// logs and future index tooling can inspect keys without parsing digest
    /// inputs.
    pub const fn new(kind: &'static str, algo_version: u32, fingerprint: Fingerprint) -> Self {
        Self {
            kind,
            algo_version,
            fingerprint,
        }
    }
}

/// A 32-byte BLAKE3 fingerprint.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub struct Fingerprint([u8; 32]);

impl Fingerprint {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for byte in self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    pub fn builder() -> FingerprintBuilder {
        FingerprintBuilder::new()
    }
}

impl fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Fingerprint").field(&self.hex()).finish()
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.hex())
    }
}

/// Domain-separated BLAKE3 fingerprint builder.
#[derive(Clone)]
pub struct FingerprintBuilder {
    hasher: blake3::Hasher,
}

impl FingerprintBuilder {
    pub fn new() -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sorrel-cache-fingerprint-v2");
        Self { hasher }
    }

    pub fn add_provider_identity(mut self, bytes: &[u8]) -> Self {
        self.add_segment(0, b"provider_identity", bytes);
        self
    }

    pub fn add_algo_version(mut self, version: u32) -> Self {
        self.add_segment(0, b"algo_version", &version.to_le_bytes());
        self
    }

    pub fn add_journal_head(mut self, head: u64) -> Self {
        self.add_segment(0, b"journal_head", &head.to_le_bytes());
        self
    }

    pub fn add_params<T: bytemuck::NoUninit>(mut self, params: &T) -> Self {
        self.add_segment(
            1,
            std::any::type_name::<T>().as_bytes(),
            bytemuck::bytes_of(params),
        );
        self
    }

    pub fn add_param_bytes(mut self, label: &'static str, bytes: &[u8]) -> Self {
        self.add_segment(2, label.as_bytes(), bytes);
        self
    }

    pub fn finish(self) -> Fingerprint {
        Fingerprint(*self.hasher.finalize().as_bytes())
    }

    fn add_segment(&mut self, domain: u8, label: &[u8], bytes: &[u8]) {
        // A caller-supplied label must not impersonate a built-in or typed field.
        self.hasher.update(&[domain]);
        self.hasher.update(&(label.len() as u32).to_le_bytes());
        self.hasher.update(label);
        self.hasher.update(&(bytes.len() as u64).to_le_bytes());
        self.hasher.update(bytes);
    }
}

impl Default for FingerprintBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_parameters_cannot_impersonate_other_fields() {
        let named = |label, bytes: &[u8]| {
            Fingerprint::builder()
                .add_param_bytes(label, bytes)
                .finish()
        };
        assert_ne!(
            named("provider_identity", b"recording"),
            Fingerprint::builder()
                .add_provider_identity(b"recording")
                .finish()
        );
        assert_ne!(
            named("algo_version", &1u32.to_le_bytes()),
            Fingerprint::builder().add_algo_version(1).finish()
        );
        assert_ne!(
            named("journal_head", &42u64.to_le_bytes()),
            Fingerprint::builder().add_journal_head(42).finish()
        );
        assert_ne!(
            named(std::any::type_name::<u8>(), &[42]),
            Fingerprint::builder().add_params(&42u8).finish()
        );
    }

    #[test]
    fn fingerprint_frames_parameter_labels_and_adjacent_values() {
        let builder = Fingerprint::builder();
        assert_ne!(
            builder.clone().add_param_bytes("ab", b"c").finish(),
            builder.clone().add_param_bytes("a", b"bc").finish()
        );
        let pair = |left: &[u8], right: &[u8]| {
            builder
                .clone()
                .add_param_bytes("left", left)
                .add_param_bytes("right", right)
                .finish()
        };
        assert_ne!(pair(b"ab", b"c"), pair(b"a", b"bc"));
        assert_ne!(
            pair(b"abc", b""),
            builder.add_param_bytes("left", b"abc").finish()
        );
    }
}
