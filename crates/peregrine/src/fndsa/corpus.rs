//! Honest FN-DSA-512 (`fn-dsa 0.3.0`) corpus container and deterministic fixture generator.

use super::codec::{FndsaPublicKeyBytes, FndsaSaltMode, FndsaSignatureBytes};

/// Complete honest FN-DSA-512 benchmark/test corpus (distinct keypairs, distinct messages, real
/// `fn-dsa 0.3.0` signing in raw empty-context mode).
#[derive(Clone, Debug)]
pub struct FndsaCorpus {
    pub pks: Vec<FndsaPublicKeyBytes>,
    pub messages: Vec<Vec<u8>>,
    pub sigs: Vec<FndsaSignatureBytes>,
    pub salt_mode: FndsaSaltMode,
}

#[cfg(any(test, feature = "fndsa-corpus"))]
mod corpus_gen {
    use fn_dsa::{
        CryptoRng, DomainContext, HASH_ID_RAW, KeyPairGenerator, KeyPairGenerator512, RngCore,
        SigningKey, SigningKey512, sign_key_size, signature_size, vrfy_key_size,
    };
    use talon_math::config::{num_threads, par_scope};
    use talon_math::transcript::Shake256;

    use super::*;
    use crate::FALCON_N;
    use crate::fndsa::{FNDSA_PK_BYTES, FNDSA_SALT_BYTES, FNDSA_SIG_BYTES};

    struct FixtureRng {
        xof: Shake256,
        supplied_salt: Option<[u8; FNDSA_SALT_BYTES]>,
    }

    impl FixtureRng {
        fn new(seed: u64, record_index: u64) -> Self {
            let mut xof = Shake256::new();
            xof.absorb(b"aerie-orthus/honest-fixture-rng/v1");
            xof.absorb(&seed.to_le_bytes());
            xof.absorb(&record_index.to_le_bytes());
            Self {
                xof,
                supplied_salt: None,
            }
        }
    }

    impl RngCore for FixtureRng {
        fn next_u32(&mut self) -> u32 {
            self.xof.squeeze_u32()
        }

        fn next_u64(&mut self) -> u64 {
            self.xof.squeeze_u64()
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            if let (Some(salt), FNDSA_SALT_BYTES) = (self.supplied_salt, dest.len()) {
                dest.copy_from_slice(&salt);
            } else {
                self.xof.squeeze(dest);
            }
        }

        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), fn_dsa::RngError> {
            self.fill_bytes(dest);
            Ok(())
        }
    }

    impl CryptoRng for FixtureRng {}

    fn common_fixture_salt(seed: u64) -> [u8; FNDSA_SALT_BYTES] {
        let mut sh = Shake256::new();
        sh.absorb(b"aerie-orthus/honest-common-salt/v1");
        sh.absorb(&seed.to_le_bytes());
        sh.absorb(&(FALCON_N as u32).to_le_bytes());
        let mut salt = [0u8; FNDSA_SALT_BYTES];
        sh.squeeze(&mut salt);
        salt
    }

    /// Generate `n_sigs` real, distinct `fn-dsa 0.3.0` Falcon-512 keypairs, messages, and padded
    /// signatures in parallel using Aerie's exact seed/domain framing.
    pub fn generate_honest_fndsa512_corpus(
        n_sigs: usize,
        seed: u64,
        salt_mode: FndsaSaltMode,
    ) -> FndsaCorpus {
        let supplied_salt = match salt_mode {
            FndsaSaltMode::Common => Some(common_fixture_salt(seed)),
            FndsaSaltMode::PerRecord => None,
        };
        let mut records: Vec<(FndsaPublicKeyBytes, Vec<u8>, FndsaSignatureBytes)> = (0..n_sigs)
            .map(|_| {
                (
                    FndsaPublicKeyBytes([0u8; FNDSA_PK_BYTES]),
                    Vec::new(),
                    FndsaSignatureBytes([0u8; FNDSA_SIG_BYTES]),
                )
            })
            .collect();

        let nt = num_threads().min(n_sigs).max(1);
        let ch = n_sigs.div_ceil(nt);
        par_scope(|scope| {
            for (tid, slot_ch) in records.chunks_mut(ch).enumerate() {
                let start = tid * ch;
                scope.spawn(move || {
                    let mut sk = vec![0u8; sign_key_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut vk = vec![0u8; vrfy_key_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut sig = vec![0u8; signature_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut kgen = KeyPairGenerator512::default();
                    for (loc, slot) in slot_ch.iter_mut().enumerate() {
                        let idx = start + loc;
                        let mut rng = FixtureRng::new(seed, idx as u64);
                        kgen.keygen(fn_dsa::FN_DSA_LOGN_512, &mut rng, &mut sk, &mut vk);
                        let mut signer =
                            SigningKey512::decode(&sk).expect("fn-dsa SigningKey512 decode failed");
                        rng.supplied_salt = supplied_salt;
                        let msg = format!("Aerie-Orthus honest fixture record {idx}").into_bytes();
                        signer.sign(&mut rng, &DomainContext(b""), &HASH_ID_RAW, &msg, &mut sig);
                        let pk = FndsaPublicKeyBytes::parse(&vk)
                            .expect("generated fn-dsa PK failed canonical parse");
                        let sg = FndsaSignatureBytes::parse(&sig)
                            .expect("generated fn-dsa sig failed canonical parse");
                        *slot = (pk, msg, sg);
                    }
                });
            }
        });

        let mut pks = Vec::with_capacity(n_sigs);
        let mut messages = Vec::with_capacity(n_sigs);
        let mut sigs = Vec::with_capacity(n_sigs);
        for (pk, msg, sg) in records {
            pks.push(pk);
            messages.push(msg);
            sigs.push(sg);
        }
        FndsaCorpus {
            pks,
            messages,
            sigs,
            salt_mode,
        }
    }
}

#[cfg(any(test, feature = "fndsa-corpus"))]
pub use corpus_gen::generate_honest_fndsa512_corpus;
