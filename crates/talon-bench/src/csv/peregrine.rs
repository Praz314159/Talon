//! CSV benchmark for `Peregrine + Kestrel` (`csv-peregrine-32k`, `peregrine_32k.csv` schema)
//! using distinct honest `fn-dsa 0.3.0` signatures and strict wire-to-wire timer boundaries.

use std::time::Instant;

use fn_dsa::{
    CryptoRng, DomainContext, FN_DSA_LOGN_512, HASH_ID_RAW, KeyPairGenerator, KeyPairGenerator512,
    RngCore, SigningKey, SigningKey512, VerifyingKey, VerifyingKey512, sign_key_size,
    signature_size, vrfy_key_size,
};
use peregrine::{
    EpochProof, FALCON_N, FALCON_Q, FalconSignatureI16, Peregrine, StreamingProof, StreamingTargets,
};
use rayon::prelude::*;
use talon_math::config::ProverConfig;
use talon_math::field::ext_field::mod_inv_const;
use talon_math::ring::ntt::NttPlan;
use talon_math::transcript::Shake256;

use super::common::{
    CliArgs, active_prover_config, bench_seed, median, parse_tails, peak_rss_mb, run_strict_1t,
    shake256_hex16,
};

const PK_BYTES: usize = 897;
const SIG_BYTES: usize = 666;
const SALT_BYTES: usize = 40;
const HASH_TO_POINT_ACCEPT_BOUND: u16 = 61_445;

#[inline]
fn center_mod_q(v: i64) -> i16 {
    let m = v.rem_euclid(FALCON_Q);
    (if m > 6144 { m - FALCON_Q } else { m }) as i16
}

struct ShakeRng {
    xof: Shake256,
}

impl ShakeRng {
    fn new(seed: u64, idx: u64) -> Self {
        let mut xof = Shake256::new();
        xof.absorb(b"peregrine-bench/honest-fndsa512-v1");
        xof.absorb(&seed.to_le_bytes());
        xof.absorb(&idx.to_le_bytes());
        Self { xof }
    }
}

impl RngCore for ShakeRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.xof.squeeze(&mut b);
        u32::from_le_bytes(b)
    }
    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.xof.squeeze(&mut b);
        u64::from_le_bytes(b)
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.xof.squeeze(dest);
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), fn_dsa::RngError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for ShakeRng {}

/// Parse canonical 897-byte FN-DSA-512 public key into centered coefficients in `[-6144, 6144]`.
fn parse_fndsa512_pk(raw: &[u8; PK_BYTES]) -> [i16; FALCON_N] {
    assert_eq!(raw[0], 0x09, "invalid FN-DSA-512 pk header");
    let payload = &raw[1..];
    let mut out = [0i16; FALCON_N];
    for blk in 0..(FALCON_N / 4) {
        let base = blk * 7;
        let mut word = 0u64;
        for &b in &payload[base..base + 7] {
            word = (word << 8) | (b as u64);
        }
        let coeffs = [
            ((word >> 42) & 0x3FFF) as u16,
            ((word >> 28) & 0x3FFF) as u16,
            ((word >> 14) & 0x3FFF) as u16,
            (word & 0x3FFF) as u16,
        ];
        for (k, c) in coeffs.into_iter().enumerate() {
            assert!(c < FALCON_Q as u16, "non-canonical pk coeff");
            out[blk * 4 + k] = if c > 6144 {
                (c as i16) - (FALCON_Q as i16)
            } else {
                c as i16
            };
        }
    }
    out
}

/// Parse canonical 666-byte FN-DSA-512 padded signature into `(salt, s2)`.
fn parse_fndsa512_sig(raw: &[u8; SIG_BYTES]) -> ([u8; SALT_BYTES], [i16; FALCON_N]) {
    assert_eq!(raw[0], 0x39, "invalid FN-DSA-512 sig header");
    let mut salt = [0u8; SALT_BYTES];
    salt.copy_from_slice(&raw[1..1 + SALT_BYTES]);
    let body = &raw[1 + SALT_BYTES..];
    let mut bit_pos = 0usize;
    let next_bit = |bp: &mut usize| -> u8 {
        let b = (body[*bp >> 3] >> (7 - (*bp & 7))) & 1;
        *bp += 1;
        b
    };
    let mut s2 = [0i16; FALCON_N];
    for coeff in &mut s2 {
        let sign = next_bit(&mut bit_pos);
        let mut low = 0u16;
        for _ in 0..7 {
            low = (low << 1) | (next_bit(&mut bit_pos) as u16);
        }
        let mut high = 0u16;
        while next_bit(&mut bit_pos) == 0 {
            high += 1;
        }
        let mag = ((high << 7) | low) as i16;
        *coeff = if sign == 1 { -mag } else { mag };
    }
    (salt, s2)
}

/// Canonical FN-DSA-512 v1.2 `SHAKE256` `HashToPoint(salt || SHAKE256(pk_raw) || 0x0000 || msg)`.
fn hash_to_point_fndsa512(
    pk_raw: &[u8; PK_BYTES],
    salt: &[u8; SALT_BYTES],
    message: &[u8],
) -> [i16; FALCON_N] {
    let mut hpk = [0u8; 64];
    let mut hk = Shake256::new();
    hk.absorb(pk_raw);
    hk.squeeze(&mut hpk);

    let mut xof = Shake256::new();
    xof.absorb(salt);
    xof.absorb(&hpk);
    xof.absorb(&[0x00, 0x00]);
    xof.absorb(message);

    let mut out = [0i16; FALCON_N];
    let mut idx = 0usize;
    let mut buf = [0u8; 1360];
    while idx < FALCON_N {
        xof.squeeze(&mut buf);
        for &[hi, lo] in buf.as_chunks::<2>().0 {
            let v = u16::from_be_bytes([hi, lo]);
            if v < HASH_TO_POINT_ACCEPT_BOUND {
                let r = v % (FALCON_Q as u16);
                out[idx] = if r > 6144 {
                    (r as i16) - (FALCON_Q as i16)
                } else {
                    r as i16
                };
                idx += 1;
                if idx == FALCON_N {
                    break;
                }
            }
        }
    }
    out
}

/// Recover centered `s1 = (c - h * s2) mod (12289, X^512 + 1)` via `NttPlan(12289, 512)`.
fn recover_s1(
    ntt: &NttPlan,
    pk_h: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    s2: &[i16; FALCON_N],
) -> FalconSignatureI16 {
    let mut h_ntt: [i32; FALCON_N] = std::array::from_fn(|j| pk_h[j] as i32);
    let mut s2_ntt: [i32; FALCON_N] = std::array::from_fn(|j| s2[j] as i32);
    ntt.forward(&mut h_ntt);
    ntt.forward(&mut s2_ntt);
    let mut prod = [0i32; FALCON_N];
    for j in 0..FALCON_N {
        let hv = (h_ntt[j] as i64).rem_euclid(FALCON_Q);
        let sv = (s2_ntt[j] as i64).rem_euclid(FALCON_Q);
        prod[j] = ((hv * sv) % FALCON_Q) as i32;
    }
    ntt.inverse(&mut prod);
    let s1: [i16; FALCON_N] =
        std::array::from_fn(|j| center_mod_q((target_c[j] as i64) - (prod[j] as i64)));
    FalconSignatureI16 { s1, s2: *s2 }
}

struct HonestRecord {
    pk_h: [i16; FALCON_N],
    target_c: [i16; FALCON_N],
    sig: FalconSignatureI16,
}

fn generate_honest_corpus(seed: u64, n: usize, ntt: &NttPlan) -> Vec<HonestRecord> {
    (0..n)
        .into_par_iter()
        .map(|idx| {
            let mut rng = ShakeRng::new(seed, idx as u64);
            let mut sk_bytes = vec![0u8; sign_key_size(FN_DSA_LOGN_512)];
            let mut pk_bytes = vec![0u8; vrfy_key_size(FN_DSA_LOGN_512)];
            KeyPairGenerator512::default().keygen(
                FN_DSA_LOGN_512,
                &mut rng,
                &mut sk_bytes,
                &mut pk_bytes,
            );
            let mut signer = SigningKey512::decode(&sk_bytes).expect("fn-dsa sk decode");
            let msg = format!("Peregrine FN-DSA-512 record {idx}").into_bytes();
            let mut sig_bytes = vec![0u8; signature_size(FN_DSA_LOGN_512)];
            signer.sign(
                &mut rng,
                &DomainContext(b""),
                &HASH_ID_RAW,
                &msg,
                &mut sig_bytes,
            );
            let vk = VerifyingKey512::decode(&pk_bytes).expect("fn-dsa pk decode");
            assert!(
                vk.verify(&sig_bytes, &DomainContext(b""), &HASH_ID_RAW, &msg),
                "fn-dsa reference verify failed at {idx}"
            );
            let pk_raw: [u8; PK_BYTES] = pk_bytes.try_into().expect("897B pk");
            let sig_raw: [u8; SIG_BYTES] = sig_bytes.try_into().expect("666B sig");
            let pk_h = parse_fndsa512_pk(&pk_raw);
            let (salt, s2) = parse_fndsa512_sig(&sig_raw);
            let target_c = hash_to_point_fndsa512(&pk_raw, &salt, &msg);
            let sig = recover_s1(ntt, &pk_h, &target_c, &s2);
            HonestRecord {
                pk_h,
                target_c,
                sig,
            }
        })
        .collect()
}

/// Derive valid common-target `(pk_h, sig)` pairs from honest `fn-dsa 0.3.0` `(s1, s2)` pairs.
fn derive_common_target_records(
    honest: &[HonestRecord],
    target_c: &[i16; FALCON_N],
    ntt: &NttPlan,
) -> (Vec<[i16; FALCON_N]>, Vec<Option<FalconSignatureI16>>) {
    let mut c_hat: [i32; FALCON_N] = std::array::from_fn(|j| target_c[j] as i32);
    ntt.forward(&mut c_hat);
    let pairs: Vec<([i16; FALCON_N], Option<FalconSignatureI16>)> = honest
        .par_iter()
        .map(|rec| {
            let mut sig = rec.sig.clone();
            let mut s2_hat: [i32; FALCON_N] = std::array::from_fn(|j| sig.s2[j] as i32);
            ntt.forward(&mut s2_hat);
            while s2_hat.iter().any(|&v| (v as i64).rem_euclid(FALCON_Q) == 0) {
                sig.s2[0] = if sig.s2[0] < 100 {
                    sig.s2[0] + 1
                } else {
                    sig.s2[0] - 1
                };
                s2_hat = std::array::from_fn(|j| sig.s2[j] as i32);
                ntt.forward(&mut s2_hat);
            }
            let mut s1_hat: [i32; FALCON_N] = std::array::from_fn(|j| sig.s1[j] as i32);
            ntt.forward(&mut s1_hat);
            let mut h_hat = [0i32; FALCON_N];
            for j in 0..FALCON_N {
                let s2v = (s2_hat[j] as i64).rem_euclid(FALCON_Q) as u64;
                let num = ((c_hat[j] as i64) - (s1_hat[j] as i64)).rem_euclid(FALCON_Q);
                let inv = mod_inv_const(s2v, FALCON_Q as u64) as i64;
                h_hat[j] = ((num * inv) % FALCON_Q) as i32;
            }
            ntt.inverse(&mut h_hat);
            let pk_h: [i16; FALCON_N] = std::array::from_fn(|j| center_mod_q(h_hat[j] as i64));
            (pk_h, Some(sig))
        })
        .collect();
    pairs.into_iter().unzip()
}

fn bench_streaming_mode(
    agg: &Peregrine,
    sys_label: &str,
    model_label: &str,
    pks: &[[i16; FALCON_N]],
    targets: StreamingTargets<'_>,
    sigs: &[Option<FalconSignatureI16>],
    active: &[bool],
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = pks.len();
    for _ in 0..warmup {
        let (pf, _) = agg
            .aggregate_streaming_i16_compact(pks, targets, active, sigs, cfg)
            .expect("peregrine-kestrel warmup");
        let _ = pf.to_bytes();
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (pf, _) = agg
            .aggregate_streaming_i16_compact(pks, targets, active, sigs, cfg)
            .expect("peregrine-kestrel prove");
        let b = pf.to_bytes();
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        let dec_w = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
            .expect("kestrel stream decode (1t)");
        agg.verify_streaming_i16(pks, targets, active, &dec_w, &cfg_1t)
            .expect("kestrel stream 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            let dec = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
                .expect("kestrel stream decode");
            agg.verify_streaming_i16(pks, targets, active, &dec, &cfg_1t)
                .expect("kestrel stream 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    let dec_mw = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
        .expect("kestrel stream decode (MT)");
    agg.verify_streaming_i16(pks, targets, active, &dec_mw, cfg)
        .expect("kestrel stream MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        let dec = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
            .expect("kestrel stream decode (MT)");
        agg.verify_streaming_i16(pks, targets, active, &dec, cfg)
            .expect("kestrel stream MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},{model_label},{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

fn bench_epoch_mode(
    agg: &Peregrine,
    sys_label: &str,
    pks: &[[i16; FALCON_N]],
    target: &[i16; FALCON_N],
    sigs: &[Option<FalconSignatureI16>],
    active: &[bool],
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = pks.len();
    let reg = agg.build_epoch_registry_i16(pks, cfg);
    let vk = Peregrine::epoch_verifier_key(&reg);
    for _ in 0..warmup {
        let (pf, _) = agg
            .aggregate_epoch_i16(&reg, target, active, sigs, cfg)
            .expect("kestrel epoch warmup");
        let _ = pf.to_bytes();
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (pf, _) = agg
            .aggregate_epoch_i16(&reg, target, active, sigs, cfg)
            .expect("kestrel epoch prove");
        let b = pf.to_bytes();
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        let dec_w = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
            .expect("kestrel epoch decode (1t)");
        agg.verify_epoch_i16(&vk, target, active, &dec_w, &cfg_1t)
            .expect("kestrel epoch 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            let dec = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
                .expect("kestrel epoch decode");
            agg.verify_epoch_i16(&vk, target, active, &dec, &cfg_1t)
                .expect("kestrel epoch 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    let dec_mw =
        EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch).expect("kestrel epoch decode (MT)");
    agg.verify_epoch_i16(&vk, target, active, &dec_mw, cfg)
        .expect("kestrel epoch MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        let dec = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
            .expect("kestrel epoch decode (MT)");
        agg.verify_epoch_i16(&vk, target, active, &dec, cfg)
            .expect("kestrel epoch MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},Epoch-Registry,{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

/// Tier 3A parity (`csv-peregrine-32k`): `Peregrine + Kestrel` on honest `fn-dsa 0.3.0`.
pub fn cmd_peregrine_32k(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!(
            "n_sigs,system,verifier_model,prove_16t_s,ver_16t_ms,ver_1t_ms,proof_bytes,prove_rss_mb,proof_shake256_16"
        );
    }
    let n_sigs = args.get_usize("n-sigs", 32_768);
    let reps = args.get_usize("reps", 3).max(1);
    let ver_reps = args.get_usize("ver-reps", 5).max(1);
    let warmup = args.get_usize("warmup", 1);
    let corpus_opt = args.get_usize("corpus-size", 0);
    let tails = parse_tails(args);
    let cfg = active_prover_config();

    let base_n = if corpus_opt == 0 {
        n_sigs
    } else {
        corpus_opt.min(n_sigs).max(1)
    };
    if base_n < n_sigs {
        eprintln!(
            "# note(csv-peregrine-32k): --corpus-size {base_n} < N={n_sigs} (cycling honest records; pass --corpus-size 0 for full distinct honest corpus)"
        );
    }
    let ntt = NttPlan::new(FALCON_Q as u32, FALCON_N);
    let honest = generate_honest_corpus(2_026_001, base_n, &ntt);
    let target_common = honest[0].target_c;
    let (base_pks_c, base_sigs_c) = derive_common_target_records(&honest, &target_common, &ntt);

    let pks_per_rec: Vec<[i16; FALCON_N]> = (0..n_sigs).map(|i| honest[i % base_n].pk_h).collect();
    let targets_per_rec: Vec<[i16; FALCON_N]> =
        (0..n_sigs).map(|i| honest[i % base_n].target_c).collect();
    let sigs_per_rec: Vec<Option<FalconSignatureI16>> = (0..n_sigs)
        .map(|i| Some(honest[i % base_n].sig.clone()))
        .collect();
    let pks_common: Vec<[i16; FALCON_N]> = (0..n_sigs).map(|i| base_pks_c[i % base_n]).collect();
    let sigs_common: Vec<Option<FalconSignatureI16>> = (0..n_sigs)
        .map(|i| base_sigs_c[i % base_n].clone())
        .collect();
    let all_active = vec![true; n_sigs];

    let seed = bench_seed(0xF1);
    for &(t_lbl, tail) in &tails {
        let sys_label = format!("Peregrine+Kestrel({t_lbl})");
        let agg = Peregrine::setup_128bit_pq(&seed, n_sigs, tail);
        bench_streaming_mode(
            &agg,
            &sys_label,
            "Streaming-PK-Common",
            &pks_common,
            StreamingTargets::Common(&target_common),
            &sigs_common,
            &all_active,
            &cfg,
            reps,
            ver_reps,
            warmup,
        );
        bench_streaming_mode(
            &agg,
            &sys_label,
            "Streaming-PK-PerRecord",
            &pks_per_rec,
            StreamingTargets::PerRecord(&targets_per_rec),
            &sigs_per_rec,
            &all_active,
            &cfg,
            reps,
            ver_reps,
            warmup,
        );
        if agg.pcs_epoch.stages.is_empty() {
            eprintln!(
                "# note(csv-peregrine-32k): skipping Epoch-Registry for {sys_label} at N={n_sigs} (requires N >= 256 for >= 1 outer Kestrel stage)"
            );
        } else {
            bench_epoch_mode(
                &agg,
                &sys_label,
                &pks_common,
                &target_common,
                &sigs_common,
                &all_active,
                &cfg,
                reps,
                ver_reps,
                warmup,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine::{FalconRecord, FalconSignature};

    #[test]
    fn honest_fndsa512_corpus_and_common_target_verify_natively() {
        let ntt = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let corpus = generate_honest_corpus(2_026_001, 4, &ntt);
        for (i, rec) in corpus.iter().enumerate() {
            let f_rec = FalconRecord {
                pk_h: std::array::from_fn(|j| rec.pk_h[j] as i64),
                target_c: std::array::from_fn(|j| rec.target_c[j] as i64),
            };
            let f_sig = FalconSignature {
                s1: std::array::from_fn(|j| rec.sig.s1[j] as i64),
                s2: std::array::from_fn(|j| rec.sig.s2[j] as i64),
            };
            assert!(
                f_sig.verify_native(&f_rec, &ntt),
                "per-record honest FN-DSA-512 verification failed at {i}"
            );
        }

        let target_c = corpus[0].target_c;
        let (pks_c, sigs_c) = derive_common_target_records(&corpus, &target_c, &ntt);
        for i in 0..corpus.len() {
            let sig_i16 = sigs_c[i].as_ref().expect("present common-target sig");
            let f_rec = FalconRecord {
                pk_h: std::array::from_fn(|j| pks_c[i][j] as i64),
                target_c: std::array::from_fn(|j| target_c[j] as i64),
            };
            let f_sig = FalconSignature {
                s1: std::array::from_fn(|j| sig_i16.s1[j] as i64),
                s2: std::array::from_fn(|j| sig_i16.s2[j] as i64),
            };
            assert!(
                f_sig.verify_native(&f_rec, &ntt),
                "common-target honest FN-DSA-512 verification failed at {i}"
            );
        }
    }
}
