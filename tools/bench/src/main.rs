//! Interop checks and benchmarks of `xmss-signer` against other XMSS implementations.
//!
//! ```text
//! xmss-bench interop [--all]
//! xmss-bench bench <impl> <param set> [--sigs N] [--verifies N] [--threads T]
//! xmss-bench list
//! ```
//!
//! `<impl>` is one of
//! * `fast`          xmss-signer, default cache level
//! * `fast-full`     xmss-signer, whole trees cached (c = 0)
//! * `fast-balanced` xmss-signer, c = h'/2
//! * `fast-mt`       xmss-signer, `--threads` threads signing one shared key
//! * `fast-mt-full`  the same with whole trees cached
//! * `pq-xmss`       pq-xmss 0.2 (pure Rust)
//! * `oqs`           oqs-native-xmss 0.16 (Rust port of liboqs, BDS traversal)
//!
//! Each `bench` run prints one JSON line. Run one per process so the peak
//! memory figures belong to a single implementation.

use OQSNativeDomain::{KeyStatePersisting, RandomGenerating, StatefulSigning};
use OQSNativeEntities::{OQSError, SecretBytes};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use xmss_signer::{CacheLevel, Params, SigningKey, Variant, params};

// ---------------------------------------------------------------------------
// Peak heap tracking
// ---------------------------------------------------------------------------

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        CURRENT.fetch_sub(l.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new > l.size() {
                let now = CURRENT.fetch_add(new - l.size(), Ordering::Relaxed) + new - l.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(l.size() - new, Ordering::Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn peak_rss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    // macOS reports bytes, Linux kilobytes.
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as u64
    } else {
        ru.ru_maxrss as u64 * 1024
    }
}

// ---------------------------------------------------------------------------
// Implementations behind one interface
// ---------------------------------------------------------------------------

trait Scheme {
    /// Public key as `OID || root || SEED`.
    fn public_key(&self) -> Vec<u8>;
    fn sign(&mut self, msg: &[u8]) -> Vec<u8>;
    fn verify(&self, msg: &[u8], sig: &[u8]) -> bool;
}

struct Fast {
    sk: SigningKey,
    pk: xmss_signer::VerifyingKey,
}

impl Fast {
    fn new(p: Params, seed: &[u8], cache: CacheLevel) -> Self {
        let (sk, pk) = SigningKey::from_seed_with(p, seed, cache).unwrap();
        Fast { sk, pk }
    }
}

impl Scheme for Fast {
    fn public_key(&self) -> Vec<u8> {
        self.pk.to_bytes()
    }
    fn sign(&mut self, msg: &[u8]) -> Vec<u8> {
        self.sk.sign(msg).unwrap().into_bytes()
    }
    fn verify(&self, msg: &[u8], sig: &[u8]) -> bool {
        self.pk.verify(msg, sig).is_ok()
    }
}

struct Pq {
    set: pq_xmss::ParameterSet,
    kp: pq_xmss::BoxedKeyPair,
}

impl Pq {
    fn new(p: Params, seed: &[u8]) -> Self {
        let set = pq_xmss::ParameterSet::from_name(p.name()).unwrap();
        Pq {
            set,
            kp: pq_xmss::BoxedKeyPair::from_seed(set, seed).unwrap(),
        }
    }

    /// Signs at an arbitrary index by rewriting the index in the compact key
    /// (pq-xmss rebuilds its traversal state from the compact key).
    fn sign_at(p: Params, seed: &[u8], idx: u64, msg: &[u8]) -> Vec<u8> {
        let mut pq = Pq::new(p, seed);
        let mut bytes = pq.kp.signing_key().as_ref().to_vec();
        let ib = p.index_bytes();
        bytes[4..4 + ib].copy_from_slice(&idx.to_be_bytes()[8 - ib..]);
        let mut sk = pq_xmss::BoxedSigningKey::try_from_bytes(pq.set, &bytes).unwrap();
        sk.sign_detached(msg).unwrap().as_ref().to_vec()
    }
}

impl Scheme for Pq {
    fn public_key(&self) -> Vec<u8> {
        self.kp.verifying_key().as_ref().to_vec()
    }
    fn sign(&mut self, msg: &[u8]) -> Vec<u8> {
        self.kp
            .signing_key()
            .sign_detached(msg)
            .unwrap()
            .as_ref()
            .to_vec()
    }
    fn verify(&self, msg: &[u8], sig: &[u8]) -> bool {
        match pq_xmss::BoxedDetachedSignature::try_from_bytes(self.set, sig) {
            Ok(s) => self.kp.verifying_key().verify_detached(&s, msg).is_ok(),
            Err(_) => false,
        }
    }
}

/// Hands out a fixed byte string, in order.
struct FixedRandom(Vec<u8>, usize);
impl RandomGenerating for FixedRandom {
    fn fillRandomBytes(&mut self, bytes: &mut [u8]) {
        bytes.copy_from_slice(&self.0[self.1..self.1 + bytes.len()]);
        self.1 += bytes.len();
    }
}

/// The benchmark keeps keys in memory only.
struct NoPersist;
impl KeyStatePersisting for NoPersist {
    fn persist(&mut self, _: &[u8]) -> Result<(), OQSError> {
        Ok(())
    }
}

struct Oqs {
    scheme: &'static dyn StatefulSigning,
    pk: Vec<u8>,
    sk: SecretBytes,
}

impl Oqs {
    fn find(p: Params) -> Option<&'static dyn StatefulSigning> {
        let list = match p.variant() {
            Variant::Xmss => OQSNativeXMSS::XMSS::schemes,
            Variant::XmssMt => OQSNativeXMSS::XMSSMT::schemes,
        };
        list.iter()
            .copied()
            .find(|s| s.description().name == p.name())
    }

    fn new(p: Params, seed: &[u8]) -> Option<Self> {
        let scheme = Self::find(p)?;
        let kp = scheme
            .generateKeyPair(&mut FixedRandom(seed.to_vec(), 0))
            .unwrap();
        Some(Oqs {
            scheme,
            pk: kp.publicKey,
            sk: kp.secretKey,
        })
    }
}

impl Scheme for Oqs {
    fn public_key(&self) -> Vec<u8> {
        self.pk.clone()
    }
    fn sign(&mut self, msg: &[u8]) -> Vec<u8> {
        self.scheme.sign(msg, &mut self.sk, &mut NoPersist).unwrap()
    }
    fn verify(&self, msg: &[u8], sig: &[u8]) -> bool {
        self.scheme.isValidSignature(sig, msg, &self.pk)
    }
}

// ---------------------------------------------------------------------------
// Interop
// ---------------------------------------------------------------------------

fn kat_seed(p: Params) -> Vec<u8> {
    (0..p.seed_bytes()).map(|i| i as u8).collect()
}

fn kat_msg(idx: u64) -> Vec<u8> {
    format!("XMSS KAT {idx}").into_bytes()
}

fn short(b: &[u8]) -> String {
    use sha2::Digest;
    hex::encode(&sha2::Sha256::digest(b)[..8])
}

fn interop(all: bool) {
    let mut failures = 0;
    for p in params::ALL.iter().chain(params::SP800_208).copied() {
        let hp = p.tree_height();
        if !all && hp > 10 {
            println!("{:<24} skipped (tree height {hp}; pass --all)", p.name());
            continue;
        }
        let seed = kat_seed(p);
        let t = Instant::now();
        let mut fast = Fast::new(p, &seed, CacheLevel::Auto);
        let pk = fast.public_key();
        let mut notes = vec![];
        let mut ok = true;

        // pq-xmss: same public key, same signature bytes at chosen indices.
        let pq = Pq::new(p, &seed);
        ok &= pq.public_key() == pk;
        let max = p.max_signatures();
        let mut indices = vec![0, 1, (0x5a5a_5a5a_5a5a_5a5a & (max - 1)) | 1, max - 2];
        indices.dedup();
        for &idx in &indices {
            let (mine, _) =
                SigningKey::from_seed_at_index(p, &seed, CacheLevel::Auto, idx).unwrap();
            let mut mine = mine;
            let a = mine.sign(&kat_msg(idx)).unwrap().into_bytes();
            let b = Pq::sign_at(p, &seed, idx, &kat_msg(idx));
            if a != b {
                notes.push(format!("pq-xmss sig differs at {idx}"));
                ok = false;
            }
            ok &= pq.verify(&kat_msg(idx), &a) && fast.verify(&kat_msg(idx), &b);
        }
        notes.push(format!("pq-xmss: pk+{} sigs", indices.len()));

        // oqs (BDS state): sequential signatures, across a tree boundary when cheap.
        if let Some(mut oqs) = Oqs::new(p, &seed) {
            ok &= oqs.public_key() == pk;
            let count = if hp <= 5 { (1 << hp) + 3 } else { 3 };
            for i in 0..count {
                let m = kat_msg(i);
                let a = fast.sign(&m);
                let b = oqs.sign(&m);
                if a != b {
                    notes.push(format!("oqs sig differs at {i}"));
                    ok = false;
                }
                ok &= oqs.verify(&m, &a) && fast.verify(&m, &b);
            }
            notes.push(format!("oqs: pk+{count} sigs"));
        } else {
            notes.push("oqs: no such set".into());
        }

        if !ok {
            failures += 1;
        }
        println!(
            "{:<24} {}  pk {}  {}  ({:.1?})",
            p.name(),
            if ok { "OK  " } else { "FAIL" },
            short(&pk),
            notes.join(", "),
            t.elapsed()
        );
    }
    if failures > 0 {
        eprintln!("{failures} parameter sets failed");
        std::process::exit(1);
    }
    println!("all checked parameter sets agree");
}

/// Known answers computed by pq-xmss alone (an independent port of the
/// reference implementation), for `xmss-signer/tests/data/kat.txt`.
///
/// Line format: `<name> <idx> <pk hex> <SHA-256(signature) hex>`; seed bytes
/// are 0, 1, ..., 3n-1 and the message is "XMSS KAT <idx>".
fn kat() {
    use sha2::Digest;
    println!("# Generated by `xmss-bench kat` from pq-xmss 0.2 (independent of xmss-signer).");
    for p in params::ALL
        .iter()
        .chain(params::SP800_208)
        .copied()
        .filter(|p| p.tree_height() <= 10)
    {
        let seed = kat_seed(p);
        let pk = hex::encode(Pq::new(p, &seed).public_key());
        let max = p.max_signatures();
        let mut indices = vec![0, 1, (0x5a5a_5a5a_5a5a_5a5a & (max - 1)) | 1, max - 2];
        indices.dedup();
        for idx in indices {
            let sig = Pq::sign_at(p, &seed, idx, &kat_msg(idx));
            println!(
                "{} {idx} {pk} {}",
                p.name(),
                hex::encode(sha2::Sha256::digest(&sig))
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

fn stats(mut v: Vec<Duration>) -> (f64, f64, f64, f64) {
    v.sort();
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    let mean = v.iter().map(|d| us(*d)).sum::<f64>() / v.len() as f64;
    let pct = |q: f64| us(v[((v.len() as f64 - 1.0) * q).round() as usize]);
    (mean, pct(0.5), pct(0.99), us(*v.last().unwrap()))
}

fn bench(imp: &str, p: Params, sigs: u64, verifies: usize, threads: usize) {
    let seed: Vec<u8> = (0..p.seed_bytes()).map(|i| (i * 31 + 7) as u8).collect();
    let msg = |i: u64| format!("benchmark message {i}").into_bytes();
    let sigs = sigs.min(p.max_signatures() - 1);

    let heap_before = CURRENT.load(Ordering::Relaxed);
    let t = Instant::now();
    let mut scheme: Box<dyn SchemeAny> = match imp {
        "fast" => Box::new(Fast::new(p, &seed, CacheLevel::Auto)),
        "fast-full" => Box::new(Fast::new(p, &seed, CacheLevel::Full)),
        "fast-balanced" => Box::new(Fast::new(p, &seed, CacheLevel::Balanced)),
        "fast-mt" => Box::new(Fast::new(p, &seed, CacheLevel::Auto)),
        "fast-mt-full" => Box::new(Fast::new(p, &seed, CacheLevel::Full)),
        "pq-xmss" => Box::new(Pq::new(p, &seed)),
        "oqs" => match Oqs::new(p, &seed) {
            Some(o) => Box::new(o),
            None => {
                println!("{{\"impl\":\"{imp}\",\"params\":\"{p}\",\"error\":\"unsupported\"}}");
                return;
            }
        },
        _ => panic!("unknown implementation {imp}"),
    };
    let keygen = t.elapsed();
    let heap_after_keygen = CURRENT.load(Ordering::Relaxed) - heap_before;

    let mut lat = Vec::with_capacity(sigs as usize);
    let mut produced: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let keep = verifies.clamp(1, 64);
    let t = Instant::now();
    if imp.starts_with("fast-mt") {
        // One key shared by `threads` threads.
        let any: &dyn std::any::Any = &*scheme;
        let fast = any.downcast_ref::<Fast>().unwrap();
        let next = AtomicUsize::new(0);
        let results: Vec<Vec<(u64, Duration, Vec<u8>)>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        let mut out = Vec::new();
                        while (next.fetch_add(1, Ordering::Relaxed) as u64) < sigs {
                            let m = msg(0);
                            let t = Instant::now();
                            let sig = fast.sk.sign_shared(&m).unwrap();
                            let d = t.elapsed();
                            let idx = sig.index(p);
                            // Keep only the signatures that will be verified.
                            let bytes = if (idx as usize) < keep {
                                sig.into_bytes()
                            } else {
                                Vec::new()
                            };
                            out.push((idx, d, bytes));
                        }
                        out
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (idx, d, sig) in results.into_iter().flatten() {
            lat.push(d);
            if (idx as usize) < keep {
                produced.push((msg(0), sig));
            }
        }
    } else {
        for i in 0..sigs {
            let m = msg(i);
            let t = Instant::now();
            let sig = scheme.sign(&m);
            lat.push(t.elapsed());
            if (i as usize) < keep {
                produced.push((m, sig));
            }
        }
    }
    let sign_wall = t.elapsed();
    let (s_mean, s_p50, s_p99, s_max) = stats(lat);

    let mut vlat = Vec::with_capacity(verifies);
    for i in 0..verifies {
        let (m, sig) = &produced[i % produced.len()];
        let t = Instant::now();
        let ok = scheme.verify(m, sig);
        vlat.push(t.elapsed());
        assert!(ok, "{imp} failed to verify its own signature");
    }
    let (v_mean, v_p50, _, _) = if verifies > 0 {
        stats(vlat)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let heap_peak = PEAK.load(Ordering::Relaxed);
    let heap_end = CURRENT.load(Ordering::Relaxed);
    drop(produced);
    drop(scheme);

    println!(
        "{{\"impl\":\"{imp}\",\"params\":\"{p}\",\"threads\":{threads},\"keygen_s\":{:.4},\
         \"sigs\":{sigs},\"sign_mean_us\":{s_mean:.1},\"sign_p50_us\":{s_p50:.1},\"sign_p99_us\":{s_p99:.1},\
         \"sign_max_us\":{s_max:.1},\"sign_throughput_per_s\":{:.1},\"verifies\":{verifies},\
         \"verify_mean_us\":{v_mean:.1},\"verify_p50_us\":{v_p50:.1},\"key_heap_bytes\":{heap_after_keygen},\
         \"heap_end_bytes\":{heap_end},\"peak_heap_bytes\":{heap_peak},\"peak_rss_bytes\":{}}}",
        keygen.as_secs_f64(),
        sigs as f64 / sign_wall.as_secs_f64(),
        peak_rss_bytes()
    );
}

/// Lets `fast-mt` reach the concrete type behind `Box<dyn Scheme>`.
trait SchemeAny: Scheme + std::any::Any {}
impl<T: Scheme + std::any::Any> SchemeAny for T {}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, default: u64| -> u64 {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].parse().expect("number"))
            .unwrap_or(default)
    };
    match args.first().map(String::as_str) {
        Some("interop") => interop(args.iter().any(|a| a == "--all")),
        Some("bench") => {
            let imp = &args[1];
            let p = Params::from_name(&args[2]).expect("unknown parameter set");
            let threads = flag("--threads", 1) as usize;
            bench(
                imp,
                p,
                flag("--sigs", 1000),
                flag("--verifies", 1000) as usize,
                threads,
            );
        }
        Some("kat") => kat(),
        Some("list") => {
            for p in params::ALL.iter().chain(params::SP800_208) {
                println!("{}", p.name());
            }
        }
        _ => {
            eprintln!(
                "usage: xmss-bench interop [--all] | bench <impl> <params> [--sigs N] [--verifies N] [--threads T] | list"
            );
            std::process::exit(2);
        }
    }
}
