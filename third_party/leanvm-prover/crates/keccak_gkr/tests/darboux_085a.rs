#![cfg(feature = "every")]

use experimental_keccak_gkr::darboux::self_test_internals;
use experimental_keccak_gkr::tree::{self, Tree};
use experimental_keccak_gkr::witness::{Shape, Witness};
use experimental_keccak_gkr::OutputClaim;
use primitives::field::{F64, F128};
use primitives::transcript::ProverState;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn f128(&mut self) -> F128 {
        F128::new(self.next_u64(), self.next_u64())
    }
}

/// Deterministic 24-layer `D = 24, S = 1` RMFE Tree GKR proof (`k = 13`: exercises `step == 0`
/// fallback + ALL `23` dense layers `step = 1..23`).
fn run_tree_gkr_snapshot() -> (Vec<u8>, usize, Vec<F128>) {
    fs6::set_v6(true);
    let oracle: &'static fs6::oracle::Local = Box::leak(Box::new(fs6::oracle::Local::keyed(&[0x5Au8; 32])));
    let log_blocks = 12usize; // kappa = 13 -> 2^13 = 8,192 instances, 24 full layers
    let mut rng = Rng::new(0x085A_78EE_1234);
    let blocks: Vec<[u64; 4]> = (0..(1usize << log_blocks))
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let tr = Tree::new(blocks);
    let (witness, mut stack) = tr.witness();
    let half = 1usize << log_blocks;
    for h in 16..32 {
        for r in 0..half {
            stack[h * half + r] = F64(rng.next_u64());
        }
    }
    let hdr = vec![0x22u8; 824];
    let mut ps = ProverState::v6(fs6::Transcript::start(oracle, &hdr));
    let op = tree::prove_tree_live(&mut ps, &tr, &witness, &stack, 32);
    let (body, trace) = ps.into_v6();
    let mut vals = Vec::new();
    vals.extend_from_slice(&op.d[0]);
    vals.extend_from_slice(&op.d[1]);
    vals.extend_from_slice(&op.rho);
    vals.extend_from_slice(&op.inputs.point);
    vals.extend_from_slice(&op.inputs.slices);
    (body, trace.len(), vals)
}

/// Deterministic multi-segment `S = 4, D = 6` RMFE GKR proof with partial live instances (`live < m`)
/// and uniform zero blocks, exercising padding rows + `zero_blocks` + multi-segment `a4` recovery!
fn run_multiseg_gkr_snapshot() -> (Vec<u8>, usize, Vec<F128>) {
    fs6::set_v6(true);
    let oracle: &'static fs6::oracle::Local = Box::leak(Box::new(fs6::oracle::Local::keyed(&[0xA5u8; 32])));
    let mut rng = Rng::new(0x085A_5E65_9999);
    // Shape: 6 layers, 4 segments (24/6), 512 instances (`n_log = 9`, `y_vars = 9 + 2 = 11`),
    // with 310 live instances (partial live + padding) and first 64 all-zero (`zero_blocks != 0`).
    let shape = Shape::new(512, 6);
    let mut inputs = vec![[0u64; 25]; 310];
    for s in inputs.iter_mut().skip(64) {
        for lane in s.iter_mut() {
            *lane = rng.next_u64();
        }
    }
    let mut committed = vec![F64::ZERO; 1usize << shape.stack_log()];
    let witness = Witness::generate(shape, &inputs, &mut committed);
    let hdr = vec![0x33u8; 128];
    let mut ps = ProverState::v6(fs6::Transcript::start(oracle, &hdr));
    let out_claim = OutputClaim {
        lanes: std::array::from_fn(|_| rng.f128()),
        instance: (0..shape.n_log()).map(|_| rng.f128()).collect(),
    };
    let op = witness.prove(&mut ps, &committed, &out_claim);
    let (body, trace) = ps.into_v6();
    let mut vals = Vec::new();
    if let Some(o) = op.outputs {
        vals.push(o.value);
        vals.extend_from_slice(&o.point);
    }
    vals.extend_from_slice(&op.inputs.point);
    vals.extend_from_slice(&op.inputs.slices);
    (body, trace.len(), vals)
}

fn hash_snapshot(body: &[u8], qlen: usize, vals: &[F128]) -> String {
    // 128-bit splitmix hash over full proof body, query count, and all opening claim values.
    let mut h0 = 0x243f6a8885a308d3u64;
    let mut h1 = 0x13198a2e03707344u64;
    let mut mix = |x: u64| {
        h0 = h0.wrapping_add(x).wrapping_mul(0x9e3779b97f4a7c15);
        h0 ^= h0 >> 30;
        h1 = h1.wrapping_add(h0 ^ x.rotate_left(17)).wrapping_mul(0xbf58476d1ce4e5b9);
        h1 ^= h1 >> 27;
    };
    mix(body.len() as u64);
    mix(qlen as u64);
    for chunk in body.chunks(8) {
        let mut b = [0u8; 8];
        b[..chunk.len()].copy_from_slice(chunk);
        mix(u64::from_le_bytes(b));
    }
    for v in vals {
        let [lo, hi] = v.to_limbs();
        mix(lo);
        mix(hi);
    }
    format!("{h0:016x}{h1:016x}:{}:{}:{}", body.len(), qlen, vals.len())
}

#[test]
fn darboux_085a_internals_bit_exact() {
    self_test_internals();
}

#[test]
fn darboux_085a_multi_layer_gkr_bit_identical_to_baseline() {
    // Compare full 24-layer Tree GKR AND multi-segment partial-live/zero-block GKR proofs
    // under `LVM6_DARBOUX_CHI=1` vs `LVM6_DARBOUX_CHI=0` via subprocesses (`OnceLock` isolation).
    if let Ok(mode) = std::env::var("LVM6_DARBOUX_SUBTEST_MODE") {
        let (tb, tq, tv) = run_tree_gkr_snapshot();
        let (sb, sq, sv) = run_multiseg_gkr_snapshot();
        println!("DARBOUX_TREE_{mode}={}", hash_snapshot(&tb, tq, &tv));
        println!("DARBOUX_MSEG_{mode}={}", hash_snapshot(&sb, sq, &sv));
        return;
    }
    let exe = std::env::current_exe().expect("test exe");
    let run_mode = |tag: &str, chi: &str, v2: &str, p18: &str| -> (String, String) {
        let out = std::process::Command::new(&exe)
            .arg("--exact")
            .arg("darboux_085a_multi_layer_gkr_bit_identical_to_baseline")
            .arg("--nocapture")
            .env("LVM6_DARBOUX_CHI", chi)
            .env("LVM6_DARBOUX_V2", v2)
            .env("LVM6_PACK18_PRODS", p18)
            .env("LVM6_PACK18_PER_P", p18)
            .env("LVM6_PACK18_SKIP", p18)
            .env("LVM6_PACK18_TREE_HALF", p18)
            .env("LVM6_PACK18_FOLD", p18)
            .env("LVM6_DARBOUX_SUBTEST_MODE", tag)
            .output()
            .expect("spawn child test");
        assert!(
            out.status.success(),
            "child {tag} (CHI={chi}, V2={v2}, P18={p18}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let find = |prefix: &str| {
            stdout
                .lines()
                .find_map(|l| l.strip_prefix(prefix).map(str::to_string))
                .unwrap_or_else(|| panic!("missing {prefix} in stdout:\n{stdout}"))
        };
        (find(&format!("DARBOUX_TREE_{tag}=")), find(&format!("DARBOUX_MSEG_{tag}=")))
    };
    let (tree_0, mseg_0) = run_mode("base", "0", "0", "0");
    let (tree_v1, mseg_v1) = run_mode("v1", "1", "0", "0");
    let (tree_v2, mseg_v2) = run_mode("v2", "1", "1", "0");
    let (tree_p18, mseg_p18) = run_mode("p18", "1", "1", "1");
    assert_eq!(tree_v1, tree_0, "24-layer Tree GKR diverged between DARBOUX V1 and baseline!");
    assert_eq!(tree_v2, tree_0, "24-layer Tree GKR diverged between DARBOUX V2 and baseline!");
    assert_eq!(tree_p18, tree_0, "24-layer Tree GKR diverged between Pack v18 and baseline!");
    assert_eq!(mseg_v1, mseg_0, "Multi-segment GKR diverged between DARBOUX V1 and baseline!");
    assert_eq!(mseg_v2, mseg_0, "Multi-segment GKR diverged between DARBOUX V2 and baseline!");
    assert_eq!(mseg_p18, mseg_0, "Multi-segment GKR diverged between Pack v18 and baseline!");
    eprintln!("PASS 24-layer Tree GKR bit-identical (P18 == V2 == V1 == base): {tree_p18}");
    eprintln!("PASS Multi-segment S=4 partial+zero_blocks GKR bit-identical (P18 == V2 == V1 == base): {mseg_p18}");
}
