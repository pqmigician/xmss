#!/usr/bin/env python3
"""The xmss workspace's patches on the vendored crates (see README.md). Idempotent: run from anywhere.

1. `parallel`: the macOS-only `libc` dependency recursion.fast dropped (its build is Linux-only).
2. `keccak_gkr`: `batch_bench` is always built and its helpers are public; only its harness part (which needs
   leanVM's `bench_harness` and `isa`, not vendored) stays behind the `bench` feature.
3. `primitives`, `keccak_gkr`: `rand` and the `test-util` feature restored as dev-only, so the vendored
   tests run. `pcs`' tests, which do not compile in this version, are removed.
4. `verifier`: `verify_keccak_batch_with`, the batch verifier with the caller's seed and public input and extra
   claims on the committed stack (additive; nothing existing changes).
"""

import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "crates")


def edit(path, fn):
    path = os.path.join(C, path)
    with open(path) as f:
        old = f.read()
    new = fn(old)
    if new != old:
        with open(path, "w") as f:
            f.write(new)


def once(marker, fn):
    return lambda s: s if marker in s else fn(s)


# 1. parallel: libc on macOS.
edit("parallel/Cargo.toml", once("libc", lambda s: s + """
# xmss workspace: restored from leanVM (recursion.fast dropped it; its build is Linux-only).
[target.'cfg(target_os = "macos")'.dependencies]
libc = "0.2"
"""))

# 2. keccak_gkr: batch_bench always built, harness part gated.
G = '#[cfg(feature = "bench")] // xmss workspace: the harness part needs bench_harness and isa\n'


def gate_batch_bench(s):
    if "xmss workspace" in s:
        return s
    old_imports = s[s.index("use std::time::Instant;"):s.index("const LABEL")]
    new_imports = """#[cfg(feature = "bench")]
use std::time::Instant;

#[cfg(feature = "bench")]
use bench_harness::{Metric, Plan, Timing, bencher_json};
#[cfg(feature = "bench")]
use isa::pretty_integer;
use pcs::stack_open::StackClaim;
#[cfg(feature = "bench")]
use pcs::whir::config_for_rate;
use pcs::whir::{ProverConfig, ProverData, commit};
#[cfg(feature = "bench")]
use primitives::test_rng::Rng;
use primitives::{field::{F64, F128}, transcript::ProverState};
use verifier::INITIAL_FOLDING_FACTOR;

#[cfg(feature = "bench")]
use crate::{OutputClaim, Witness};
use crate::{Openings, Shape};

"""
    s = s.replace(old_imports, new_imports)
    for anchor in ["const LABEL", "/// The timings and proof size of one run", "/// Prove `n` random permutations",
                   "impl Report {"]:
        i = s.index(anchor)
        s = s[:i] + G + s[i:]
    return s.replace("pub(crate) fn", "pub fn")


edit("keccak_gkr/src/batch_bench.rs", gate_batch_bench)
edit("keccak_gkr/src/lib.rs", lambda s: s.replace(
    '#[cfg(feature = "bench")]\npub mod batch_bench;',
    "// xmss workspace: always built; only its harness part is behind `bench`.\npub mod batch_bench;"))

# 3. rand and test-util, dev-only.
edit("primitives/Cargo.toml", once("dep:rand", lambda s: re.sub(
    r"\ntest-util = \[[^\]]*\]", '\ntest-util = ["dep:rand"]', s).replace(
    "[dependencies]",
    '[dependencies]\nrand = { version = "0.9", optional = true, default-features = false, features = ["std", "std_rng"] }',
    1) + '\n[dev-dependencies]\nexperimental_primitives = { path = ".", features = ["test-util"] }\n'))
edit("keccak_gkr/Cargo.toml", once("[dev-dependencies]", lambda s: s + """
# xmss workspace: restored for the vendored tests.
[dev-dependencies]
primitives = { package = "experimental_primitives", path = "../primitives", features = ["test-util"] }
"""))
shutil.rmtree(os.path.join(C, "pcs/tests"), ignore_errors=True)

# 4. verifier: verify_keccak_batch_with.
HOOK = '''/// xmss workspace (not leanVM): [`verify_keccak_batch`] with the caller's own Fiat–Shamir seed and public input, and
/// extra claims on the committed stack. `extra` runs right after the Keccak reduction, on the same transcript, with
/// the instance point and the claimed output lanes; the claims it returns are discharged in the one stacked opening,
/// after the reduction's own and before the OOD sample's, the order the prover batches them in.
pub fn verify_keccak_batch_with<F>(
    fiat_shamir_iv: Digest,
    public_input: Digest,
    log_steps: usize,
    depth: usize,
    log_inv_rate: usize,
    proof: &Proof,
    extra: F,
) -> Result<(), VerifierError>
where
    F: for<'t> FnOnce(&mut Transcript<'t>, &[E], &[E]) -> Result<Vec<StackClaim<'static>>, VerifierError>,
{
    require(
        log_steps >= layout::KECCAK_MIN_STEPS_LOG && depth > 0 && ROUNDS.is_multiple_of(depth),
        VerifierError::CommittedSize,
    )?;
    let shape = KeccakShape { log_steps, depth };
    let Some(stack_log) = log_steps.checked_add(shape.slot_bits()) else {
        return Err(VerifierError::CommittedSize);
    };
    require(
        (MIN_STACKED_LOG..=MAX_STACKED_LOG).contains(&stack_log),
        VerifierError::CommittedSize,
    )?;
    let mut transcript = Transcript::new(proof, fiat_shamir_iv, public_input, true);
    let halves = transcript.next_scalars(2)?;
    let root = Digest::from_halves(halves[0], halves[1]);
    let ood = read_ood(&mut transcript, stack_log, OOD_GRINDING_BITS)?;
    transcript.grind_check(grinding_bits(log_steps as u128))?;
    let instance = transcript.samples(log_steps);
    let output = transcript.next_scalars(STATE_LANES)?;
    let openings = verify_keccak(&mut transcript, shape, &instance, &output)?;
    let extra_claims = extra(&mut transcript, &instance, &output)?;
    let (point, slices) = openings.inputs;
    let (target, weight) = ring_switch(point, &slices, &mut transcript)?;
    let mut claims: Vec<StackClaim> = vec![(Box::new(weight), target)];
    if let Some((point, word)) = openings.outputs {
        claims.push((Box::new(move |x| eq_eval(&point, x)), word));
    }
    claims.extend(extra_claims);
    claims.push(ood);
    verify_stacked_opening(&mut transcript, root, stack_log, log_inv_rate, &claims)?;
    transcript.finish()?;
    Ok(())
}

'''


def verifier_hook(s):
    if "verify_keccak_batch_with" in s:
        return s.replace("\nuse transcript::Transcript;\n", "\n")
    s = s.replace("type StackClaim<'a> = (Box<dyn Fn(&[E]) -> E + 'a>, E);",
                  "pub type StackClaim<'a> = (Box<dyn Fn(&[E]) -> E + 'a>, E);")
    s = s.replace("pub use transcript::{Proof, RATE_SCALARS, SECURITY_BITS, grinding_bits};",
                  "pub use transcript::{Proof, RATE_SCALARS, SECURITY_BITS, grinding_bits};\n"
                  "// xmss workspace: the batch verifier with extra stacked claims (`verify_keccak_batch_with`).\n"
                  "pub use transcript::{Transcript, sumcheck};")
    s = s.replace("\nuse transcript::Transcript;\n", "\n")
    anchor = "fn walk(bytecode: &Bytecode"
    return s.replace(anchor, HOOK + anchor, 1)


edit("verifier/src/lib.rs", verifier_hook)


# 5. tracing: inherit the workspace lints like the other crates (silences Cargo's manifest warning).
edit("tracing/Cargo.toml", once("[lints]", lambda s: s + "\n[lints]\nworkspace = true\n"))
print("patched", C)
