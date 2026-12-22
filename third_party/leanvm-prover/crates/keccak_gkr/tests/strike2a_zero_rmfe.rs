#![cfg(any(feature = "p17", feature = "every"))]

use experimental_keccak_gkr::OutputClaim;
use experimental_keccak_gkr::tree::{self, Tree};
use experimental_keccak_gkr::witness::{Shape, Witness};
use primitives::field::{F64, F128};
use primitives::hash::{RC, STATE_LANES};
use primitives::multilinear::{eq_table, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::{BITS, EMBED_BITS, LOCAL_BITS, PACK, PRODUCT_BITS, RMFE_EMBED, RMFE_PROJECT, along, linear_transpose};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn dot(a: &[F128], b: &[F128]) -> F128 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(F128::ZERO, |acc, (&x, &y)| acc + x * y)
}

fn projected_indep(mu: &[F128; PACK], product: &[F128; PRODUCT_BITS]) -> F128 {
    let mut acc = F128::ZERO;
    for i in 0..PACK {
        let mut p_i = F128::ZERO;
        let mask = RMFE_PROJECT[i];
        for c in 0..PRODUCT_BITS {
            if (mask >> c) & 1 == 1 {
                p_i += product[c];
            }
        }
        acc += mu[i] * p_i;
    }
    acc
}

fn mu_at_indep(s: F128) -> [F128; PACK] {
    let mut pow = [F128::ONE; EMBED_BITS];
    for k in 1..EMBED_BITS {
        pow[k] = pow[k - 1] * s;
    }
    std::array::from_fn(|i| {
        let mut v = F128::ZERO;
        for b in 0..EMBED_BITS {
            if (RMFE_EMBED[i] >> b) & 1 == 1 {
                v += pow[b];
            }
        }
        v
    })
}

fn chi_weights_indep(eq: &[F128], beta: F128) -> Vec<F128> {
    let b2 = beta.square();
    let mut out = vec![F128::ZERO; BITS];
    for j in 0..BITS {
        out[j] += eq[j];
        out[along(j, 1)] += beta * eq[j];
        out[along(j, 2)] += b2 * eq[j];
    }
    out
}

/// Independent v6 transcript verifier replaying `fs6::Transcript` bit-for-bit.
struct V6Replay<'a> {
    oracle: &'a dyn fs6::Oracle,
    body: &'a [u8],
    trace: &'a fs6::Trace,
    off: usize,
    q_idx: usize,
    st: fs6::Digest,
    buf: Vec<u8>,
    in_group: bool,
}

impl<'a> V6Replay<'a> {
    fn new(oracle: &'a dyn fs6::Oracle, hdr: &[u8], body: &'a [u8], trace: &'a fs6::Trace) -> Self {
        assert!(trace.len() >= 2, "trace needs q0 and seed");
        let a0 = oracle.ask(&fs6::transcript::Q0);
        assert_eq!(trace[0].0, fs6::transcript::Q0);
        assert_eq!(trace[0].1, a0);
        let seed = [&a0[..], hdr].concat();
        let st = oracle.ask(&seed);
        assert_eq!(trace[1].0, seed);
        assert_eq!(trace[1].1, st);
        Self { oracle, body, trace, off: 0, q_idx: 2, st, buf: Vec::new(), in_group: false }
    }

    fn read_k(&mut self) -> u64 {
        let bytes: [u8; 8] = self.body[self.off..self.off + 8].try_into().unwrap();
        self.off += 8;
        self.buf.extend_from_slice(&bytes);
        self.in_group = false;
        u64::from_le_bytes(bytes)
    }

    fn read_e(&mut self) -> F128 {
        let bytes = &self.body[self.off..self.off + 16];
        self.off += 16;
        self.buf.extend_from_slice(bytes);
        self.in_group = false;
        F128::from_limbs(fs6::codec::get_e(bytes))
    }

    fn grind_draw(&mut self, bits: u32) -> F128 {
        let nonce: [u8; 8] = self.body[self.off..self.off + 8].try_into().unwrap();
        self.off += 8;
        let mut q = Vec::with_capacity(32 + self.buf.len() + 8);
        q.extend_from_slice(&self.st);
        q.extend_from_slice(&self.buf);
        q.extend_from_slice(&nonce);
        self.buf.clear();
        let ans = self.oracle.ask(&q);
        assert_eq!(self.trace[self.q_idx].0, q, "query mismatch at q_idx {}", self.q_idx);
        assert_eq!(self.trace[self.q_idx].1, ans, "answer mismatch at q_idx {}", self.q_idx);
        assert!(fs6::codec::pow_ok(&ans, bits), "PoW failed ({bits} bits) at q_idx {}", self.q_idx);
        self.st = ans;
        self.q_idx += 1;
        self.in_group = true;
        F128::from_limbs(fs6::codec::chi(&ans))
    }

    fn draw_more(&mut self) -> F128 {
        assert!(self.in_group && self.buf.is_empty(), "D(1) must follow G(g) with empty buffer");
        let q = self.st.to_vec();
        let ans = self.oracle.ask(&q);
        assert_eq!(self.trace[self.q_idx].0, q, "D(1) query mismatch at q_idx {}", self.q_idx);
        assert_eq!(self.trace[self.q_idx].1, ans, "D(1) answer mismatch at q_idx {}", self.q_idx);
        self.st = ans;
        self.q_idx += 1;
        F128::from_limbs(fs6::codec::chi(&ans))
    }

    fn g_point(&mut self, bits: u32, more: usize) -> Vec<F128> {
        let mut out = Vec::with_capacity(1 + more);
        out.push(self.grind_draw(bits));
        for _ in 0..more {
            out.push(self.draw_more());
        }
        out
    }

    /// Normalized eq-mode quadratic round (`R(2, 2)` with `r_i`): reads `c1, c2`, checks `(1+r)*p(0) + r*p(1) == val`.
    fn eq_round(&mut self, r_i: F128, val: &mut F128) -> F128 {
        let c1 = self.read_e();
        let c2 = self.read_e();
        let c0 = *val + r_i * (c1 + c2);
        let p0 = c0;
        let p1 = c0 + c1 + c2;
        assert_eq!((F128::ONE + r_i) * p0 + r_i * p1, *val);
        let chal = self.grind_draw(2);
        *val = poly_eval(&[c0, c1, c2], chal);
        chal
    }

    /// Plain cubic round (`R(3, 2)`): reads `c0, c2, c3`, reconstructs `c1 = val + c2 + c3`, checks `p(0)+p(1)==val`.
    fn cubic_round(&mut self, val: &mut F128) -> F128 {
        let c0 = self.read_e();
        let c2 = self.read_e();
        let c3 = self.read_e();
        let c1 = *val + c2 + c3;
        let p0 = c0;
        let p1 = c0 + c1 + c2 + c3;
        assert_eq!(p0 + p1, *val);
        let chal = self.grind_draw(2);
        *val = poly_eval(&[c0, c1, c2, c3], chal);
        chal
    }

    /// Plain quadratic round (`R(2, 2)`): reads `c0, c2`, reconstructs `c1 = val + c2`, checks `p(0)+p(1)==val`.
    fn quad_round(&mut self, val: &mut F128) -> F128 {
        let c0 = self.read_e();
        let c2 = self.read_e();
        let c1 = *val + c2;
        assert_eq!(c0 + (c0 + c1 + c2), *val);
        let chal = self.grind_draw(2);
        *val = poly_eval(&[c0, c1, c2], chal);
        chal
    }

    fn verify_layers(
        &mut self,
        n_log: usize,
        depth: usize,
        mut val: F128,
        mut point: Vec<F128>,
        mut weights: Vec<F128>,
    ) -> (F128, Vec<F128>, Vec<F128>) {
        let n_segs = 1usize << (point.len() - n_log);
        for step in 0..depth {
            // Subtract iota (`Lvm6KProg.iotaST` / `Lvm6KMultiShape.iotaSB`)
            let seg_eq = eq_table(&point[n_log..]);
            let mut iota = F128::ZERO;
            for m in 0..n_segs {
                let round_idx = depth * (m + 1) - step - 1;
                let rc = RC[round_idx];
                for z in 0..64 {
                    if (rc >> z) & 1 == 1 {
                        iota += seg_eq[m] * weights[z];
                    }
                }
            }
            val += iota;
            let mut next_point = Vec::with_capacity(point.len());
            for &r_i in &point {
                next_point.push(self.eq_round(r_i, &mut val));
            }
            let mut local = Vec::with_capacity(LOCAL_BITS);
            for _ in 0..LOCAL_BITS {
                local.push(self.cubic_round(&mut val));
            }
            let t = [self.read_e(), self.read_e(), self.read_e()];
            let eq_local = eq_table(&local);
            let w_at_local = dot(&eq_local[..BITS], &weights);
            assert_eq!(
                w_at_local * (t[0] + (F128::ONE + t[1]) * t[2]),
                val,
                "layer {step} final check failed"
            );
            let beta = self.grind_draw(2);
            val = t[0] + beta * (t[1] + beta * t[2]);
            point = next_point;
            weights = linear_transpose(&chi_weights_indep(&eq_local, beta));
        }
        (val, point, weights)
    }

    /// Independent replay of 24 `16:1` packed RMFE `Shape.tape` layers (`Lvm6KProg.layer6`).
    fn verify_layers_tape(
        &mut self,
        depth: usize,
        mut val: F128,
        mut mu: [F128; PACK],
        mut point: Vec<F128>,
        mut weights: Vec<F128>,
    ) -> (F128, [F128; PACK], Vec<F128>, Vec<F128>) {
        for step in 0..depth {
            let product: [F128; PRODUCT_BITS] = std::array::from_fn(|_| self.read_e());
            let rc = RC[depth - 1 - step];
            let mut iota = F128::ZERO;
            for z in 0..64 {
                if (rc >> z) & 1 == 1 {
                    iota += weights[z];
                }
            }
            let mu_sum: F128 = mu.iter().copied().sum();
            assert_eq!(
                projected_indep(&mu, &product) + iota * mu_sum,
                val,
                "tape layer {step} projection + iota check failed"
            );
            let s = self.grind_draw(6);
            let mut cur_val = poly_eval(&product, s);
            let mut next_point = Vec::with_capacity(point.len());
            for &r_i in &point {
                next_point.push(self.eq_round(r_i, &mut cur_val));
            }
            let mut local = Vec::with_capacity(LOCAL_BITS);
            for _ in 0..LOCAL_BITS {
                local.push(self.cubic_round(&mut cur_val));
            }
            let t = [self.read_e(), self.read_e(), self.read_e()];
            let eq_local = eq_table(&local);
            let w_at_local = dot(&eq_local[..BITS], &weights);
            let next_mu = mu_at_indep(s);
            let kappa: F128 = next_mu.iter().copied().sum();
            assert_eq!(
                w_at_local * (kappa * t[0] + (kappa + t[1]) * t[2]),
                cur_val,
                "tape layer {step} final check failed"
            );
            let beta = self.grind_draw(2);
            val = t[0] + beta * (t[1] + beta * t[2]);
            mu = next_mu;
            point = next_point;
            weights = linear_transpose(&chi_weights_indep(&eq_local, beta));
        }
        (val, mu, point, weights)
    }

    fn assert_finished(&self, expected_pending_bytes: usize) {
        assert_eq!(self.off, self.body.len(), "unconsumed body bytes");
        assert_eq!(self.q_idx, self.trace.len(), "unconsumed trace entries");
        assert_eq!(self.buf.len(), expected_pending_bytes, "pending buffer bytes mismatch");
    }
}

fn mle_f64(table: &[F64], point: &[F128]) -> F128 {
    let eq = eq_table(point);
    assert_eq!(table.len(), eq.len());
    table.iter().zip(&eq).fold(F128::ZERO, |acc, (&w, &e)| acc + e.mul_base(w))
}

fn eq_at(point: &[F128], idx: usize) -> F128 {
    point.iter().enumerate().fold(F128::ONE, |acc, (b, &r)| {
        acc * if (idx >> b) & 1 == 1 { r } else { F128::ONE + r }
    })
}

/// Verify Strike 2A Zero-RMFE Sponge (`D = 3, S = 8, κ_s = 12`) against `Lvm6KMultiHead` & `Lvm6VSched17.counts_63core_17`.
#[test]
fn strike2a_zero_rmfe_sponge_d3_s8_k12() {
    fs6::set_v6(true);
    let oracle: &'static fs6::oracle::Local = Box::leak(Box::new(fs6::oracle::Local::keyed(&[0x5a; 32])));
    let shape = Shape::new(1 << 12, 3);
    assert_eq!((shape.depth(), shape.segments(), shape.n_log(), shape.slot_log()), (3, 8, 12, 8));

    let mut rng = Rng::new(2026_063);
    let inputs: Vec<[u64; STATE_LANES]> = (0..shape.n())
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let mut committed = vec![F64(0); 1 << shape.stack_log()];
    let witness = Witness::generate(shape, &inputs, &mut committed);
    // Populate spare sub-slots 200..256 (where X and Y live in Strike 2A slot 3) with nonzero words.
    for slot in 200..256 {
        for r in 0..shape.n() {
            committed[slot * shape.n() + r] = F64(rng.next_u64());
        }
    }
    let instance: Vec<F128> = (0..12).map(|_| F128::new(rng.next_u64(), rng.next_u64())).collect();
    let out_claim = OutputClaim::of_inputs(shape, &inputs, instance.clone());

    let hdr = vec![0x11u8; 824];
    let mut ps = ProverState::v6(fs6::Transcript::start(oracle, &hdr));
    // P17 on the final track selects the step format explicitly. The default is shape B.
    let mode = experimental_keccak_gkr::unpacked::UnpackedMode::P17_STEP;
    let (openings, lanes_eq_ret) = witness.prove_unpacked_with(&mut ps, &committed, &out_claim, mode);
    let (body, trace) = ps.into_v6();

    // Exact Strike 2A counts (`Lvm6VSched17.counts_63core_17`): 5,520 bytes, 105 queries.
    assert_eq!(body.len(), 5_520, "§6.3 core body bytes must equal 5,520");
    assert_eq!(trace.len() - 2, 105, "§6.3 core queries must equal 105");

    let mut v = V6Replay::new(oracle, &hdr, &body, &trace);
    let sl = v.g_point(4, 7);
    let (r_seg, r_lane) = (&sl[..3], &sl[3..8]);
    assert_eq!(eq_table(r_lane), lanes_eq_ret);
    let c_st = v.read_e();

    let lanes_eq = eq_table(r_lane);
    let seg_eq = eq_table(r_seg);
    let first_val = c_st + seg_eq[7] * dot(&lanes_eq[..STATE_LANES], &out_claim.lanes);
    let first_pt = [&instance[..], r_seg].concat();
    let first_w: Vec<F128> = (0..BITS).map(|j| lanes_eq[j / 64] * F128::new(1 << (j % 64), 0)).collect();

    let (end_val, end_pt, end_w) = v.verify_layers(12, 3, first_val, first_pt, first_w);

    // 8 middle-state opening rounds (`Lvm6KMultiHead.kHead6Multi`).
    let mut mid_val = c_st;
    let mut slot_mid = Vec::with_capacity(8);
    for _ in 0..8 {
        slot_mid.push(v.quad_round(&mut mid_val));
    }
    let c_out = v.read_e();
    let mid_wt: F128 = (0..7)
        .map(|m| {
            seg_eq[m]
                * (0..STATE_LANES)
                    .map(|l| eq_at(&slot_mid, 25 * (m + 1) + l) * lanes_eq[l])
                    .sum::<F128>()
        })
        .sum();
    assert_eq!(mid_wt * c_out, mid_val, "sponge midWtB * c_out check failed");
    let out_open = openings.outputs.as_ref().expect("outputs opening");
    assert_eq!(out_open.value, c_out);
    assert_eq!(out_open.point, [&instance[..], &slot_mid[..]].concat());
    assert_eq!(mle_f64(&committed, &out_open.point), c_out, "c_out MLE mismatch");

    // 8 input opening rounds (`Lvm6KMultiHead.spongeEnd6Multi`).
    let mut in_val = end_val;
    let mut slot_in = Vec::with_capacity(8);
    for _ in 0..8 {
        slot_in.push(v.quad_round(&mut in_val));
    }
    let slices: Vec<F128> = (0..64).map(|_| v.read_e()).collect();
    let end_seg_eq = eq_table(&end_pt[12..]);
    let mut check_in = F128::ZERO;
    for z in 0..64 {
        let sp_wt: F128 = (0..8)
            .map(|m| {
                end_seg_eq[m]
                    * (0..STATE_LANES)
                        .map(|l| eq_at(&slot_in, 25 * m + l) * end_w[64 * l + z])
                        .sum::<F128>()
            })
            .sum();
        check_in += sp_wt * slices[z];
    }
    assert_eq!(check_in, in_val, "sponge input slice dot product failed");
    assert_eq!(openings.inputs.slices, slices);
    assert_eq!(openings.inputs.point, [&end_pt[..12], &slot_in[..]].concat());
    let eq_in = eq_table(&openings.inputs.point);
    let mut bit_mles = [F128::ZERO; 64];
    for (&w, &e) in committed.iter().zip(&eq_in) {
        let mut v = w.0;
        while v != 0 {
            let z = v.trailing_zeros() as usize;
            bit_mles[z] += e;
            v &= v - 1;
        }
    }
    for z in 0..64 {
        assert_eq!(bit_mles[z], slices[z], "slice {z} MLE mismatch");
    }
    v.assert_finished(64 * 16);
    eprintln!("PASS strike2a_zero_rmfe_sponge_d3_s8_k12: body={} B, queries={}", body.len(), trace.len() - 2);
}

fn verify_tape_rmfe_tree_at(log_blocks: usize, full_mle_check: bool, deferred: bool) {
    fs6::set_v6(true);
    let oracle: &'static fs6::oracle::Local = Box::leak(Box::new(fs6::oracle::Local::keyed(&[0x3c ^ u8::from(deferred); 32])));
    let kappa = log_blocks + 1;
    let n = 1usize << kappa;
    let half = n / 2;
    let mut rng = Rng::new(2026_062 + log_blocks as u64 + u64::from(deferred) * 777);
    let blocks: Vec<[u64; 4]> = (0..(1usize << log_blocks))
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let (tr, witness, mut stack) = if deferred {
        #[cfg(feature = "every")]
        let tr = Tree::new_fast_outputs(blocks);
        #[cfg(not(feature = "every"))]
        let tr = {
            let reference = Tree::new_fast_outputs(blocks.clone());
            let tr = Tree::new_digests_only(blocks);
            assert_eq!(reference.root(), tr.root());
            assert!(tr.digests == reference.digests, "all digests, including the padding row");
            assert!(tr.outputs.is_empty());
            tr
        };
        let (witness, stack, fill) = tr.witness_deferred(16);
        fill.claim_all();
        (tr, witness, stack)
    } else {
        let tr = Tree::new(blocks);
        let (witness, stack) = tr.witness();
        (tr, witness, stack)
    };
    // Populate upper half-slots 16..32 (SP/X/STREAM/Y/com in Strike 2B-RMFE) with nonzero words.
    for h in 16..32 {
        for r in 0..half {
            stack[h * half + r] = F64(rng.next_u64());
        }
    }
    assert_eq!((tree::IN_BASE, tree::SLOTS, tree::TREE_DEPTH), (0, 16, 24));

    let hdr = vec![0x22u8; 824];
    let mut ps = ProverState::v6(fs6::Transcript::start(oracle, &hdr));
    let op = tree::prove_tree_live(&mut ps, &tr, &witness, &stack, 32);
    let (body, trace) = ps.into_v6();

    // Exact Strike 2B-RMFE `Lvm6VSched17.s62P17` counts for arbitrary `κ`:
    // body = 32_392 + 960 * κ, queries = 25 * κ + 229.
    let expected_body = 32_392 + 960 * kappa;
    let expected_queries = 25 * kappa + 229;
    assert_eq!(body.len(), expected_body, "§6.2 tape tree body bytes mismatch at κ={kappa}");
    assert_eq!(trace.len() - 2, expected_queries, "§6.2 tape tree queries mismatch at κ={kappa}");
    if kappa == 18 {
        assert_eq!((body.len(), trace.len() - 2), (49_672, 679));
    }

    let mut v = V6Replay::new(oracle, &hdr, &body, &trace);
    let delta: [u64; 4] = std::array::from_fn(|_| v.read_k());
    assert_eq!(delta, op.delta);
    let rho = v.g_point(5, kappa - 2);
    assert_eq!(rho, op.rho);
    let d0: [F128; 4] = std::array::from_fn(|_| v.read_e());
    let d1: [F128; 4] = std::array::from_fn(|_| v.read_e());
    assert_eq!([d0, d1], op.d);
    let u = v.grind_draw(1);
    let mut o = Vec::with_capacity(STATE_LANES);
    for m in 0..4 {
        o.push((F128::ONE + u) * d0[m] + u * d1[m]);
    }
    for _ in 4..STATE_LANES {
        let w = v.read_e();
        #[cfg(not(feature = "every"))]
        assert_eq!(w, F128::ZERO, "canonical unused lane");
        o.push(w);
    }
    let inst = [&[u][..], &rho[..]].concat();

    // Zero-midstate `Lvm6KProg.kHead6` (`Shape.tape`): G(3) D(4) -> 5-coord r_lane, no c_st, 24 packed RMFE layers.
    let r_lane = v.g_point(3, 4);
    #[cfg(not(feature = "every"))]
    let r_lane = {
        assert_eq!(r_lane.len(), 5);
        vec![r_lane[0], r_lane[1], F128::ZERO, F128::ZERO, F128::ZERO]
    };
    let lanes_eq = eq_table(&r_lane);
    let first_val = dot(&lanes_eq[..STATE_LANES], &o);
    let first_mu: [F128; PACK] = eq_table(&inst[..4]).try_into().unwrap();
    let first_pt = inst[4..].to_vec();
    let first_w: Vec<F128> = (0..BITS).map(|j| lanes_eq[j / 64] * F128::new(1 << (j % 64), 0)).collect();

    let (end_val, end_mu, end_pt, end_w) = v.verify_layers_tape(24, first_val, first_mu, first_pt, first_w);
    assert_eq!(end_pt.len(), kappa - 4);
    assert!(op.outputs.is_none(), "Strike 2B-RMFE zero-midstate tree has no outputs WordOpening");

    // `Lvm6KProg.treeV'` constants subtraction & 8 plain input rounds (`treeEnd6 κ`).
    let r_mid = &end_pt[..kappa - 5];
    let r_top = end_pt[kappa - 5];
    let cw = |bits: &[usize]| bits.iter().map(|&j| end_w[j]).sum::<F128>();
    let cp = cw(&[2, 6, 520, 1087]);
    let cl = cw(&[3, 6, 264, 1087]);
    let mu_sum: F128 = end_mu.iter().copied().sum();
    let mut in_val = end_val + mu_sum * ((F128::ONE + r_top) * cp + r_top * cl);
    let mut lv = Vec::with_capacity(8);
    for _ in 0..8 {
        lv.push(v.quad_round(&mut in_val));
    }
    let low = &lv[..4];
    let rho_top = lv[4];
    let rho_slot = &lv[5..8];
    let slices: Vec<F128> = (0..64).map(|_| v.read_e()).collect();

    let mu_eval = dot(&end_mu, &eq_table(low));
    let sh_w = |o: usize, z: usize| if z < 56 { end_w[64 * o + z + 8] } else { end_w[64 * (o + 1) + z - 56] };
    let mut check_in = F128::ZERO;
    for z in 0..64 {
        let mut tw = F128::ZERO;
        for s in 0..8 {
            let pwp = sh_w(s, z);
            let pwl = if s < 4 { sh_w(s, z) } else { F128::ZERO };
            tw += eq_at(rho_slot, s) * ((F128::ONE + r_top) * (F128::ONE + rho_top) * pwp + r_top * rho_top * pwl);
        }
        check_in += tw * slices[z];
    }
    assert_eq!(mu_eval * check_in, in_val, "tree input slice dot product (`mu * treeWt`) failed");
    assert_eq!(op.inputs.slices, slices);
    assert_eq!(op.inputs.point, [low, r_mid, &lv[4..], &[F128::ZERO]].concat());

    // WHIR reuse outputs across all 32 live half-slots (`ROW_LOG = κ - 1`).
    assert!(op.middle_lanes.is_empty());
    assert_eq!(op.input_lanes.len(), 32);
    assert_eq!(op.shifted.len(), 16);
    let lane_pt = [&lv[4..], &[F128::ZERO]].concat();
    for z in 0..64 {
        let sl_from_lanes: F128 = (0..32).map(|h| eq_at(&lane_pt, h) * op.input_lanes[h][z]).sum();
        assert_eq!(sl_from_lanes, slices[z], "input_lanes slice {z} mismatch");
    }

    if full_mle_check {
        let eq_row = eq_table(&op.inputs.point[..kappa - 1]);
        for h in 0..32 {
            let col = &stack[h * half..(h + 1) * half];
            let mut bits = [F128::ZERO; 64];
            for (&w, &e) in col.iter().zip(&eq_row) {
                let mut v = w.0;
                while v != 0 {
                    let z = v.trailing_zeros() as usize;
                    bits[z] += e;
                    v &= v - 1;
                }
            }
            for z in 0..64 {
                assert_eq!(bits[z], op.input_lanes[h][z], "input_lanes[{h}][{z}] MLE mismatch");
            }
        }
        let h_root = tr.root();
        let hw: [u64; 4] = std::array::from_fn(|m| u64::from_le_bytes(h_root[8 * m..8 * m + 8].try_into().unwrap()));
        let wiring = op.wiring_claims(&hw);
        assert_eq!(wiring.len(), 12);
        for (k, (pt, val)) in wiring.iter().enumerate() {
            assert_eq!(pt.len(), kappa + 4);
            let slot: usize = (0..3).map(|b| usize::from(pt[kappa + b] == F128::ONE) << b).sum();
            assert_eq!(pt[kappa + 3], F128::ZERO);
            let col = &stack[slot * n..(slot + 1) * n];
            assert_eq!(mle_f64(col, &pt[..kappa]), *val, "wiring claim {k} failed on stack");
        }
    }
    v.assert_finished(64 * 16);
    eprintln!(
        "PASS strike2b_rmfe_tree (κ={kappa}, deferred={deferred}): body={} B, queries={}",
        body.len(),
        trace.len() - 2
    );
}

#[test]
fn strike2b_rmfe_tree_d24_s1_k13() {
    verify_tape_rmfe_tree_at(12, true, false);
}

#[test]
fn strike2b_rmfe_tree_d24_s1_k16_batch4() {
    verify_tape_rmfe_tree_at(15, true, false);
}

#[test]
fn strike2b_rmfe_tree_deferred_d24_s1_k18() {
    verify_tape_rmfe_tree_at(17, !cfg!(feature = "every"), true);
}
