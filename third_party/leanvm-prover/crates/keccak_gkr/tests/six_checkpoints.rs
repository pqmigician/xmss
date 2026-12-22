use experimental_keccak_gkr::{Shape, Witness, OutputClaim, unpacked::UnpackedMode};
use primitives::field::{F128, F64};
use primitives::transcript::ProverState;

#[test]
fn six_checkpoints() {
    fs6::set_v6(true);
    let oracle = Box::leak(Box::new(fs6::oracle::Local::keyed(&[93; 32])));
    let mut x = 7463u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let inputs: Vec<[u64;25]> = (0..8192).map(|_| std::array::from_fn(|_|next())).collect();
    let point: Vec<F128> = (0..13).map(|_| F128::new(next(),next())).collect();
    for depth in [3,4,4,3] {
        let shape = Shape::new(inputs.len(), depth);
        let mut words = vec![F64::ZERO; 1 << shape.stack_log()];
        let witness = Witness::generate(shape, &inputs, &mut words);
        let output = OutputClaim::of_inputs(shape,&inputs,point.clone());
        let mut ps = ProverState::v6(fs6::Transcript::start(oracle,&[37;824]));
        let start = std::time::Instant::now();
        let _ = witness.prove_unpacked_with(&mut ps, &words, &output, UnpackedMode::SHAPE_B);
        let elapsed = start.elapsed();
        let (body, trace) = ps.into_v6();
        println!("depth {depth} core {:?} transcript {} queries {}",elapsed,body.len(),trace.len());
    }
}

mod four_checkpoints {
    use experimental_keccak_gkr::four_checkpoint::*;
    use primitives::field::F128;
    use primitives::multilinear::eq_table_serial;
    use verifier::keccak::{BITS, along};
    fn dot(a: &[F128], b: &[F128]) -> F128 {
        a.iter().zip(b).map(|(&x,&y)| x*y).sum()
    }

    #[test]
    fn four_layer_terminals_and_pivots() {
        let mut seed = 0x243f6a8885a308d3u64;
        let mut word = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut values = |n: usize| (0..n).map(|_| F128::new(word(), word())).collect::<Vec<_>>();
        let w = values(BITS);
        let v = values(BITS);
        let d = values(BITS);
        let fwd = values(BITS);
        let y = values(BITS);
        let z = values(BITS);
        let zero = vec![F128::ZERO; BITS];
        let chi = |t: &[F128], j| t[j] + (F128::ONE + t[along(j,1)]) * t[along(j,2)];
        let fw = (0..BITS).map(|j| w[j] * chi(&fwd,j)).sum::<F128>();
        for layer in 0..4 {
            let mut tab = PositionTables::cycle(&w,&zero,&fwd);
            let back: F128 = if layer%2 == 0 {
                tab.append(PositionTables::cross(&v,&y,&z));
                (0..BITS).map(|j| v[j] * (y[j]+(F128::ONE+y[along(j,1)])*z[along(j,2)])).sum()
            } else {
                tab.append(PositionTables::cycle(&v,&d,&y));
                (0..BITS).map(|j| v[j]*chi(&y,j)+d[j]*y[j]).sum()
            };
            let mut claim = fw+back;
            assert_eq!(claim, dot(&tab.a,&tab.b));
            let r = values(9);
            let p = values(9);
            let inv = (layer == 0).then(|| inverse_equality(&r));
            if let Some(q) = &inv { tab.mask_a(q); }
            for i in 0..9 {
                let suffix = if layer == 0 { eq_table_serial(&r[i+1..]) } else { vec![F128::ONE; 1 << (8-i)] };
                let coeff = tab.round(&suffix);
                let delta = coeff[1]+coeff[2];
                assert_eq!(claim, if layer == 0 {coeff[0]+r[i]*delta} else {delta});
                claim = coeff[0]+p[i]*(coeff[1]+p[i]*coeff[2]);
                tab.bind(p[i]);
            }
            assert_eq!(claim,dot(&tab.a,&tab.b));
            let beta=values(1)[0];
            let pivot = |a: &[F128]| a.iter().rev().fold(F128::ZERO,|s,&v| beta*(v+s));
            let (aw,bw)=pivot_weights(&p,&tab.a,beta,inv.as_deref());
            let (wf,c)=cycle_pullback(&aw[..1024],&bw[..1024],&w,&zero);
            let next=if layer%2==0 {
                let (wy,wz,k)=cross_pullback(&aw[1024..],&bw[1024..],&v);
                dot(&wf,&fwd)+dot(&wy,&y)+dot(&wz,&z)+c+k
            } else {
                let (wy,k)=cycle_pullback(&aw[1024..],&bw[1024..],&v,&d);
                dot(&wf,&fwd)+dot(&wy,&y)+c+k
            };
            assert_eq!(claim+pivot(&tab.a),next);
            for k in 0..tab.a.len() {
                let mut bad=tab.a.clone();bad[k]+=F128::ONE;
                assert_ne!(claim+pivot(&bad),dot(&bad,&tab.b)+pivot(&tab.a));
            }
        }
    }

    type Lanes = [u64; 25];

    fn chi(a: &Lanes) -> Lanes {
        std::array::from_fn(|i| {
            let start = (i/5)*5;
            a[i] ^ (!a[start+(i+1)%5] & a[start+(i+2)%5])
        })
    }

    struct Trace {
        state: Vec<Lanes>,
        linear: Vec<Lanes>,
    }

    impl Trace {
        fn new(input: Lanes) -> Self {
            use primitives::hash::{PI, RC, RHO, keccak_f};
            let mut state = vec![input];
            let mut linear = Vec::new();
            for rc in RC {
                let s = state.last().unwrap();
                let parity: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |p,y| p ^ s[x+5*y]));
                let mut t = [0; 25];
                for i in 0..25 {
                    let x = i%5;
                    let d = parity[(x+4)%5] ^ parity[(x+1)%5].rotate_left(1);
                    t[PI[i]] = (s[i]^d).rotate_left(RHO[i]);
                }
                linear.push(t);
                let mut next = chi(&t);
                next[0] ^= rc;
                state.push(next);
            }
            let mut expected = input;
            keccak_f(&mut expected);
            assert_eq!(state.last(), Some(&expected));
            Self { state, linear }
        }
    }

    fn append_bits(t: &mut Vec<F128>, a: &Lanes) {
        t.extend((0..BITS).map(|j| F128::new((a[j/64] >> (j%64)) & 1, 0)));
    }

    fn endpoint_sum(traces: &[Trace], point: &[F128], weights: &LayerWeights, perturb: bool) -> F128 {
        let n=traces.len();
        let mut total=F128::ZERO;
        for (i,&e) in eq_table_serial(point).iter().enumerate() {
            let m=(i/n)%4;
            let x=i%n;
            let mut next=traces[x].state[6*m+6];
            if perturb && x==0 && m==3 { next[0]^=1; }
            let mut pair=F128::ZERO;
            for j in 0..BITS {
                if traces[x].state[6*m][j/64] >> (j%64) & 1 != 0 { pair+=weights.forward[j]; }
                if next[j/64] >> (j%64) & 1 != 0 { pair+=weights.backward[j]; }
            }
            total+=e*pair;
        }
        total
    }

    #[test]
    fn actual_segment_rounds_end_at_the_two_checkpoint_tables() {
        let mut seed=0x5fa6df8aa38880a3u64;
        let mut word=|| {seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
        let traces:Vec<_>=(0..4).map(|_| Trace::new(std::array::from_fn(|_| word()))).collect();
        let row_log=traces.len().ilog2() as usize;
        let mut sample=|n| (0..n).map(|_| F128::new(word(),word())).collect::<Vec<_>>();
        let mut point=sample(row_log+3);
        let mut weights=LayerWeights::first(&sample(5));
        let mut value=F128::ZERO;
        for layer in 0..4 {
            value+=segment_iota(&weights.forward,&point[row_log..],3-layer);
            let local=weights.local_backward(layer);
            let mut tables=InstanceTables { forward:vec![], backward:vec![], auxiliary:vec![] };
            for m in 0..4 {
                for trace in &traces {
                    append_bits(&mut tables.forward,&trace.linear[6*m+3-layer]);
                    let y=chi(&trace.linear[6*m+4+layer/2]);
                    append_bits(&mut tables.backward,&y);
                    if layer%2==0 {append_bits(&mut tables.auxiliary,&chi(&y));}
                }
            }
            let next=sample(point.len());
            // The last selector is repeated in all three witness tables, so its
            // host round is constant. The typed rider still consumes its challenge.
            for i in 0..point.len()-1 {
                let suffix=eq_table_serial(&point[i+1..point.len()-1]);
                let [c0,c2]=tables.round(&weights,&local,&suffix);
                let c1=(value+c0)*point[i].inv()+c2;
                value=c0+next[i]*(c1+next[i]*c2);
                tables.bind(next[i]);
            }
            let mut pos=tables.positions(&weights,&local);
            assert_eq!(value,dot(&pos.a,&pos.b),"instance exit {layer}");
            let pr=sample(9);
            let mask=(layer==0).then(|| inverse_equality(&pr));
            if let Some(q)=&mask {pos.mask_a(q);}
            let px=sample(9);
            for i in 0..9 {
                let eq=if layer==0 {eq_table_serial(&pr[i+1..])} else {vec![F128::ONE;1<<(8-i)]};
                let [c0,c1,c2]=pos.round(&eq);
                assert_eq!(value,if layer==0 {c0+pr[i]*(c1+c2)} else {c1+c2});
                value=c0+px[i]*(c1+px[i]*c2);
                pos.bind(px[i]);
            }
            let beta=sample(1)[0];
            let pivot=pos.a.iter().rev().fold(F128::ZERO,|s,&a| beta*(s+a));
            let (w, c)=weights.exit(layer,&local,&pos.a,&px,beta,mask.as_deref(),&next[row_log..]);
            value+=pivot+c;
            weights=w; point=next;
        }
        assert_eq!(value,endpoint_sum(&traces,&point,&weights,false));
        assert_ne!(value,endpoint_sum(&traces,&point,&weights,true));
    }

    /// Compare a full-size instance prefix with its independently folded witness.
    #[test]
    #[ignore = "season-shape timing and polynomial control"]
    fn season_instance_prefix() {
        use experimental_keccak_gkr::{Shape, Witness};
        use primitives::field::F64;
        use std::time::Instant;

        parallel::set_num_threads(8);
        let mut seed=378501395784u64;
        let mut next=|| {seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;seed};
        let inputs:Vec<Lanes>=(0..8192).map(|_| std::array::from_fn(|_|next())).collect();
        let shape=Shape::new(inputs.len(),6);
        let mut words=vec![F64::ZERO;1<<shape.stack_log()];
        let witness=Witness::generate(shape,&inputs,&mut words);
        let mut sample=|n:usize| (0..n).map(|_| F128::new(next(),next())).collect::<Vec<_>>();
        let point=sample(16);
        let px=sample(16);
        let w=LayerWeights {forward:sample(BITS),backward:sample(BITS),direct:sample(BITS)};
        for layer in 0..4 {
            let mut reference = Vec::new();
            for rounds in 4..=6 {
            let mut transcript = Vec::new();
            let start=Instant::now();
            let data=PackedInstances::from_witness(&witness,layer);
            let packed=start.elapsed();
            let local=w.local_backward(layer);
            let mut i=0;
            let mut value=None;
            let prefix=data.prove_prefix(&w,&local,&point,rounds,|[c0,c1,c2]| {
                transcript.push([c0,c1,c2]);
                let prev=c0+point[i]*(c1+c2);
                if let Some(v)=value {assert_eq!(v,prev);}
                let c=px[i];
                i+=1;
                value=Some(c0+c*(c1+c*c2));
                c
            });
            let svo=start.elapsed();
            assert_eq!(&prefix,&px[..rounds]);
            let mut tables=data.tiles(&w,&local,&prefix);
            let material=start.elapsed();
            let mut v=value.unwrap();
            for r in rounds..15 {
                let suffix=eq_table_serial(&point[r+1..15]);
                let [c0,c2]=tables.round(&suffix);
                let c1=(c0+v)*point[r].inv()+c2;
                transcript.push([c0,c1,c2]);
                let c=px[r];
                v=c0+c*(c1+c*c2);
                tables.bind(c);
            }
            let tail=start.elapsed();
            let pos=tables.terminal().positions(&w,&local);
            assert_eq!(v,dot(&pos.a,&pos.b));
            if reference.is_empty() {reference=transcript;} else {assert_eq!(transcript,reference);}
            println!("layer={layer} rounds={rounds} pack={packed:?} svo={:?} material={:?} tail={:?} total={tail:?}",
                svo-packed,material-svo,tail-material);
            }
        }
    }
}
