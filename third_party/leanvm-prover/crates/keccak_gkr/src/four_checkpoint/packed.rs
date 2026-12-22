//! Low instance rounds with 512 Boolean rows per block, followed by extension-field folds.
use super::{InstanceTables, LayerWeights};
use crate::unpacked::fold_svo_in_place;
use crate::witness::{LayerScratch, Witness, words};
use primitives::bit_fold::BitFold;
use primitives::field::{F128, F128x8, Prod8};
use primitives::multilinear::eq_table_serial;
use verifier::keccak::{BITS, along};

const TERNARY: usize = 81;
const STRIDE: usize = 72;
type Plane = [u64; 8];
type Planes = Vec<Plane>;

struct Block {
    forward: Planes,
    y: Planes,
    z: Planes,
}

/// The four segment tables in increasing segment and row order, before duplicating the selector.
pub struct PackedInstances {
    blocks: Vec<Block>,
}

fn chi(planes: &[Plane], j: usize) -> Plane {
    let a = planes[j];
    let b = planes[along(j, 1)];
    let c = planes[along(j, 2)];
    std::array::from_fn(|i| a[i] ^ (!b[i] & c[i]))
}

fn expand(lo: &Plane, hi: &Plane, dst: &mut [u64], z: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe { crate::unpacked::expand_u64x16_ternary4_avx512(lo, Some(hi), dst, z); }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")))]
    {
        let mut expanded = [0; TERNARY];
        for (i,&w) in lo.iter().chain(hi).enumerate() {
            let digits = crate::unpacked::expand_word_ternary4(w);
            for (p, digit) in expanded.iter_mut().zip(digits) { *p |= digit << (4*i); }
        }
        for (t, &plane) in expanded.iter().enumerate() { dst[t*STRIDE+z] = plane; }
    }
}

fn vector_weights(w: &[F128]) -> Vec<F128x8> {
    w.as_chunks::<8>().0.iter().map(F128x8::from_array).collect()
}

fn accumulate(sum: &mut Prod8, fold: &BitFold, planes: &[u64;64], weights: &[F128x8]) {
    for (&w, v) in weights.iter().zip(fold.fold_block8_f128x8(planes)) { *sum ^= w.mul_unreduced(v); }
}

/// Evaluate all 81 choices for the first four variables in one row of five Keccak lanes.
/// With an infinity digit only the bilinear part survives.
fn product_svo(a: &[u64], b: &[u64], w: &[F128x8], direct: Option<&[F128x8]>,
    fold: &BitFold, hi: F128, upper_binary: bool, out: &mut [F128]) {
    for (t, dst) in out.iter_mut().enumerate() {
        let binary = upper_binary && (0..4).all(|d| (t / 3usize.pow(d)) % 3 != 2);
        let mut v = Prod8::ZERO;
        for x in 0..5 {
            let at = |k| (k*TERNARY + t)*STRIDE;
            let (j0,j1,j2) = (at(x),at((x+1)%5),at((x+2)%5));
            let product = if binary {
                std::array::from_fn(|z| a[j0+z] ^ (!a[j1+z] & b[j2+z]))
            } else {
                std::array::from_fn(|z| a[j1+z] & b[j2+z])
            };
            accumulate(&mut v,fold,&product,&w[8*x..]);
            if let Some(dw) = direct.filter(|_| binary) {
                accumulate(&mut v,fold,a[j0..j0+64].try_into().unwrap(),&dw[8*x..]);
            }
        }
        *dst += hi*v.reduce();
    }
}

/// Select the low slice, high slice or their finite difference. The two
/// operands occupy alternating 16-bit cells in the packed word.
#[inline]
fn select_halves(a: u64, b: u64, digit: usize) -> u64 {
    match digit {
        0 => a,
        1 => b,
        2 => a ^ b,
        _ => unreachable!(),
    }
}

fn expand_slice(blocks: &[Block], table: fn(&Block) -> &Planes, j: usize,
    upper: usize, dst: &mut [u64], z: usize) {
    if blocks.len() == 2 {
        expand(&table(&blocks[0])[j], &table(&blocks[1])[j], dst, z);
        return;
    }
    let mut packed = [0u64; 16];
    let mut words = blocks.iter().flat_map(|b| table(b)[j].iter().copied());
    let adjacent = |v| select_halves(v, v >> 16, upper % 3);
    if blocks.len() == 4 {
        for word in &mut packed {
            let pair = |v| {
                let x: u64 = adjacent(v);
                (x & 0xffff) | ((x >> 16) & 0xffff0000)
            };
            *word = pair(words.next().unwrap()) | (pair(words.next().unwrap()) << 32);
        }
    } else {
        assert_eq!(blocks.len(), 8);
        for word in &mut packed {
            for i in 0..4 {
                let v = adjacent(words.next().unwrap());
                let part = select_halves(v, v >> 32, upper / 3) & 0xffff;
                *word |= part << (16 * i);
            }
        }
    }
    expand(packed[..8].try_into().unwrap(), packed[8..].try_into().unwrap(), dst, z);
}

impl PackedInstances {
    pub fn from_witness(witness: &Witness, layer: usize) -> Self {
        assert!(layer < 4);
        let per_segment = witness.shape.n_blocks();
        let blocks = parallel::map_collect(4*per_segment, |i| {
            let (m,k) = (i/per_segment,i%per_segment);
            let mut s = LayerScratch::default();
            let f = witness.layer_in(6*m+4-layer,k,&mut s);
            let forward = (0..BITS).map(|j| *words(f,j)).collect();
            let back = witness.layer_in(6*m+5+layer/2,k,&mut s);
            let planes = back.as_chunks::<8>().0;
            let y: Vec<_> = (0..BITS).map(|j| chi(planes,j)).collect();
            let z = if layer.is_multiple_of(2) { (0..BITS).map(|j| chi(&y,j)).collect() } else { Vec::new() };
            Block { forward,y,z }
        });
        Self { blocks }
    }

    /// The two layers of a backward round share its chi table. Only the
    /// forward round changes when proceeding from the cross to the cycle.
    pub fn into_cycle(mut self, witness: &Witness, layer: usize) -> Self {
        assert!(layer == 1 || layer == 3);
        let per_segment = witness.shape.n_blocks();
        assert_eq!(self.blocks.len(), 4 * per_segment);
        parallel::chunks_mut(&mut self.blocks, 1, |i, blocks| {
            let b = &mut blocks[0];
            let mut scratch = LayerScratch::default();
            let forward = witness.layer_in(6 * (i / per_segment) + 4 - layer,
                i % per_segment, &mut scratch);
            b.forward.copy_from_slice(forward.as_chunks::<8>().0);
            b.z = Vec::new();
        });
        self
    }

    fn svo(&self, weights: &LayerWeights, local: &[F128], point: &[F128], rounds: usize) -> Vec<F128> {
        assert!((4..=6).contains(&rounds));
        assert_eq!(self.blocks.len() * 512, 1 << (point.len()-1));
        assert!(point.len() >= rounds+7);
        let width = 2 << (rounds-4);
        let uppers = 3usize.pow((rounds-4) as u32);
        let fw = vector_weights(&weights.forward);
        let bw = vector_weights(local);
        let direct = vector_weights(&weights.direct);
        let fold = BitFold::new(&eq_table_serial(&point[rounds..rounds+6]));
        let high = eq_table_serial(&point[rounds+6..point.len()-1]);
        parallel::map_reduce_with_state(
            self.blocks.len()/width * 5 * uppers,
            || (vec![0;5*TERNARY*STRIDE], vec![0;5*TERNARY*STRIDE]),
            || vec![F128::ZERO;TERNARY*uppers],
            |(a,b),out,task| {
                let upper = task % uppers;
                let row = (task / uppers) % 5;
                let chunk = task / (5*uppers);
                let blocks = &self.blocks[chunk*width..(chunk+1)*width];
                let upper_binary = upper % 3 != 2 && upper / 3 != 2;
                let out = &mut out[upper*TERNARY..(upper+1)*TERNARY];
                let fill = |dst:&mut [u64], table:fn(&Block) -> &Planes| {
                    for (x,tab) in dst.chunks_exact_mut(TERNARY*STRIDE).enumerate() {
                        for z in 0..64 {
                            expand_slice(blocks,table,64*(5*row+x)+z,upper,tab,z);
                        }
                    }
                };
                fill(a,|b| &b.forward);
                product_svo(a,a,&fw[40*row..],None,&fold,high[chunk],upper_binary,out);
                fill(a,|b| &b.y);
                if blocks[0].z.is_empty() {
                    product_svo(a,a,&bw[40*row..],Some(&direct[40*row..]),&fold,high[chunk],upper_binary,out);
                } else {
                    fill(b,|b| &b.z);
                    product_svo(a,b,&bw[40*row..],None,&fold,high[chunk],upper_binary,out);
                }
            },
            |mut a,b| {for (v,w) in a.iter_mut().zip(b) {*v+=w;} a}
        )
    }

    /// The callback sends one quadratic and returns the sampled challenge.
    pub fn prove_prefix(&self, weights:&LayerWeights, local:&[F128], point:&[F128],
        rounds: usize, mut bind:impl FnMut([F128;3])->F128) -> Vec<F128> {
        let mut samples=self.svo(weights,local,point,rounds);
        let mut challenges=Vec::with_capacity(rounds);
        for r in 0..rounds {
            let suffix=eq_table_serial(&point[r+1..rounds]);
            let mut h=[F128::ZERO;3];
            for (k,&e) in suffix.iter().enumerate() {
                let index=(0..rounds-r-1).rev().fold(0, |acc,bit| 3*acc + ((k >> bit) & 1));
                for i in 0..3 {h[i]+=e*samples[3*index+i];}
            }
            let x=bind([h[0],h[0]+h[1]+h[2],h[2]]);
            fold_svo_in_place(&mut samples,x);
            challenges.push(x);
        }
        challenges
    }

    /// Materialize the MLE at a bound prefix of four to six variables. Each
    /// eight Boolean evaluations use one lookup in the corresponding byte table.
    pub fn after_prefix(&self, prefix:&[F128]) -> InstanceTables {
        let size=1 << prefix.len();
        assert!((16..=64).contains(&size));
        let weights=eq_table_serial(prefix);
        let lookups:Vec<[F128;256]> = weights.chunks_exact(8).map(|w| {
            let mut a=[F128::ZERO;256];
            for k in 1usize..256 {a[k]=a[k&(k-1)]+w[k.trailing_zeros() as usize];}
            a
        }).collect();
        let per_block=512/size;
        let materialize=|select:fn(&Block)->&Planes| {
            let mut values=vec![F128::ZERO;self.blocks.len()*per_block*BITS];
            parallel::chunks_mut(&mut values,BITS,|row,dst| {
                let planes=select(&self.blocks[row/per_block]);
                let bit=(row%per_block)*size;
                for (value,plane) in dst.iter_mut().zip(planes) {
                    let mut bits=plane[bit/64] >> (bit%64);
                    let mut result=F128::ZERO;
                    for lut in &lookups {result+=lut[(bits&255) as usize]; bits>>=8;}
                    *value=result;
                }
            });
            values
        };
        let auxiliary=if self.blocks[0].z.is_empty() {Vec::new()} else {materialize(|b| &b.z)};
        InstanceTables {forward:materialize(|b| &b.forward),backward:materialize(|b| &b.y),auxiliary}
    }
}

use primitives::field::Dot8;

type Row = [F128x8; 5];

struct Tile {
    forward: Vec<Row>,
    y: Vec<Row>,
    z: Vec<Row>,
    fw: Row,
    bw: Row,
    direct: Row,
}

pub struct TiledInstances(Vec<Tile>);

impl PackedInstances {
    pub fn tiles(&self, weights:&LayerWeights, local:&[F128], prefix:&[F128]) -> TiledInstances {
        let n=1<<prefix.len();
        assert!((16..=64).contains(&n));
        let eq=eq_table_serial(prefix);
        let lut:Vec<[F128;256]>=eq.chunks_exact(8).map(|w| {
            let mut t=[F128::ZERO;256];
            for i in 1usize..256 {t[i]=t[i&(i-1)]+w[i.trailing_zeros() as usize];}
            t
        }).collect();
        TiledInstances(parallel::map_collect(40,|tile| {
            let j=|x:usize| (5*(tile/8)+x)*64+8*(tile%8);
            let pack_weights=|w:&[F128]| std::array::from_fn(|x| F128x8::from_array(w[j(x)..j(x)+8].try_into().unwrap()));
            let extract=|source:fn(&Block)->&Planes| {
                let mut out=Vec::with_capacity(self.blocks.len()*512/n);
                for block in &self.blocks {
                    let planes=source(block);
                    for word in 0..8 {
                        for start in (0..64).step_by(n) {
                            out.push(std::array::from_fn(|x| F128x8::from_array(&std::array::from_fn(|bit| {
                                let mut bits=planes[j(x)+bit][word]>>start;
                                let mut v=F128::ZERO;
                                for table in &lut {v+=table[(bits&255) as usize];bits>>=8;}
                                v
                            }))));
                        }
                    }
                }
                out
            };
            Tile {
                forward:extract(|b| &b.forward),y:extract(|b| &b.y),
                z:if self.blocks[0].z.is_empty() {vec![]} else {extract(|b| &b.z)},
                fw:pack_weights(&weights.forward), bw:pack_weights(local), direct:pack_weights(&weights.direct)
            }
        }))
    }
}

/// Weighted chi. The linear part can be folded into the second input's
/// coefficient when both tables are evaluations of the same state.
fn cycle_pair(w:&Row, lin:&Row, a:&Row,b:&Row, c:&mut Dot8,q:&mut Dot8) {
    for j in 0..5 {
        let (j1,j2)=((j+1)%5,(j+2)%5);
        let lo=w[j]*a[j1];
        c.add_mul(lo+lin[j],a[j2]);
        q.add_mul(lo+w[j]*b[j1],a[j2]+b[j2]);
    }
}

impl TiledInstances {
    pub fn round(&self, suffix:&[F128])->[F128;2] {
        self.round_at(suffix, 0)
    }

    pub fn round_swapped(&self, suffix: &[F128]) -> [F128; 2] {
        self.round_at(suffix, 1)
    }

    fn round_at(&self, suffix: &[F128], low: usize) -> [F128; 2] {
        parallel::map_reduce(self.0.len(),||[F128::ZERO;2],|i| {
            let t=&self.0[i];
            assert_eq!(t.forward.len(),2*suffix.len());
            let fline=std::array::from_fn(|x| t.fw[x]+t.fw[(x+2)%5]);
            let bline=std::array::from_fn(|x| t.bw[x]+t.bw[(x+2)%5]+t.direct[(x+2)%5]);
            let cross=!t.z.is_empty();
            let mut sum=[F128::ZERO;2];
            for (p,&eq) in suffix.iter().enumerate() {
                let r=2*p+low;
                let other = r ^ 1;
                let mut constant=Dot8::ZERO;
                let mut quadratic=Dot8::ZERO;
                cycle_pair(&t.fw,&fline,&t.forward[r],&t.forward[other],&mut constant,&mut quadratic);
                if cross {
                    for x in 0..5 {
                        let (x1,x2)=((x+1)%5,(x+2)%5);
                        let a=t.bw[x]*t.y[r][x1];
                        constant.add_mul(a+t.bw[x],t.z[r][x2]);
                        constant.add_mul(t.bw[x],t.y[r][x]);
                        quadratic.add_mul(a+t.bw[x]*t.y[other][x1],t.z[r][x2]+t.z[other][x2]);
                    }
                } else {
                    cycle_pair(&t.bw,&bline,&t.y[r],&t.y[other],&mut constant,&mut quadratic);
                }
                sum[0]+=eq*constant.reduce();sum[1]+=eq*quadratic.reduce();
            }
            sum
        },|a,b|[a[0]+b[0],a[1]+b[1]])
    }

    pub fn bind(&mut self, challenge:F128) {
        let x=F128x8::splat(challenge);
        parallel::chunks_mut(&mut self.0,1,|_,chunk| {
            let t = &mut chunk[0];
            for table in [&mut t.forward,&mut t.y,&mut t.z] {
                for p in 0..table.len()/2 {
                    let lo=table[2*p];let hi=table[2*p+1];
                    table[p]=std::array::from_fn(|j|lo[j]+x*(lo[j]+hi[j]));
                }
                table.truncate(table.len()/2);
            }
        });
    }

    pub fn terminal(&self)->InstanceTables {
        let collect=|get:fn(&Tile)->&[Row]| {
            let mut out=vec![F128::ZERO;BITS];
            for (i,t) in self.0.iter().enumerate() {
                let rows=get(t);
                assert_eq!(rows.len(),1);
                for x in 0..5 {
                    let j=64*(5*(i/8)+x)+8*(i%8);
                    out[j..j+8].copy_from_slice(&rows[0][x].to_array());
                }
            }
            out
        };
        InstanceTables {forward:collect(|t|&t.forward),backward:collect(|t|&t.y),
            auxiliary:if self.0[0].z.is_empty(){vec![]}else{collect(|t|&t.z)}}
    }
}
