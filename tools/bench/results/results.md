
#### XMSS-SHA2_10_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 7.6 ms | 31.6 µs | 42.9 µs / 50.6 µs | 36.4 µs | 0.4 | 2.8 |
| xmss-signer (balanced cache) | 7.3 ms | 97.0 µs (3×) | 125.0 µs / 140.2 µs | 36.4 µs (1.0×) | 0.3 | 2.8 |
| pq-xmss 0.2 | 259.2 ms | 2,267.9 µs (72×) | 32.2 ms / 129.2 ms | 139.0 µs (3.8×) | 0.2 | 2.0 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 769.8 ms | 3,306.4 µs (105×) | 5,588.0 µs / 5,705.5 µs | 403.8 µs (11.1×) | 0.2 | 2.0 |
| XMSS reference C (xmss_core.c) | 477.7 ms | 479.7 ms (15,180×) | 487.2 ms / 487.2 ms | 255.3 µs (7.0×) | n/a | 1.5 |
| XMSS reference C (xmss_core_fast.c, BDS) | 497.9 ms | 1,960.3 µs (62×) | 3,034.0 µs / 3,127.0 µs | 250.9 µs (6.9×) | n/a | 1.6 |

#### XMSS-SHA2_10_512

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 44.7 ms | 226.1 µs | 256.0 µs / 263.9 µs | 266.3 µs | 0.8 | 3.5 |
| xmss-signer (balanced cache) | 46.1 ms | 705.1 µs (3×) | 790.5 µs / 854.5 µs | 265.3 µs (1.0×) | 0.7 | 3.6 |
| pq-xmss 0.2 | 1.14 s | 9,943.1 µs (44×) | 142.0 ms / 569.0 ms | 603.6 µs (2.3×) | 0.6 | 2.6 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 2.36 s | 9,844.4 µs (44×) | 16.1 ms / 17.4 ms | 1,224.1 µs (4.6×) | 0.6 | 2.5 |
| XMSS reference C (xmss_core.c) | 2.03 s | 2,024.4 ms (8,954×) | 2,028.0 ms / 2,028.0 ms | 1,094.1 µs (4.1×) | n/a | 1.6 |
| XMSS reference C (xmss_core_fast.c, BDS) | 2.04 s | 8,465.1 µs (37×) | 13.0 ms / 13.3 ms | 1,086.5 µs (4.1×) | n/a | 2.1 |

#### XMSS-SHAKE_10_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 23.7 ms | 113.4 µs | 135.0 µs / 145.8 µs | 133.9 µs | 0.4 | 2.7 |
| xmss-signer (balanced cache) | 24.6 ms | 349.7 µs (3×) | 390.5 µs / 456.8 µs | 134.1 µs (1.0×) | 0.3 | 2.8 |
| pq-xmss 0.2 | 563.6 ms | 4,918.2 µs (43×) | 69.9 ms / 280.2 ms | 306.7 µs (2.3×) | 0.2 | 2.0 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 947.0 ms | 3,955.6 µs (35×) | 6,062.2 µs / 6,144.4 µs | 507.6 µs (3.8×) | 0.2 | 2.0 |
| XMSS reference C (xmss_core.c) | 593.8 ms | 591.0 ms (5,211×) | 602.6 ms / 602.6 ms | 314.7 µs (2.4×) | n/a | 1.4 |
| XMSS reference C (xmss_core_fast.c, BDS) | 590.9 ms | 2,486.8 µs (22×) | 3,842.0 µs / 3,853.0 µs | 313.9 µs (2.3×) | n/a | 1.6 |

#### XMSS-SHAKE_10_512

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 84.8 ms | 418.0 µs | 475.3 µs / 507.1 µs | 481.0 µs | 0.8 | 3.5 |
| xmss-signer (balanced cache) | 87.1 ms | 1,293.3 µs (3×) | 1,416.4 µs / 1,574.2 µs | 480.8 µs (1.0×) | 0.7 | 3.5 |
| pq-xmss 0.2 | 2.07 s | 18.0 ms (43×) | 255.9 ms / 1,029.2 ms | 1,089.9 µs (2.3×) | 0.6 | 2.6 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 3.37 s | 14.1 ms (34×) | 21.6 ms / 23.0 ms | 1,763.0 µs (3.7×) | 0.6 | 2.5 |
| XMSS reference C (xmss_core.c) | 2.16 s | 2,167.4 ms (5,185×) | 2,173.3 ms / 2,173.3 ms | 1,159.7 µs (2.4×) | n/a | 1.6 |
| XMSS reference C (xmss_core_fast.c, BDS) | 2.17 s | 9,110.6 µs (22×) | 14.0 ms / 14.1 ms | 1,141.2 µs (2.4×) | n/a | 2.1 |

#### XMSS-SHA2_16_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 423.1 ms | 34.5 µs | 43.8 µs / 59.8 µs | 39.7 µs | 4.4 | 6.9 |
| xmss-signer (balanced cache) | 423.4 ms | 107.0 µs (3×) | 122.2 µs / 154.5 µs | 39.8 µs (1.0×) | 0.4 | 3.0 |
| pq-xmss 0.2 | 16.92 s | 2,291.2 µs (66×) | 32.3 ms / 130.9 ms | 143.5 µs (3.6×) | 0.2 | 2.1 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 52.93 s | 3,789.1 µs (110×) | 7,724.3 µs / 7,977.9 µs | 436.5 µs (11.0×) | 0.2 | 2.0 |
| XMSS reference C (xmss_core_fast.c, BDS) | 30.72 s | 2,170.0 µs (63×) | 4,504.0 µs / 4,572.0 µs | 254.5 µs (6.4×) | n/a | 1.6 |

#### XMSSMT-SHA2_20/2_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 14.2 ms | 102.8 µs | 129.7 µs / 192.2 µs | 78.2 µs | 0.7 | 3.3 |
| xmss-signer (balanced cache) | 16.7 ms | 173.4 µs (2×) | 204.9 µs / 296.5 µs | 76.3 µs (1.0×) | 0.5 | 3.2 |
| pq-xmss 0.2 | 521.4 ms | 2,260.6 µs (22×) | 32.2 ms / 129.3 ms | 273.9 µs (3.5×) | 0.3 | 2.2 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 1.64 s | 4,269.1 µs (42×) | 6,143.1 µs / 6,156.6 µs | 850.5 µs (10.9×) | 0.3 | 2.2 |
| XMSS reference C (xmss_core.c) | 477.0 ms | 954.0 ms (9,280×) | 965.3 ms / 965.3 ms | 484.2 µs (6.2×) | n/a | 1.5 |
| XMSS reference C (xmss_core_fast.c, BDS) | 978.0 ms | 2,456.5 µs (24×) | 3,736.0 µs / 3,929.0 µs | 498.9 µs (6.4×) | n/a | 1.8 |

#### XMSSMT-SHA2_40/4_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 27.6 ms | 103.3 µs | 124.4 µs / 252.9 µs | 147.1 µs | 1.3 | 3.8 |
| xmss-signer (balanced cache) | 28.2 ms | 174.1 µs (2×) | 201.3 µs / 512.2 µs | 146.9 µs (1.0×) | 0.9 | 3.5 |
| pq-xmss 0.2 | 1.04 s | 2,263.7 µs (22×) | 32.1 ms / 129.6 ms | 535.3 µs (3.6×) | 0.6 | 2.6 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 3.29 s | 4,932.1 µs (48×) | 6,142.6 µs / 9,085.5 µs | 1,668.3 µs (11.3×) | 0.7 | 2.5 |
| XMSS reference C (xmss_core.c) | 491.1 ms | 1,949.6 ms (18,873×) | 1,984.0 ms / 1,984.0 ms | 1,040.6 µs (7.1×) | n/a | 1.6 |
| XMSS reference C (xmss_core_fast.c, BDS) | 1.92 s | 2,816.9 µs (27×) | 3,487.0 µs / 3,619.0 µs | 1,004.0 µs (6.8×) | n/a | 2.1 |

#### XMSSMT-SHA2_60/6_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 40.8 ms | 103.9 µs | 124.5 µs / 397.9 µs | 227.1 µs | 1.8 | 4.5 |
| xmss-signer (balanced cache) | 42.0 ms | 174.1 µs (2×) | 202.0 µs / 823.5 µs | 225.2 µs (1.0×) | 1.2 | 3.9 |
| pq-xmss 0.2 | 1.56 s | 2,268.9 µs (22×) | 32.2 ms / 129.1 ms | 826.6 µs (3.6×) | 1.0 | 2.9 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 4.94 s | 5,475.4 µs (53×) | 6,133.8 µs / 6,254.1 µs | 2,570.5 µs (11.3×) | 1.0 | 2.9 |
| XMSS reference C (xmss_core.c) | 486.7 ms | 2,873.9 ms (27,661×) | 2,895.9 ms / 2,895.9 ms | 1,476.7 µs (6.5×) | n/a | 1.8 |
| XMSS reference C (xmss_core_fast.c, BDS) | 2.89 s | 3,133.1 µs (30×) | 3,558.0 µs / 3,608.0 µs | 1,489.6 µs (6.6×) | n/a | 2.5 |

#### XMSSMT-SHA2_60/12_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 4.9 ms | 106.5 µs | 212.3 µs / 798.8 µs | 450.1 µs | 2.0 | 4.7 |
| xmss-signer (balanced cache) | 6.2 ms | 179.7 µs (2×) | 353.8 µs / 1,581.6 µs | 447.7 µs (1.0×) | 2.0 | 4.6 |
| pq-xmss 0.2 | 97.2 ms | 1,417.3 µs (13×) | 9,034.2 µs / 11.9 ms | 1,649.3 µs (3.7×) | 1.8 | 3.7 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 319.1 ms | 2,683.6 µs (25×) | 3,689.5 µs / 3,981.7 µs | 5,112.3 µs (11.4×) | 1.8 | 3.7 |
| XMSS reference C (xmss_core.c) | 15.2 ms | 181.9 ms (1,708×) | 189.2 ms / 189.2 ms | 3,016.4 µs (6.7×) | n/a | 2.0 |
| XMSS reference C (xmss_core_fast.c, BDS) | 186.5 ms | 1,553.5 µs (15×) | 2,163.0 µs / 2,199.0 µs | 3,011.1 µs (6.7×) | n/a | 3.3 |

#### XMSSMT-SHAKE_20/2_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 46.9 ms | 350.9 µs | 393.5 µs / 1,435.0 µs | 253.8 µs | 0.7 | 3.2 |
| xmss-signer (balanced cache) | 48.1 ms | 585.4 µs (2×) | 643.5 µs / 951.5 µs | 251.3 µs (1.0×) | 0.5 | 3.1 |
| pq-xmss 0.2 | 1.09 s | 4,754.4 µs (14×) | 67.7 ms / 271.8 ms | 569.8 µs (2.2×) | 0.3 | 2.2 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 1.86 s | 4,795.0 µs (14×) | 6,909.9 µs / 7,150.7 µs | 958.6 µs (3.8×) | 0.3 | 2.2 |
| XMSS reference C (xmss_core.c) | 605.7 ms | 1,203.2 ms (3,429×) | 1,210.0 ms / 1,210.0 ms | 667.2 µs (2.6×) | n/a | 1.5 |
| XMSS reference C (xmss_core_fast.c, BDS) | 1.20 s | 3,101.8 µs (9×) | 4,472.0 µs / 4,490.0 µs | 682.7 µs (2.7×) | n/a | 1.7 |

#### XMSS-SHA2_20_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 6.80 s | 33.4 µs | 41.6 µs / 64.2 µs | 39.6 µs | 64.4 | 67.0 |
| xmss-signer (balanced cache) | 6.80 s | 106.3 µs (3×) | 123.0 µs / 146.5 µs | 40.4 µs (1.0×) | 0.6 | 3.2 |

#### XMSSMT-SHA2_40/2_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 13.61 s | 109.3 µs | 121.7 µs / 169.5 µs | 82.9 µs | 192.6 | 131.7 |
| xmss-signer (balanced cache) | 13.67 s | 183.9 µs (2×) | 202.5 µs / 293.0 µs | 83.3 µs (1.0×) | 1.0 | 3.7 |

#### Multi-threaded signing, one shared key

| parameter set | threads | signatures/s | speed-up | mean latency |
|---|---:|---:|---:|---:|
| XMSS-SHA2_16_256 | 1 | 30,147 | 1.0× | 33.0 µs |
| XMSS-SHA2_16_256 | 2 | 58,060 | 1.9× | 34.1 µs |
| XMSS-SHA2_16_256 | 4 | 108,786 | 3.6× | 36.2 µs |
| XMSS-SHA2_16_256 | 8 | 200,668 | 6.7× | 38.3 µs |
| XMSS-SHA2_16_256 | 14 | 267,820 | 8.9× | 49.7 µs |
| XMSSMT-SHA2_20/2_256 | 1 | 9,486 | 1.0× | 105.3 µs |
| XMSSMT-SHA2_20/2_256 | 2 | 18,662 | 2.0× | 106.9 µs |
| XMSSMT-SHA2_20/2_256 | 4 | 35,236 | 3.7× | 113.0 µs |
| XMSSMT-SHA2_20/2_256 | 8 | 67,572 | 7.1× | 117.2 µs |
| XMSSMT-SHA2_20/2_256 | 14 | 102,023 | 10.8× | 135.6 µs |
