# Adapted from Yukon max-proof-size 2dcec2a7-18a8-4f1b-89f8-26b8b7f58256.
# C ABI: split weights, constants, four thin row pointers, {M0}, output[8][4].
# Zen 4 AVX-512 zero-spill rf_chi_quad for keccak_gkr::prover::Round::add
# Replaces L161117..162279 of Round::add_lvm_v4:
# - Eliminates 168 dead constant bounds checks and 8 stack stores of .LCPI407_0..5
# - Holds acc[0..3] (12 ZMMs) + the sparse modulus tail in zmm17 across all 200 slices
# - Updates acc[4..7] (12 ZMMs) in 64B-aligned L1 stack via fused vpternlogq + vmovdqa64
# - Cuts ZMM stack ops from 69/iter to 24/iter (-9,000 stack ZMM ops = -576 KiB/call)
# - Replaces 540 scalar horizontal-extract insns with ~128 AVX-512 SIMD horizontal-reduce insns

	.section	.rodata,"a",@progbits
	.p2align	4
.Lrf_quad_src:
	.long	512
	.long	1024
	.long	1024
	.long	1536
	.long	1536
	.long	2048
	.long	2048
	.long	0
	.long	0
	.long	512
	.long	3072
	.long	3584
	.long	3584
	.long	4096
	.long	4096
	.long	4608
	.long	4608
	.long	2560
	.long	2560
	.long	3072
	.long	5632
	.long	6144
	.long	6144
	.long	6656
	.long	6656
	.long	7168
	.long	7168
	.long	5120
	.long	5120
	.long	5632
	.long	8192
	.long	8704
	.long	8704
	.long	9216
	.long	9216
	.long	9728
	.long	9728
	.long	7680
	.long	7680
	.long	8192
	.long	10752
	.long	11264
	.long	11264
	.long	11776
	.long	11776
	.long	12288
	.long	12288
	.long	10240
	.long	10240
	.long	10752

	.section	.text.rf_chi_quad,"ax",@progbits
	.p2align	5
	.globl	rf_chi_quad
	.hidden	rf_chi_quad
	.type	rf_chi_quad,@function
rf_chi_quad:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset %rbp, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register %rbp
	pushq	%rbx
	pushq	%r12
	pushq	%r13
	pushq	%r14
	pushq	%r15
	.cfi_offset %rbx, -24
	.cfi_offset %r12, -32
	.cfi_offset %r13, -40
	.cfi_offset %r14, -48
	.cfi_offset %r15, -56
	andq	$-64, %rsp
	subq	$832, %rsp
	movq	%r8, %rbx
	movq	(%rdx), %rax
	movq	%rax, 768(%rsp)
	movq	8(%rdx), %rax
	movq	%rax, 776(%rsp)
	movq	16(%rdx), %rax
	movq	%rax, 784(%rsp)
	movq	24(%rdx), %rax
	movq	%rax, 792(%rsp)
	vpbroadcastq	0(%rcx), %zmm17
	vpxord	%xmm20, %xmm20, %xmm20
	vpxord	%xmm21, %xmm21, %xmm21
	vpxord	%xmm22, %xmm22, %xmm22
	vpxord	%xmm23, %xmm23, %xmm23
	vpxord	%xmm24, %xmm24, %xmm24
	vpxord	%xmm25, %xmm25, %xmm25
	vpxord	%xmm26, %xmm26, %xmm26
	vpxord	%xmm27, %xmm27, %xmm27
	vpxord	%xmm28, %xmm28, %xmm28
	vpxord	%xmm29, %xmm29, %xmm29
	vpxord	%xmm30, %xmm30, %xmm30
	vpxord	%xmm31, %xmm31, %xmm31
	vmovdqa64	%zmm20, 0(%rsp)
	vmovdqa64	%zmm20, 64(%rsp)
	vmovdqa64	%zmm20, 128(%rsp)
	vmovdqa64	%zmm20, 192(%rsp)
	vmovdqa64	%zmm20, 256(%rsp)
	vmovdqa64	%zmm20, 320(%rsp)
	vmovdqa64	%zmm20, 384(%rsp)
	vmovdqa64	%zmm20, 448(%rsp)
	vmovdqa64	%zmm20, 512(%rsp)
	vmovdqa64	%zmm20, 576(%rsp)
	vmovdqa64	%zmm20, 640(%rsp)
	vmovdqa64	%zmm20, 704(%rsp)
	leaq	.Lrf_quad_src(%rip), %r15
	movl	$25, %r14d
	.p2align	4
.Lrf_quad_outer:
	movl	(%r15), %eax
	movl	4(%r15), %r11d
	movq	768(%rsp), %rcx
	leaq	(%rcx,%r11), %r9
	leaq	(%rcx,%rax), %rdx
	movq	776(%rsp), %rcx
	leaq	(%rcx,%r11), %r10
	leaq	(%rcx,%rax), %r8
	movq	784(%rsp), %r12
	leaq	(%r12,%rax), %rcx
	addq	%r11, %r12
	movq	792(%rsp), %r13
	addq	%r13, %rax
	addq	%r11, %r13
	xorl	%r11d, %r11d
	.p2align	4
# In the table basis X^128 = 0x87. For A=zmm10 and B=zmm11
# the three-word polynomial A + X^64 B reduces using one CLMUL.
# Compute V = A ^ (hi(B) * 0x87), then keep lo(V), hi(V) ^ lo(B).
.Lrf_quad_inner:
	vmovdqu64	(%rdi,%r11), %zmm13
	vmovdqu64	12800(%rdi,%r11), %zmm14
	vmovdqu64	25600(%rdi,%r11), %zmm15
	vmovdqu64	38400(%rdi,%r11), %zmm16
	vmovdqu64	(%rdx,%r11), %zmm8
	vmovdqu64	12800(%rdx,%r11), %zmm9
	vpclmulqdq	$0, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$0, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$0, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$0, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm0
	vpxorq	%zmm10, %zmm0, %zmm0
	vpsrldq	$8, %zmm0, %zmm1
	vpxorq	%zmm11, %zmm1, %zmm1
	vpclmulqdq	$17, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$17, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$17, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$17, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm8
	vpxorq	%zmm10, %zmm8, %zmm8
	vpsrldq	$8, %zmm8, %zmm9
	vpxorq	%zmm11, %zmm9, %zmm9
	vpunpcklqdq	%zmm8, %zmm0, %zmm0
	vpunpcklqdq	%zmm9, %zmm1, %zmm1
	vmovdqu64	(%r8,%r11), %zmm8
	vmovdqu64	12800(%r8,%r11), %zmm9
	vpclmulqdq	$0, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$0, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$0, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$0, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm2
	vpxorq	%zmm10, %zmm2, %zmm2
	vpsrldq	$8, %zmm2, %zmm3
	vpxorq	%zmm11, %zmm3, %zmm3
	vpclmulqdq	$17, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$17, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$17, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$17, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm8
	vpxorq	%zmm10, %zmm8, %zmm8
	vpsrldq	$8, %zmm8, %zmm9
	vpxorq	%zmm11, %zmm9, %zmm9
	vpunpcklqdq	%zmm8, %zmm2, %zmm2
	vpunpcklqdq	%zmm9, %zmm3, %zmm3
	vmovdqu64	(%rcx,%r11), %zmm8
	vmovdqu64	12800(%rcx,%r11), %zmm9
	vpclmulqdq	$0, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$0, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$0, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$0, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm4
	vpxorq	%zmm10, %zmm4, %zmm4
	vpsrldq	$8, %zmm4, %zmm5
	vpxorq	%zmm11, %zmm5, %zmm5
	vpclmulqdq	$17, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$17, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$17, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$17, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm8
	vpxorq	%zmm10, %zmm8, %zmm8
	vpsrldq	$8, %zmm8, %zmm9
	vpxorq	%zmm11, %zmm9, %zmm9
	vpunpcklqdq	%zmm8, %zmm4, %zmm4
	vpunpcklqdq	%zmm9, %zmm5, %zmm5
	vmovdqu64	(%rax,%r11), %zmm8
	vmovdqu64	12800(%rax,%r11), %zmm9
	vpclmulqdq	$0, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$0, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$0, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$0, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm6
	vpxorq	%zmm10, %zmm6, %zmm6
	vpsrldq	$8, %zmm6, %zmm7
	vpxorq	%zmm11, %zmm7, %zmm7
	vpclmulqdq	$17, %zmm13, %zmm8, %zmm10
	vpclmulqdq	$17, %zmm15, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm10, %zmm10
	vpclmulqdq	$17, %zmm14, %zmm8, %zmm11
	vpclmulqdq	$17, %zmm16, %zmm9, %zmm12
	vpxorq	%zmm12, %zmm11, %zmm11
	vpclmulqdq	$1, %zmm17, %zmm11, %zmm8
	vpxorq	%zmm10, %zmm8, %zmm8
	vpsrldq	$8, %zmm8, %zmm9
	vpxorq	%zmm11, %zmm9, %zmm9
	vpunpcklqdq	%zmm8, %zmm6, %zmm6
	vpunpcklqdq	%zmm9, %zmm7, %zmm7
	vmovdqu64	(%r9,%r11), %zmm8
	vmovdqu64	12800(%r9,%r11), %zmm9
	vmovdqu64	(%r10,%r11), %zmm10
	vmovdqu64	12800(%r10,%r11), %zmm11
	vpxorq	(%rsi,%r11), %zmm0, %zmm12
	vpxorq	12800(%rsi,%r11), %zmm1, %zmm13
	vpclmulqdq	$0, %zmm8, %zmm12, %zmm14
	vpclmulqdq	$17, %zmm8, %zmm12, %zmm15
	vpxorq	%zmm12, %zmm13, %zmm12
	vpxorq	%zmm8, %zmm9, %zmm16
	vpternlogq	$150, %zmm14, %zmm15, %zmm20
	vpclmulqdq	$0, %zmm9, %zmm13, %zmm14
	vpclmulqdq	$17, %zmm9, %zmm13, %zmm15
	vpternlogq	$150, %zmm14, %zmm15, %zmm22
	vpclmulqdq	$0, %zmm16, %zmm12, %zmm14
	vpclmulqdq	$17, %zmm16, %zmm12, %zmm15
	vpternlogq	$150, %zmm14, %zmm15, %zmm21
	vpxorq	(%rsi,%r11), %zmm2, %zmm12
	vpxorq	12800(%rsi,%r11), %zmm3, %zmm13
	vpclmulqdq	$0, %zmm10, %zmm12, %zmm14
	vpclmulqdq	$17, %zmm10, %zmm12, %zmm15
	vpxorq	%zmm12, %zmm13, %zmm12
	vpxorq	%zmm10, %zmm11, %zmm16
	vpternlogq	$150, 0(%rsp), %zmm15, %zmm14
	vmovdqa64	%zmm14, 0(%rsp)
	vpclmulqdq	$0, %zmm11, %zmm13, %zmm14
	vpclmulqdq	$17, %zmm11, %zmm13, %zmm15
	vpternlogq	$150, 128(%rsp), %zmm15, %zmm14
	vmovdqa64	%zmm14, 128(%rsp)
	vpclmulqdq	$0, %zmm16, %zmm12, %zmm14
	vpclmulqdq	$17, %zmm16, %zmm12, %zmm15
	vpternlogq	$150, 64(%rsp), %zmm15, %zmm14
	vmovdqa64	%zmm14, 64(%rsp)
	vpxorq	%zmm0, %zmm2, %zmm12
	vpxorq	%zmm8, %zmm10, %zmm13
	vpclmulqdq	$0, %zmm13, %zmm12, %zmm14
	vpclmulqdq	$17, %zmm13, %zmm12, %zmm15
	vpternlogq	$150, %zmm14, %zmm15, %zmm23
	vpxorq	%zmm1, %zmm3, %zmm14
	vpxorq	%zmm9, %zmm11, %zmm15
	vpxorq	%zmm14, %zmm12, %zmm12
	vpxorq	%zmm15, %zmm13, %zmm13
	vpclmulqdq	$0, %zmm15, %zmm14, %zmm16
	vpclmulqdq	$17, %zmm15, %zmm14, %zmm14
	vpternlogq	$150, %zmm16, %zmm14, %zmm25
	vpclmulqdq	$0, %zmm13, %zmm12, %zmm16
	vpclmulqdq	$17, %zmm13, %zmm12, %zmm14
	vpternlogq	$150, %zmm16, %zmm14, %zmm24
	vpxorq	%zmm4, %zmm0, %zmm0
	vpxorq	%zmm5, %zmm1, %zmm1
	vpxorq	(%r12,%r11), %zmm8, %zmm8
	vpxorq	12800(%r12,%r11), %zmm9, %zmm9
	vpclmulqdq	$0, %zmm8, %zmm0, %zmm12
	vpclmulqdq	$17, %zmm8, %zmm0, %zmm13
	vpxorq	%zmm0, %zmm1, %zmm14
	vpxorq	%zmm8, %zmm9, %zmm15
	vpternlogq	$150, 192(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 192(%rsp)
	vpclmulqdq	$0, %zmm9, %zmm1, %zmm12
	vpclmulqdq	$17, %zmm9, %zmm1, %zmm13
	vpternlogq	$150, 320(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 320(%rsp)
	vpclmulqdq	$0, %zmm15, %zmm14, %zmm12
	vpclmulqdq	$17, %zmm15, %zmm14, %zmm13
	vpternlogq	$150, 256(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 256(%rsp)
	vpxorq	%zmm6, %zmm2, %zmm2
	vpxorq	%zmm7, %zmm3, %zmm3
	vpxorq	(%r13,%r11), %zmm10, %zmm10
	vpxorq	12800(%r13,%r11), %zmm11, %zmm11
	vpclmulqdq	$0, %zmm10, %zmm2, %zmm12
	vpclmulqdq	$17, %zmm10, %zmm2, %zmm13
	vpxorq	%zmm2, %zmm3, %zmm14
	vpxorq	%zmm10, %zmm11, %zmm15
	vpternlogq	$150, 384(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 384(%rsp)
	vpclmulqdq	$0, %zmm11, %zmm3, %zmm12
	vpclmulqdq	$17, %zmm11, %zmm3, %zmm13
	vpternlogq	$150, 512(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 512(%rsp)
	vpclmulqdq	$0, %zmm15, %zmm14, %zmm12
	vpclmulqdq	$17, %zmm15, %zmm14, %zmm13
	vpternlogq	$150, 448(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 448(%rsp)
	vpxorq	%zmm2, %zmm0, %zmm0
	vpxorq	%zmm3, %zmm1, %zmm1
	vpxorq	%zmm10, %zmm8, %zmm8
	vpxorq	%zmm11, %zmm9, %zmm9
	vpclmulqdq	$0, %zmm8, %zmm0, %zmm12
	vpclmulqdq	$17, %zmm8, %zmm0, %zmm13
	vpxorq	%zmm0, %zmm1, %zmm14
	vpxorq	%zmm8, %zmm9, %zmm15
	vpternlogq	$150, 576(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 576(%rsp)
	vpclmulqdq	$0, %zmm9, %zmm1, %zmm12
	vpclmulqdq	$17, %zmm9, %zmm1, %zmm13
	vpternlogq	$150, 704(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 704(%rsp)
	vpclmulqdq	$0, %zmm15, %zmm14, %zmm12
	vpclmulqdq	$17, %zmm15, %zmm14, %zmm13
	vpternlogq	$150, 640(%rsp), %zmm13, %zmm12
	vmovdqa64	%zmm12, 640(%rsp)
	vmovdqu64	(%r12,%r11), %zmm0
	vmovdqu64	12800(%r12,%r11), %zmm1
	vmovdqu64	(%r13,%r11), %zmm2
	vmovdqu64	12800(%r13,%r11), %zmm3
	vpxorq	(%rsi,%r11), %zmm4, %zmm8
	vpxorq	12800(%rsi,%r11), %zmm5, %zmm9
	vpclmulqdq	$0, %zmm0, %zmm8, %zmm10
	vpclmulqdq	$17, %zmm0, %zmm8, %zmm11
	vpxorq	%zmm8, %zmm9, %zmm12
	vpxorq	%zmm0, %zmm1, %zmm13
	vpternlogq	$150, %zmm10, %zmm11, %zmm26
	vpclmulqdq	$0, %zmm1, %zmm9, %zmm10
	vpclmulqdq	$17, %zmm1, %zmm9, %zmm11
	vpternlogq	$150, %zmm10, %zmm11, %zmm28
	vpclmulqdq	$0, %zmm13, %zmm12, %zmm10
	vpclmulqdq	$17, %zmm13, %zmm12, %zmm11
	vpternlogq	$150, %zmm10, %zmm11, %zmm27
	vpxorq	%zmm6, %zmm4, %zmm4
	vpxorq	%zmm7, %zmm5, %zmm5
	vpxorq	%zmm2, %zmm0, %zmm0
	vpxorq	%zmm3, %zmm1, %zmm1
	vpclmulqdq	$0, %zmm0, %zmm4, %zmm10
	vpclmulqdq	$17, %zmm0, %zmm4, %zmm11
	vpxorq	%zmm4, %zmm5, %zmm12
	vpxorq	%zmm0, %zmm1, %zmm13
	vpternlogq	$150, %zmm10, %zmm11, %zmm29
	vpclmulqdq	$0, %zmm1, %zmm5, %zmm10
	vpclmulqdq	$17, %zmm1, %zmm5, %zmm11
	vpternlogq	$150, %zmm10, %zmm11, %zmm31
	vpclmulqdq	$0, %zmm13, %zmm12, %zmm10
	vpclmulqdq	$17, %zmm13, %zmm12, %zmm11
	vpternlogq	$150, %zmm10, %zmm11, %zmm30
	addq	$64, %r11
	cmpq	$512, %r11
	jne	.Lrf_quad_inner
	addq	$8, %r15
	addq	$512, %rdi
	addq	$512, %rsi
	decl	%r14d
	jne	.Lrf_quad_outer
	vpternlogq	$150, %zmm20, %zmm22, %zmm21
	vextracti64x4	$1, %zmm20, %ymm0
	vpxorq	%ymm0, %ymm20, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm21, %ymm2
	vpxorq	%ymm2, %ymm21, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm22, %ymm4
	vpxorq	%ymm4, %ymm22, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 0(%rbx)
	vmovdqu	%xmm4, 16(%rbx)
	vpternlogq	$150, %zmm23, %zmm25, %zmm24
	vextracti64x4	$1, %zmm23, %ymm0
	vpxorq	%ymm0, %ymm23, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm24, %ymm2
	vpxorq	%ymm2, %ymm24, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm25, %ymm4
	vpxorq	%ymm4, %ymm25, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 32(%rbx)
	vmovdqu	%xmm4, 48(%rbx)
	vpternlogq	$150, %zmm26, %zmm28, %zmm27
	vextracti64x4	$1, %zmm26, %ymm0
	vpxorq	%ymm0, %ymm26, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm27, %ymm2
	vpxorq	%ymm2, %ymm27, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm28, %ymm4
	vpxorq	%ymm4, %ymm28, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 64(%rbx)
	vmovdqu	%xmm4, 80(%rbx)
	vpternlogq	$150, %zmm29, %zmm31, %zmm30
	vextracti64x4	$1, %zmm29, %ymm0
	vpxorq	%ymm0, %ymm29, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm30, %ymm2
	vpxorq	%ymm2, %ymm30, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm31, %ymm4
	vpxorq	%ymm4, %ymm31, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 96(%rbx)
	vmovdqu	%xmm4, 112(%rbx)
	vmovdqa64	0(%rsp), %zmm10
	vmovdqa64	64(%rsp), %zmm11
	vmovdqa64	128(%rsp), %zmm12
	vpternlogq	$150, %zmm10, %zmm12, %zmm11
	vextracti64x4	$1, %zmm10, %ymm0
	vpxorq	%ymm0, %ymm10, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm11, %ymm2
	vpxorq	%ymm2, %ymm11, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm12, %ymm4
	vpxorq	%ymm4, %ymm12, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 128(%rbx)
	vmovdqu	%xmm4, 144(%rbx)
	vmovdqa64	192(%rsp), %zmm10
	vmovdqa64	256(%rsp), %zmm11
	vmovdqa64	320(%rsp), %zmm12
	vpternlogq	$150, %zmm10, %zmm12, %zmm11
	vextracti64x4	$1, %zmm10, %ymm0
	vpxorq	%ymm0, %ymm10, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm11, %ymm2
	vpxorq	%ymm2, %ymm11, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm12, %ymm4
	vpxorq	%ymm4, %ymm12, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 160(%rbx)
	vmovdqu	%xmm4, 176(%rbx)
	vmovdqa64	384(%rsp), %zmm10
	vmovdqa64	448(%rsp), %zmm11
	vmovdqa64	512(%rsp), %zmm12
	vpternlogq	$150, %zmm10, %zmm12, %zmm11
	vextracti64x4	$1, %zmm10, %ymm0
	vpxorq	%ymm0, %ymm10, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm11, %ymm2
	vpxorq	%ymm2, %ymm11, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm12, %ymm4
	vpxorq	%ymm4, %ymm12, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 192(%rbx)
	vmovdqu	%xmm4, 208(%rbx)
	vmovdqa64	576(%rsp), %zmm10
	vmovdqa64	640(%rsp), %zmm11
	vmovdqa64	704(%rsp), %zmm12
	vpternlogq	$150, %zmm10, %zmm12, %zmm11
	vextracti64x4	$1, %zmm10, %ymm0
	vpxorq	%ymm0, %ymm10, %ymm0
	vextracti128	$1, %ymm0, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vextracti64x4	$1, %zmm11, %ymm2
	vpxorq	%ymm2, %ymm11, %ymm2
	vextracti128	$1, %ymm2, %xmm3
	vpxor	%xmm3, %xmm2, %xmm2
	vextracti64x4	$1, %zmm12, %ymm4
	vpxorq	%ymm4, %ymm12, %ymm4
	vextracti128	$1, %ymm4, %xmm5
	vpxor	%xmm5, %xmm4, %xmm4
	vpslldq	$8, %xmm2, %xmm1
	vpxor	%xmm1, %xmm0, %xmm0
	vpsrldq	$8, %xmm2, %xmm3
	vpxor	%xmm3, %xmm4, %xmm4
	vmovdqu	%xmm0, 224(%rbx)
	vmovdqu	%xmm4, 240(%rbx)
	leaq	-40(%rbp), %rsp
	popq	%r15
	popq	%r14
	popq	%r13
	popq	%r12
	popq	%rbx
	popq	%rbp
	.cfi_def_cfa %rsp, 8
	vzeroupper
	retq
.Lrf_quad_end:
	.size	rf_chi_quad, .Lrf_quad_end-rf_chi_quad
	.cfi_endproc

	.section	.note.GNU-stack,"",@progbits
