	.text
	# Original row-ordered rho/chi schedule with R12 parity and theta mixing in rounds 1 through 22.
	.p2align 5
	.globl rf_keccak_permute8
	.hidden rf_keccak_permute8
	.type rf_keccak_permute8, @function
rf_keccak_permute8:
	vmovdqu64	0(%rdi), %zmm0
	vmovdqu64	64(%rdi), %zmm1
	vmovdqu64	128(%rdi), %zmm2
	vmovdqu64	192(%rdi), %zmm3
	vmovdqu64	256(%rdi), %zmm4
	vmovdqu64	320(%rdi), %zmm5
	vmovdqu64	384(%rdi), %zmm6
	vmovdqu64	448(%rdi), %zmm7
	vmovdqu64	512(%rdi), %zmm8
	vmovdqu64	576(%rdi), %zmm9
	vmovdqu64	640(%rdi), %zmm10
	vmovdqu64	704(%rdi), %zmm11
	vmovdqu64	768(%rdi), %zmm12
	vmovdqu64	832(%rdi), %zmm13
	vmovdqu64	896(%rdi), %zmm14
	vmovdqu64	960(%rdi), %zmm15
	vmovdqu64	1024(%rdi), %zmm16
	vmovdqu64	1088(%rdi), %zmm17
	vmovdqu64	1152(%rdi), %zmm18
	vmovdqu64	1216(%rdi), %zmm19
	vmovdqu64	1280(%rdi), %zmm20
	vmovdqu64	1344(%rdi), %zmm21
	vmovdqu64	1408(%rdi), %zmm22
	vmovdqu64	1472(%rdi), %zmm23
	vmovdqu64	1536(%rdi), %zmm24
.Lrf_keccak_block:
# Round 0
	vmovdqa64	%zmm0, %zmm25
	vpternlogq	$0x96, %zmm10, %zmm5, %zmm25
	vpternlogq	$0x96, %zmm20, %zmm15, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0x96, %zmm11, %zmm6, %zmm26
	vpternlogq	$0x96, %zmm21, %zmm16, %zmm26
	vmovdqa64	%zmm2, %zmm27
	vpternlogq	$0x96, %zmm12, %zmm7, %zmm27
	vpternlogq	$0x96, %zmm22, %zmm17, %zmm27
	vmovdqa64	%zmm3, %zmm28
	vpternlogq	$0x96, %zmm13, %zmm8, %zmm28
	vpternlogq	$0x96, %zmm23, %zmm18, %zmm28
	vmovdqa64	%zmm4, %zmm29
	vpternlogq	$0x96, %zmm14, %zmm9, %zmm29
	vpternlogq	$0x96, %zmm24, %zmm19, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpxorq	%zmm25, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm23, %zmm23
	vprolq	$1, %zmm28, %zmm30
	vpxorq	%zmm26, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm24, %zmm24
	vprolq	$1, %zmm26, %zmm30
	vpxorq	%zmm29, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm0, %zmm0
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$1, %zmm1, %zmm1
	vprolq	$6, %zmm7, %zmm7
	vprolq	$25, %zmm13, %zmm13
	vprolq	$8, %zmm19, %zmm19
	vprolq	$18, %zmm20, %zmm20
	vprolq	$62, %zmm2, %zmm2
	vprolq	$55, %zmm8, %zmm8
	vprolq	$39, %zmm14, %zmm14
	vprolq	$41, %zmm15, %zmm15
	vprolq	$2, %zmm21, %zmm21
	vprolq	$27, %zmm4, %zmm4
	vprolq	$36, %zmm5, %zmm5
	vprolq	$10, %zmm11, %zmm11
	vprolq	$15, %zmm17, %zmm17
	vprolq	$56, %zmm23, %zmm23
	vprolq	$28, %zmm3, %zmm3
	vprolq	$20, %zmm9, %zmm9
	vprolq	$3, %zmm10, %zmm10
	vprolq	$45, %zmm16, %zmm16
	vprolq	$61, %zmm22, %zmm22
	vprolq	$44, %zmm6, %zmm6
	vprolq	$43, %zmm12, %zmm12
	vprolq	$21, %zmm18, %zmm18
	vprolq	$14, %zmm24, %zmm24
.Lrf_keccak_r0_chi:
	vmovdqa64	%zmm1, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm7, %zmm1
	vpternlogq	$0xd2, %zmm19, %zmm13, %zmm7
	vpternlogq	$0xd2, %zmm20, %zmm19, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vmovdqa64	%zmm2, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm8, %zmm2
	vpternlogq	$0xd2, %zmm15, %zmm14, %zmm8
	vpternlogq	$0xd2, %zmm21, %zmm15, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vmovdqa64	%zmm4, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm5, %zmm4
	vpternlogq	$0xd2, %zmm17, %zmm11, %zmm5
	vpternlogq	$0xd2, %zmm23, %zmm17, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vmovdqa64	%zmm3, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm9, %zmm3
	vpternlogq	$0xd2, %zmm16, %zmm10, %zmm9
	vpternlogq	$0xd2, %zmm22, %zmm16, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm6, %zmm0
	vpternlogq	$0xd2, %zmm18, %zmm12, %zmm6
	vpternlogq	$0xd2, %zmm24, %zmm18, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vpxorq	.Lrf_keccak_rc+0(%rip){1to8}, %zmm0, %zmm0
.Lrf_keccak_after_first:
# Round 1
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vmovdqa64	%zmm12, %zmm27
	vmovdqa64	%zmm18, %zmm28
	vmovdqa64	%zmm24, %zmm29
	vpternlogq	$0x96, %zmm1, %zmm3, %zmm25
	vpternlogq	$0x96, %zmm7, %zmm9, %zmm26
	vpternlogq	$0x96, %zmm13, %zmm10, %zmm27
	vpternlogq	$0x96, %zmm19, %zmm16, %zmm28
	vpternlogq	$0x96, %zmm20, %zmm22, %zmm29
	vpternlogq	$0x96, %zmm2, %zmm4, %zmm25
	vpternlogq	$0x96, %zmm8, %zmm5, %zmm26
	vpternlogq	$0x96, %zmm14, %zmm11, %zmm27
	vpternlogq	$0x96, %zmm15, %zmm17, %zmm28
	vpternlogq	$0x96, %zmm21, %zmm23, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm8
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm14
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm2
	vprolq	$1, %zmm6, %zmm6
	vprolq	$6, %zmm10, %zmm10
	vprolq	$25, %zmm19, %zmm19
	vprolq	$8, %zmm23, %zmm23
	vprolq	$18, %zmm2, %zmm2
	vprolq	$62, %zmm12, %zmm12
	vprolq	$55, %zmm16, %zmm16
	vprolq	$39, %zmm20, %zmm20
	vprolq	$41, %zmm4, %zmm4
	vprolq	$2, %zmm8, %zmm8
	vprolq	$27, %zmm24, %zmm24
	vprolq	$36, %zmm3, %zmm3
	vprolq	$10, %zmm7, %zmm7
	vprolq	$15, %zmm11, %zmm11
	vprolq	$56, %zmm15, %zmm15
	vprolq	$28, %zmm18, %zmm18
	vprolq	$20, %zmm22, %zmm22
	vprolq	$3, %zmm1, %zmm1
	vprolq	$45, %zmm5, %zmm5
	vprolq	$61, %zmm14, %zmm14
	vprolq	$44, %zmm9, %zmm9
	vprolq	$43, %zmm13, %zmm13
	vprolq	$21, %zmm17, %zmm17
	vprolq	$14, %zmm21, %zmm21
	vmovdqa64	%zmm6, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0xd2, %zmm19, %zmm10, %zmm6
	vpternlogq	$0xd2, %zmm23, %zmm19, %zmm10
	vpternlogq	$0xd2, %zmm2, %zmm23, %zmm19
	vpternlogq	$0xd2, %zmm25, %zmm2, %zmm23
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm2
	vmovdqa64	%zmm12, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vpternlogq	$0xd2, %zmm20, %zmm16, %zmm12
	vpternlogq	$0xd2, %zmm4, %zmm20, %zmm16
	vpternlogq	$0xd2, %zmm8, %zmm4, %zmm20
	vpternlogq	$0xd2, %zmm25, %zmm8, %zmm4
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm8
	vmovdqa64	%zmm24, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vpternlogq	$0xd2, %zmm7, %zmm3, %zmm24
	vpternlogq	$0xd2, %zmm11, %zmm7, %zmm3
	vpternlogq	$0xd2, %zmm15, %zmm11, %zmm7
	vpternlogq	$0xd2, %zmm25, %zmm15, %zmm11
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm15
	vmovdqa64	%zmm18, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vpternlogq	$0xd2, %zmm1, %zmm22, %zmm18
	vpternlogq	$0xd2, %zmm5, %zmm1, %zmm22
	vpternlogq	$0xd2, %zmm14, %zmm5, %zmm1
	vpternlogq	$0xd2, %zmm25, %zmm14, %zmm5
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm14
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm9, %zmm0
	vpternlogq	$0xd2, %zmm17, %zmm13, %zmm9
	vpternlogq	$0xd2, %zmm21, %zmm17, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vpxorq	.Lrf_keccak_rc+8(%rip){1to8}, %zmm0, %zmm0
# Round 2
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vmovdqa64	%zmm13, %zmm27
	vmovdqa64	%zmm17, %zmm28
	vmovdqa64	%zmm21, %zmm29
	vpternlogq	$0x96, %zmm6, %zmm18, %zmm25
	vpternlogq	$0x96, %zmm10, %zmm22, %zmm26
	vpternlogq	$0x96, %zmm19, %zmm1, %zmm27
	vpternlogq	$0x96, %zmm23, %zmm5, %zmm28
	vpternlogq	$0x96, %zmm2, %zmm14, %zmm29
	vpternlogq	$0x96, %zmm12, %zmm24, %zmm25
	vpternlogq	$0x96, %zmm16, %zmm3, %zmm26
	vpternlogq	$0x96, %zmm20, %zmm7, %zmm27
	vpternlogq	$0x96, %zmm4, %zmm11, %zmm28
	vpternlogq	$0x96, %zmm8, %zmm15, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm16
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm20
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm12
	vprolq	$1, %zmm9, %zmm9
	vprolq	$6, %zmm1, %zmm1
	vprolq	$25, %zmm23, %zmm23
	vprolq	$8, %zmm15, %zmm15
	vprolq	$18, %zmm12, %zmm12
	vprolq	$62, %zmm13, %zmm13
	vprolq	$55, %zmm5, %zmm5
	vprolq	$39, %zmm2, %zmm2
	vprolq	$41, %zmm24, %zmm24
	vprolq	$2, %zmm16, %zmm16
	vprolq	$27, %zmm21, %zmm21
	vprolq	$36, %zmm18, %zmm18
	vprolq	$10, %zmm10, %zmm10
	vprolq	$15, %zmm7, %zmm7
	vprolq	$56, %zmm4, %zmm4
	vprolq	$28, %zmm17, %zmm17
	vprolq	$20, %zmm14, %zmm14
	vprolq	$3, %zmm6, %zmm6
	vprolq	$45, %zmm3, %zmm3
	vprolq	$61, %zmm20, %zmm20
	vprolq	$44, %zmm22, %zmm22
	vprolq	$43, %zmm19, %zmm19
	vprolq	$21, %zmm11, %zmm11
	vprolq	$14, %zmm8, %zmm8
	vmovdqa64	%zmm9, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm23, %zmm1, %zmm9
	vpternlogq	$0xd2, %zmm15, %zmm23, %zmm1
	vpternlogq	$0xd2, %zmm12, %zmm15, %zmm23
	vpternlogq	$0xd2, %zmm25, %zmm12, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm12
	vmovdqa64	%zmm13, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm5, %zmm13
	vpternlogq	$0xd2, %zmm24, %zmm2, %zmm5
	vpternlogq	$0xd2, %zmm16, %zmm24, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm16, %zmm24
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm16
	vmovdqa64	%zmm21, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm18, %zmm21
	vpternlogq	$0xd2, %zmm7, %zmm10, %zmm18
	vpternlogq	$0xd2, %zmm4, %zmm7, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm7
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vmovdqa64	%zmm17, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vpternlogq	$0xd2, %zmm6, %zmm14, %zmm17
	vpternlogq	$0xd2, %zmm3, %zmm6, %zmm14
	vpternlogq	$0xd2, %zmm20, %zmm3, %zmm6
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vpternlogq	$0xd2, %zmm19, %zmm22, %zmm0
	vpternlogq	$0xd2, %zmm11, %zmm19, %zmm22
	vpternlogq	$0xd2, %zmm8, %zmm11, %zmm19
	vpternlogq	$0xd2, %zmm25, %zmm8, %zmm11
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm8
	vpxorq	.Lrf_keccak_rc+16(%rip){1to8}, %zmm0, %zmm0
# Round 3
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vmovdqa64	%zmm19, %zmm27
	vmovdqa64	%zmm11, %zmm28
	vmovdqa64	%zmm8, %zmm29
	vpternlogq	$0x96, %zmm9, %zmm17, %zmm25
	vpternlogq	$0x96, %zmm1, %zmm14, %zmm26
	vpternlogq	$0x96, %zmm23, %zmm6, %zmm27
	vpternlogq	$0x96, %zmm15, %zmm3, %zmm28
	vpternlogq	$0x96, %zmm12, %zmm20, %zmm29
	vpternlogq	$0x96, %zmm13, %zmm21, %zmm25
	vpternlogq	$0x96, %zmm5, %zmm18, %zmm26
	vpternlogq	$0x96, %zmm2, %zmm10, %zmm27
	vpternlogq	$0x96, %zmm24, %zmm7, %zmm28
	vpternlogq	$0x96, %zmm16, %zmm4, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm5
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm24, %zmm24
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm13
	vprolq	$1, %zmm22, %zmm22
	vprolq	$6, %zmm6, %zmm6
	vprolq	$25, %zmm15, %zmm15
	vprolq	$8, %zmm4, %zmm4
	vprolq	$18, %zmm13, %zmm13
	vprolq	$62, %zmm19, %zmm19
	vprolq	$55, %zmm3, %zmm3
	vprolq	$39, %zmm12, %zmm12
	vprolq	$41, %zmm21, %zmm21
	vprolq	$2, %zmm5, %zmm5
	vprolq	$27, %zmm8, %zmm8
	vprolq	$36, %zmm17, %zmm17
	vprolq	$10, %zmm1, %zmm1
	vprolq	$15, %zmm10, %zmm10
	vprolq	$56, %zmm24, %zmm24
	vprolq	$28, %zmm11, %zmm11
	vprolq	$20, %zmm20, %zmm20
	vprolq	$3, %zmm9, %zmm9
	vprolq	$45, %zmm18, %zmm18
	vprolq	$61, %zmm2, %zmm2
	vprolq	$44, %zmm14, %zmm14
	vprolq	$43, %zmm23, %zmm23
	vprolq	$21, %zmm7, %zmm7
	vprolq	$14, %zmm16, %zmm16
	vmovdqa64	%zmm22, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm15, %zmm6, %zmm22
	vpternlogq	$0xd2, %zmm4, %zmm15, %zmm6
	vpternlogq	$0xd2, %zmm13, %zmm4, %zmm15
	vpternlogq	$0xd2, %zmm25, %zmm13, %zmm4
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm13
	vmovdqa64	%zmm19, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm3, %zmm19
	vpternlogq	$0xd2, %zmm21, %zmm12, %zmm3
	vpternlogq	$0xd2, %zmm5, %zmm21, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm5, %zmm21
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm5
	vmovdqa64	%zmm8, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vpternlogq	$0xd2, %zmm1, %zmm17, %zmm8
	vpternlogq	$0xd2, %zmm10, %zmm1, %zmm17
	vpternlogq	$0xd2, %zmm24, %zmm10, %zmm1
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm10
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vmovdqa64	%zmm11, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vpternlogq	$0xd2, %zmm9, %zmm20, %zmm11
	vpternlogq	$0xd2, %zmm18, %zmm9, %zmm20
	vpternlogq	$0xd2, %zmm2, %zmm18, %zmm9
	vpternlogq	$0xd2, %zmm25, %zmm2, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm2
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vpternlogq	$0xd2, %zmm23, %zmm14, %zmm0
	vpternlogq	$0xd2, %zmm7, %zmm23, %zmm14
	vpternlogq	$0xd2, %zmm16, %zmm7, %zmm23
	vpternlogq	$0xd2, %zmm25, %zmm16, %zmm7
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm16
	vpxorq	.Lrf_keccak_rc+24(%rip){1to8}, %zmm0, %zmm0
# Round 4
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vmovdqa64	%zmm23, %zmm27
	vmovdqa64	%zmm7, %zmm28
	vmovdqa64	%zmm16, %zmm29
	vpternlogq	$0x96, %zmm22, %zmm11, %zmm25
	vpternlogq	$0x96, %zmm6, %zmm20, %zmm26
	vpternlogq	$0x96, %zmm15, %zmm9, %zmm27
	vpternlogq	$0x96, %zmm4, %zmm18, %zmm28
	vpternlogq	$0x96, %zmm13, %zmm2, %zmm29
	vpternlogq	$0x96, %zmm19, %zmm8, %zmm25
	vpternlogq	$0x96, %zmm3, %zmm17, %zmm26
	vpternlogq	$0x96, %zmm12, %zmm1, %zmm27
	vpternlogq	$0x96, %zmm21, %zmm10, %zmm28
	vpternlogq	$0x96, %zmm5, %zmm24, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm3
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm12
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm19
	vprolq	$1, %zmm14, %zmm14
	vprolq	$6, %zmm9, %zmm9
	vprolq	$25, %zmm4, %zmm4
	vprolq	$8, %zmm24, %zmm24
	vprolq	$18, %zmm19, %zmm19
	vprolq	$62, %zmm23, %zmm23
	vprolq	$55, %zmm18, %zmm18
	vprolq	$39, %zmm13, %zmm13
	vprolq	$41, %zmm8, %zmm8
	vprolq	$2, %zmm3, %zmm3
	vprolq	$27, %zmm16, %zmm16
	vprolq	$36, %zmm11, %zmm11
	vprolq	$10, %zmm6, %zmm6
	vprolq	$15, %zmm1, %zmm1
	vprolq	$56, %zmm21, %zmm21
	vprolq	$28, %zmm7, %zmm7
	vprolq	$20, %zmm2, %zmm2
	vprolq	$3, %zmm22, %zmm22
	vprolq	$45, %zmm17, %zmm17
	vprolq	$61, %zmm12, %zmm12
	vprolq	$44, %zmm20, %zmm20
	vprolq	$43, %zmm15, %zmm15
	vprolq	$21, %zmm10, %zmm10
	vprolq	$14, %zmm5, %zmm5
	vmovdqa64	%zmm14, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm4, %zmm9, %zmm14
	vpternlogq	$0xd2, %zmm24, %zmm4, %zmm9
	vpternlogq	$0xd2, %zmm19, %zmm24, %zmm4
	vpternlogq	$0xd2, %zmm25, %zmm19, %zmm24
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm19
	vmovdqa64	%zmm23, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm18, %zmm23
	vpternlogq	$0xd2, %zmm8, %zmm13, %zmm18
	vpternlogq	$0xd2, %zmm3, %zmm8, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm3, %zmm8
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm3
	vmovdqa64	%zmm16, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vpternlogq	$0xd2, %zmm6, %zmm11, %zmm16
	vpternlogq	$0xd2, %zmm1, %zmm6, %zmm11
	vpternlogq	$0xd2, %zmm21, %zmm1, %zmm6
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm1
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vmovdqa64	%zmm7, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vpternlogq	$0xd2, %zmm22, %zmm2, %zmm7
	vpternlogq	$0xd2, %zmm17, %zmm22, %zmm2
	vpternlogq	$0xd2, %zmm12, %zmm17, %zmm22
	vpternlogq	$0xd2, %zmm25, %zmm12, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm12
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vpternlogq	$0xd2, %zmm15, %zmm20, %zmm0
	vpternlogq	$0xd2, %zmm10, %zmm15, %zmm20
	vpternlogq	$0xd2, %zmm5, %zmm10, %zmm15
	vpternlogq	$0xd2, %zmm25, %zmm5, %zmm10
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm5
	vpxorq	.Lrf_keccak_rc+32(%rip){1to8}, %zmm0, %zmm0
# Round 5
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vmovdqa64	%zmm15, %zmm27
	vmovdqa64	%zmm10, %zmm28
	vmovdqa64	%zmm5, %zmm29
	vpternlogq	$0x96, %zmm14, %zmm7, %zmm25
	vpternlogq	$0x96, %zmm9, %zmm2, %zmm26
	vpternlogq	$0x96, %zmm4, %zmm22, %zmm27
	vpternlogq	$0x96, %zmm24, %zmm17, %zmm28
	vpternlogq	$0x96, %zmm19, %zmm12, %zmm29
	vpternlogq	$0x96, %zmm23, %zmm16, %zmm25
	vpternlogq	$0x96, %zmm18, %zmm11, %zmm26
	vpternlogq	$0x96, %zmm13, %zmm6, %zmm27
	vpternlogq	$0x96, %zmm8, %zmm1, %zmm28
	vpternlogq	$0x96, %zmm3, %zmm21, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm18
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm13
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm23
	vprolq	$1, %zmm20, %zmm20
	vprolq	$6, %zmm22, %zmm22
	vprolq	$25, %zmm24, %zmm24
	vprolq	$8, %zmm21, %zmm21
	vprolq	$18, %zmm23, %zmm23
	vprolq	$62, %zmm15, %zmm15
	vprolq	$55, %zmm17, %zmm17
	vprolq	$39, %zmm19, %zmm19
	vprolq	$41, %zmm16, %zmm16
	vprolq	$2, %zmm18, %zmm18
	vprolq	$27, %zmm5, %zmm5
	vprolq	$36, %zmm7, %zmm7
	vprolq	$10, %zmm9, %zmm9
	vprolq	$15, %zmm6, %zmm6
	vprolq	$56, %zmm8, %zmm8
	vprolq	$28, %zmm10, %zmm10
	vprolq	$20, %zmm12, %zmm12
	vprolq	$3, %zmm14, %zmm14
	vprolq	$45, %zmm11, %zmm11
	vprolq	$61, %zmm13, %zmm13
	vprolq	$44, %zmm2, %zmm2
	vprolq	$43, %zmm4, %zmm4
	vprolq	$21, %zmm1, %zmm1
	vprolq	$14, %zmm3, %zmm3
	vmovdqa64	%zmm20, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vpternlogq	$0xd2, %zmm24, %zmm22, %zmm20
	vpternlogq	$0xd2, %zmm21, %zmm24, %zmm22
	vpternlogq	$0xd2, %zmm23, %zmm21, %zmm24
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm21
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vmovdqa64	%zmm15, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vpternlogq	$0xd2, %zmm19, %zmm17, %zmm15
	vpternlogq	$0xd2, %zmm16, %zmm19, %zmm17
	vpternlogq	$0xd2, %zmm18, %zmm16, %zmm19
	vpternlogq	$0xd2, %zmm25, %zmm18, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm18
	vmovdqa64	%zmm5, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm9, %zmm7, %zmm5
	vpternlogq	$0xd2, %zmm6, %zmm9, %zmm7
	vpternlogq	$0xd2, %zmm8, %zmm6, %zmm9
	vpternlogq	$0xd2, %zmm25, %zmm8, %zmm6
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm8
	vmovdqa64	%zmm10, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm12, %zmm10
	vpternlogq	$0xd2, %zmm11, %zmm14, %zmm12
	vpternlogq	$0xd2, %zmm13, %zmm11, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm13, %zmm11
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm13
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vpternlogq	$0xd2, %zmm4, %zmm2, %zmm0
	vpternlogq	$0xd2, %zmm1, %zmm4, %zmm2
	vpternlogq	$0xd2, %zmm3, %zmm1, %zmm4
	vpternlogq	$0xd2, %zmm25, %zmm3, %zmm1
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm3
	vpxorq	.Lrf_keccak_rc+40(%rip){1to8}, %zmm0, %zmm0
# Round 6
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vmovdqa64	%zmm4, %zmm27
	vmovdqa64	%zmm1, %zmm28
	vmovdqa64	%zmm3, %zmm29
	vpternlogq	$0x96, %zmm20, %zmm10, %zmm25
	vpternlogq	$0x96, %zmm22, %zmm12, %zmm26
	vpternlogq	$0x96, %zmm24, %zmm14, %zmm27
	vpternlogq	$0x96, %zmm21, %zmm11, %zmm28
	vpternlogq	$0x96, %zmm23, %zmm13, %zmm29
	vpternlogq	$0x96, %zmm15, %zmm5, %zmm25
	vpternlogq	$0x96, %zmm17, %zmm7, %zmm26
	vpternlogq	$0x96, %zmm19, %zmm9, %zmm27
	vpternlogq	$0x96, %zmm16, %zmm6, %zmm28
	vpternlogq	$0x96, %zmm18, %zmm8, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm17
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm19
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm15
	vprolq	$1, %zmm2, %zmm2
	vprolq	$6, %zmm14, %zmm14
	vprolq	$25, %zmm21, %zmm21
	vprolq	$8, %zmm8, %zmm8
	vprolq	$18, %zmm15, %zmm15
	vprolq	$62, %zmm4, %zmm4
	vprolq	$55, %zmm11, %zmm11
	vprolq	$39, %zmm23, %zmm23
	vprolq	$41, %zmm5, %zmm5
	vprolq	$2, %zmm17, %zmm17
	vprolq	$27, %zmm3, %zmm3
	vprolq	$36, %zmm10, %zmm10
	vprolq	$10, %zmm22, %zmm22
	vprolq	$15, %zmm9, %zmm9
	vprolq	$56, %zmm16, %zmm16
	vprolq	$28, %zmm1, %zmm1
	vprolq	$20, %zmm13, %zmm13
	vprolq	$3, %zmm20, %zmm20
	vprolq	$45, %zmm7, %zmm7
	vprolq	$61, %zmm19, %zmm19
	vprolq	$44, %zmm12, %zmm12
	vprolq	$43, %zmm24, %zmm24
	vprolq	$21, %zmm6, %zmm6
	vprolq	$14, %zmm18, %zmm18
	vmovdqa64	%zmm2, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vpternlogq	$0xd2, %zmm21, %zmm14, %zmm2
	vpternlogq	$0xd2, %zmm8, %zmm21, %zmm14
	vpternlogq	$0xd2, %zmm15, %zmm8, %zmm21
	vpternlogq	$0xd2, %zmm25, %zmm15, %zmm8
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm15
	vmovdqa64	%zmm4, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vpternlogq	$0xd2, %zmm23, %zmm11, %zmm4
	vpternlogq	$0xd2, %zmm5, %zmm23, %zmm11
	vpternlogq	$0xd2, %zmm17, %zmm5, %zmm23
	vpternlogq	$0xd2, %zmm25, %zmm17, %zmm5
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm17
	vmovdqa64	%zmm3, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0xd2, %zmm22, %zmm10, %zmm3
	vpternlogq	$0xd2, %zmm9, %zmm22, %zmm10
	vpternlogq	$0xd2, %zmm16, %zmm9, %zmm22
	vpternlogq	$0xd2, %zmm25, %zmm16, %zmm9
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm16
	vmovdqa64	%zmm1, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vpternlogq	$0xd2, %zmm20, %zmm13, %zmm1
	vpternlogq	$0xd2, %zmm7, %zmm20, %zmm13
	vpternlogq	$0xd2, %zmm19, %zmm7, %zmm20
	vpternlogq	$0xd2, %zmm25, %zmm19, %zmm7
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm19
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vpternlogq	$0xd2, %zmm24, %zmm12, %zmm0
	vpternlogq	$0xd2, %zmm6, %zmm24, %zmm12
	vpternlogq	$0xd2, %zmm18, %zmm6, %zmm24
	vpternlogq	$0xd2, %zmm25, %zmm18, %zmm6
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm18
	vpxorq	.Lrf_keccak_rc+48(%rip){1to8}, %zmm0, %zmm0
# Round 7
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vmovdqa64	%zmm24, %zmm27
	vmovdqa64	%zmm6, %zmm28
	vmovdqa64	%zmm18, %zmm29
	vpternlogq	$0x96, %zmm2, %zmm1, %zmm25
	vpternlogq	$0x96, %zmm14, %zmm13, %zmm26
	vpternlogq	$0x96, %zmm21, %zmm20, %zmm27
	vpternlogq	$0x96, %zmm8, %zmm7, %zmm28
	vpternlogq	$0x96, %zmm15, %zmm19, %zmm29
	vpternlogq	$0x96, %zmm4, %zmm3, %zmm25
	vpternlogq	$0x96, %zmm11, %zmm10, %zmm26
	vpternlogq	$0x96, %zmm23, %zmm22, %zmm27
	vpternlogq	$0x96, %zmm5, %zmm9, %zmm28
	vpternlogq	$0x96, %zmm17, %zmm16, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm11
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm23
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm4
	vprolq	$1, %zmm12, %zmm12
	vprolq	$6, %zmm20, %zmm20
	vprolq	$25, %zmm8, %zmm8
	vprolq	$8, %zmm16, %zmm16
	vprolq	$18, %zmm4, %zmm4
	vprolq	$62, %zmm24, %zmm24
	vprolq	$55, %zmm7, %zmm7
	vprolq	$39, %zmm15, %zmm15
	vprolq	$41, %zmm3, %zmm3
	vprolq	$2, %zmm11, %zmm11
	vprolq	$27, %zmm18, %zmm18
	vprolq	$36, %zmm1, %zmm1
	vprolq	$10, %zmm14, %zmm14
	vprolq	$15, %zmm22, %zmm22
	vprolq	$56, %zmm5, %zmm5
	vprolq	$28, %zmm6, %zmm6
	vprolq	$20, %zmm19, %zmm19
	vprolq	$3, %zmm2, %zmm2
	vprolq	$45, %zmm10, %zmm10
	vprolq	$61, %zmm23, %zmm23
	vprolq	$44, %zmm13, %zmm13
	vprolq	$43, %zmm21, %zmm21
	vprolq	$21, %zmm9, %zmm9
	vprolq	$14, %zmm17, %zmm17
	vmovdqa64	%zmm12, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vpternlogq	$0xd2, %zmm8, %zmm20, %zmm12
	vpternlogq	$0xd2, %zmm16, %zmm8, %zmm20
	vpternlogq	$0xd2, %zmm4, %zmm16, %zmm8
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vmovdqa64	%zmm24, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm15, %zmm7, %zmm24
	vpternlogq	$0xd2, %zmm3, %zmm15, %zmm7
	vpternlogq	$0xd2, %zmm11, %zmm3, %zmm15
	vpternlogq	$0xd2, %zmm25, %zmm11, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm11
	vmovdqa64	%zmm18, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm1, %zmm18
	vpternlogq	$0xd2, %zmm22, %zmm14, %zmm1
	vpternlogq	$0xd2, %zmm5, %zmm22, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm5, %zmm22
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm5
	vmovdqa64	%zmm6, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm19, %zmm6
	vpternlogq	$0xd2, %zmm10, %zmm2, %zmm19
	vpternlogq	$0xd2, %zmm23, %zmm10, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm10
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vpternlogq	$0xd2, %zmm21, %zmm13, %zmm0
	vpternlogq	$0xd2, %zmm9, %zmm21, %zmm13
	vpternlogq	$0xd2, %zmm17, %zmm9, %zmm21
	vpternlogq	$0xd2, %zmm25, %zmm17, %zmm9
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm17
	vpxorq	.Lrf_keccak_rc+56(%rip){1to8}, %zmm0, %zmm0
# Round 8
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vmovdqa64	%zmm21, %zmm27
	vmovdqa64	%zmm9, %zmm28
	vmovdqa64	%zmm17, %zmm29
	vpternlogq	$0x96, %zmm12, %zmm6, %zmm25
	vpternlogq	$0x96, %zmm20, %zmm19, %zmm26
	vpternlogq	$0x96, %zmm8, %zmm2, %zmm27
	vpternlogq	$0x96, %zmm16, %zmm10, %zmm28
	vpternlogq	$0x96, %zmm4, %zmm23, %zmm29
	vpternlogq	$0x96, %zmm24, %zmm18, %zmm25
	vpternlogq	$0x96, %zmm7, %zmm1, %zmm26
	vpternlogq	$0x96, %zmm15, %zmm14, %zmm27
	vpternlogq	$0x96, %zmm3, %zmm22, %zmm28
	vpternlogq	$0x96, %zmm11, %zmm5, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm7
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm15
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm24
	vprolq	$1, %zmm13, %zmm13
	vprolq	$6, %zmm2, %zmm2
	vprolq	$25, %zmm16, %zmm16
	vprolq	$8, %zmm5, %zmm5
	vprolq	$18, %zmm24, %zmm24
	vprolq	$62, %zmm21, %zmm21
	vprolq	$55, %zmm10, %zmm10
	vprolq	$39, %zmm4, %zmm4
	vprolq	$41, %zmm18, %zmm18
	vprolq	$2, %zmm7, %zmm7
	vprolq	$27, %zmm17, %zmm17
	vprolq	$36, %zmm6, %zmm6
	vprolq	$10, %zmm20, %zmm20
	vprolq	$15, %zmm14, %zmm14
	vprolq	$56, %zmm3, %zmm3
	vprolq	$28, %zmm9, %zmm9
	vprolq	$20, %zmm23, %zmm23
	vprolq	$3, %zmm12, %zmm12
	vprolq	$45, %zmm1, %zmm1
	vprolq	$61, %zmm15, %zmm15
	vprolq	$44, %zmm19, %zmm19
	vprolq	$43, %zmm8, %zmm8
	vprolq	$21, %zmm22, %zmm22
	vprolq	$14, %zmm11, %zmm11
	vmovdqa64	%zmm13, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vpternlogq	$0xd2, %zmm16, %zmm2, %zmm13
	vpternlogq	$0xd2, %zmm5, %zmm16, %zmm2
	vpternlogq	$0xd2, %zmm24, %zmm5, %zmm16
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm5
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vmovdqa64	%zmm21, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0xd2, %zmm4, %zmm10, %zmm21
	vpternlogq	$0xd2, %zmm18, %zmm4, %zmm10
	vpternlogq	$0xd2, %zmm7, %zmm18, %zmm4
	vpternlogq	$0xd2, %zmm25, %zmm7, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm7
	vmovdqa64	%zmm17, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm20, %zmm6, %zmm17
	vpternlogq	$0xd2, %zmm14, %zmm20, %zmm6
	vpternlogq	$0xd2, %zmm3, %zmm14, %zmm20
	vpternlogq	$0xd2, %zmm25, %zmm3, %zmm14
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm3
	vmovdqa64	%zmm9, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm23, %zmm9
	vpternlogq	$0xd2, %zmm1, %zmm12, %zmm23
	vpternlogq	$0xd2, %zmm15, %zmm1, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm15, %zmm1
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm15
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vpternlogq	$0xd2, %zmm8, %zmm19, %zmm0
	vpternlogq	$0xd2, %zmm22, %zmm8, %zmm19
	vpternlogq	$0xd2, %zmm11, %zmm22, %zmm8
	vpternlogq	$0xd2, %zmm25, %zmm11, %zmm22
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm11
	vpxorq	.Lrf_keccak_rc+64(%rip){1to8}, %zmm0, %zmm0
# Round 9
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vmovdqa64	%zmm8, %zmm27
	vmovdqa64	%zmm22, %zmm28
	vmovdqa64	%zmm11, %zmm29
	vpternlogq	$0x96, %zmm13, %zmm9, %zmm25
	vpternlogq	$0x96, %zmm2, %zmm23, %zmm26
	vpternlogq	$0x96, %zmm16, %zmm12, %zmm27
	vpternlogq	$0x96, %zmm5, %zmm1, %zmm28
	vpternlogq	$0x96, %zmm24, %zmm15, %zmm29
	vpternlogq	$0x96, %zmm21, %zmm17, %zmm25
	vpternlogq	$0x96, %zmm10, %zmm6, %zmm26
	vpternlogq	$0x96, %zmm4, %zmm20, %zmm27
	vpternlogq	$0x96, %zmm18, %zmm14, %zmm28
	vpternlogq	$0x96, %zmm7, %zmm3, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm10
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm4
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm21
	vprolq	$1, %zmm19, %zmm19
	vprolq	$6, %zmm12, %zmm12
	vprolq	$25, %zmm5, %zmm5
	vprolq	$8, %zmm3, %zmm3
	vprolq	$18, %zmm21, %zmm21
	vprolq	$62, %zmm8, %zmm8
	vprolq	$55, %zmm1, %zmm1
	vprolq	$39, %zmm24, %zmm24
	vprolq	$41, %zmm17, %zmm17
	vprolq	$2, %zmm10, %zmm10
	vprolq	$27, %zmm11, %zmm11
	vprolq	$36, %zmm9, %zmm9
	vprolq	$10, %zmm2, %zmm2
	vprolq	$15, %zmm20, %zmm20
	vprolq	$56, %zmm18, %zmm18
	vprolq	$28, %zmm22, %zmm22
	vprolq	$20, %zmm15, %zmm15
	vprolq	$3, %zmm13, %zmm13
	vprolq	$45, %zmm6, %zmm6
	vprolq	$61, %zmm4, %zmm4
	vprolq	$44, %zmm23, %zmm23
	vprolq	$43, %zmm16, %zmm16
	vprolq	$21, %zmm14, %zmm14
	vprolq	$14, %zmm7, %zmm7
	vmovdqa64	%zmm19, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vpternlogq	$0xd2, %zmm5, %zmm12, %zmm19
	vpternlogq	$0xd2, %zmm3, %zmm5, %zmm12
	vpternlogq	$0xd2, %zmm21, %zmm3, %zmm5
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vmovdqa64	%zmm8, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm24, %zmm1, %zmm8
	vpternlogq	$0xd2, %zmm17, %zmm24, %zmm1
	vpternlogq	$0xd2, %zmm10, %zmm17, %zmm24
	vpternlogq	$0xd2, %zmm25, %zmm10, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm10
	vmovdqa64	%zmm11, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm9, %zmm11
	vpternlogq	$0xd2, %zmm20, %zmm2, %zmm9
	vpternlogq	$0xd2, %zmm18, %zmm20, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm18, %zmm20
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm18
	vmovdqa64	%zmm22, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm15, %zmm22
	vpternlogq	$0xd2, %zmm6, %zmm13, %zmm15
	vpternlogq	$0xd2, %zmm4, %zmm6, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm6
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vpternlogq	$0xd2, %zmm16, %zmm23, %zmm0
	vpternlogq	$0xd2, %zmm14, %zmm16, %zmm23
	vpternlogq	$0xd2, %zmm7, %zmm14, %zmm16
	vpternlogq	$0xd2, %zmm25, %zmm7, %zmm14
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm7
	vpxorq	.Lrf_keccak_rc+72(%rip){1to8}, %zmm0, %zmm0
# Round 10
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vmovdqa64	%zmm16, %zmm27
	vmovdqa64	%zmm14, %zmm28
	vmovdqa64	%zmm7, %zmm29
	vpternlogq	$0x96, %zmm19, %zmm22, %zmm25
	vpternlogq	$0x96, %zmm12, %zmm15, %zmm26
	vpternlogq	$0x96, %zmm5, %zmm13, %zmm27
	vpternlogq	$0x96, %zmm3, %zmm6, %zmm28
	vpternlogq	$0x96, %zmm21, %zmm4, %zmm29
	vpternlogq	$0x96, %zmm8, %zmm11, %zmm25
	vpternlogq	$0x96, %zmm1, %zmm9, %zmm26
	vpternlogq	$0x96, %zmm24, %zmm2, %zmm27
	vpternlogq	$0x96, %zmm17, %zmm20, %zmm28
	vpternlogq	$0x96, %zmm10, %zmm18, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm1
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm24
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm8
	vprolq	$1, %zmm23, %zmm23
	vprolq	$6, %zmm13, %zmm13
	vprolq	$25, %zmm3, %zmm3
	vprolq	$8, %zmm18, %zmm18
	vprolq	$18, %zmm8, %zmm8
	vprolq	$62, %zmm16, %zmm16
	vprolq	$55, %zmm6, %zmm6
	vprolq	$39, %zmm21, %zmm21
	vprolq	$41, %zmm11, %zmm11
	vprolq	$2, %zmm1, %zmm1
	vprolq	$27, %zmm7, %zmm7
	vprolq	$36, %zmm22, %zmm22
	vprolq	$10, %zmm12, %zmm12
	vprolq	$15, %zmm2, %zmm2
	vprolq	$56, %zmm17, %zmm17
	vprolq	$28, %zmm14, %zmm14
	vprolq	$20, %zmm4, %zmm4
	vprolq	$3, %zmm19, %zmm19
	vprolq	$45, %zmm9, %zmm9
	vprolq	$61, %zmm24, %zmm24
	vprolq	$44, %zmm15, %zmm15
	vprolq	$43, %zmm5, %zmm5
	vprolq	$21, %zmm20, %zmm20
	vprolq	$14, %zmm10, %zmm10
	vmovdqa64	%zmm23, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vpternlogq	$0xd2, %zmm3, %zmm13, %zmm23
	vpternlogq	$0xd2, %zmm18, %zmm3, %zmm13
	vpternlogq	$0xd2, %zmm8, %zmm18, %zmm3
	vpternlogq	$0xd2, %zmm25, %zmm8, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm8
	vmovdqa64	%zmm16, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm21, %zmm6, %zmm16
	vpternlogq	$0xd2, %zmm11, %zmm21, %zmm6
	vpternlogq	$0xd2, %zmm1, %zmm11, %zmm21
	vpternlogq	$0xd2, %zmm25, %zmm1, %zmm11
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm1
	vmovdqa64	%zmm7, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm22, %zmm7
	vpternlogq	$0xd2, %zmm2, %zmm12, %zmm22
	vpternlogq	$0xd2, %zmm17, %zmm2, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm17, %zmm2
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm17
	vmovdqa64	%zmm14, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vpternlogq	$0xd2, %zmm19, %zmm4, %zmm14
	vpternlogq	$0xd2, %zmm9, %zmm19, %zmm4
	vpternlogq	$0xd2, %zmm24, %zmm9, %zmm19
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm9
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vpternlogq	$0xd2, %zmm5, %zmm15, %zmm0
	vpternlogq	$0xd2, %zmm20, %zmm5, %zmm15
	vpternlogq	$0xd2, %zmm10, %zmm20, %zmm5
	vpternlogq	$0xd2, %zmm25, %zmm10, %zmm20
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm10
	vpxorq	.Lrf_keccak_rc+80(%rip){1to8}, %zmm0, %zmm0
# Round 11
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vmovdqa64	%zmm5, %zmm27
	vmovdqa64	%zmm20, %zmm28
	vmovdqa64	%zmm10, %zmm29
	vpternlogq	$0x96, %zmm23, %zmm14, %zmm25
	vpternlogq	$0x96, %zmm13, %zmm4, %zmm26
	vpternlogq	$0x96, %zmm3, %zmm19, %zmm27
	vpternlogq	$0x96, %zmm18, %zmm9, %zmm28
	vpternlogq	$0x96, %zmm8, %zmm24, %zmm29
	vpternlogq	$0x96, %zmm16, %zmm7, %zmm25
	vpternlogq	$0x96, %zmm6, %zmm22, %zmm26
	vpternlogq	$0x96, %zmm21, %zmm12, %zmm27
	vpternlogq	$0x96, %zmm11, %zmm2, %zmm28
	vpternlogq	$0x96, %zmm1, %zmm17, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm6
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm21
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm16
	vprolq	$1, %zmm15, %zmm15
	vprolq	$6, %zmm19, %zmm19
	vprolq	$25, %zmm18, %zmm18
	vprolq	$8, %zmm17, %zmm17
	vprolq	$18, %zmm16, %zmm16
	vprolq	$62, %zmm5, %zmm5
	vprolq	$55, %zmm9, %zmm9
	vprolq	$39, %zmm8, %zmm8
	vprolq	$41, %zmm7, %zmm7
	vprolq	$2, %zmm6, %zmm6
	vprolq	$27, %zmm10, %zmm10
	vprolq	$36, %zmm14, %zmm14
	vprolq	$10, %zmm13, %zmm13
	vprolq	$15, %zmm12, %zmm12
	vprolq	$56, %zmm11, %zmm11
	vprolq	$28, %zmm20, %zmm20
	vprolq	$20, %zmm24, %zmm24
	vprolq	$3, %zmm23, %zmm23
	vprolq	$45, %zmm22, %zmm22
	vprolq	$61, %zmm21, %zmm21
	vprolq	$44, %zmm4, %zmm4
	vprolq	$43, %zmm3, %zmm3
	vprolq	$21, %zmm2, %zmm2
	vprolq	$14, %zmm1, %zmm1
	vmovdqa64	%zmm15, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vpternlogq	$0xd2, %zmm18, %zmm19, %zmm15
	vpternlogq	$0xd2, %zmm17, %zmm18, %zmm19
	vpternlogq	$0xd2, %zmm16, %zmm17, %zmm18
	vpternlogq	$0xd2, %zmm25, %zmm16, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm16
	vmovdqa64	%zmm5, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm8, %zmm9, %zmm5
	vpternlogq	$0xd2, %zmm7, %zmm8, %zmm9
	vpternlogq	$0xd2, %zmm6, %zmm7, %zmm8
	vpternlogq	$0xd2, %zmm25, %zmm6, %zmm7
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm6
	vmovdqa64	%zmm10, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm14, %zmm10
	vpternlogq	$0xd2, %zmm12, %zmm13, %zmm14
	vpternlogq	$0xd2, %zmm11, %zmm12, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm11, %zmm12
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm11
	vmovdqa64	%zmm20, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vpternlogq	$0xd2, %zmm23, %zmm24, %zmm20
	vpternlogq	$0xd2, %zmm22, %zmm23, %zmm24
	vpternlogq	$0xd2, %zmm21, %zmm22, %zmm23
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm22
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vpternlogq	$0xd2, %zmm3, %zmm4, %zmm0
	vpternlogq	$0xd2, %zmm2, %zmm3, %zmm4
	vpternlogq	$0xd2, %zmm1, %zmm2, %zmm3
	vpternlogq	$0xd2, %zmm25, %zmm1, %zmm2
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm1
	vpxorq	.Lrf_keccak_rc+88(%rip){1to8}, %zmm0, %zmm0
# Round 12
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vmovdqa64	%zmm3, %zmm27
	vmovdqa64	%zmm2, %zmm28
	vmovdqa64	%zmm1, %zmm29
	vpternlogq	$0x96, %zmm15, %zmm20, %zmm25
	vpternlogq	$0x96, %zmm19, %zmm24, %zmm26
	vpternlogq	$0x96, %zmm18, %zmm23, %zmm27
	vpternlogq	$0x96, %zmm17, %zmm22, %zmm28
	vpternlogq	$0x96, %zmm16, %zmm21, %zmm29
	vpternlogq	$0x96, %zmm5, %zmm10, %zmm25
	vpternlogq	$0x96, %zmm9, %zmm14, %zmm26
	vpternlogq	$0x96, %zmm8, %zmm13, %zmm27
	vpternlogq	$0x96, %zmm7, %zmm12, %zmm28
	vpternlogq	$0x96, %zmm6, %zmm11, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm9
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm8
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm5
	vprolq	$1, %zmm4, %zmm4
	vprolq	$6, %zmm23, %zmm23
	vprolq	$25, %zmm17, %zmm17
	vprolq	$8, %zmm11, %zmm11
	vprolq	$18, %zmm5, %zmm5
	vprolq	$62, %zmm3, %zmm3
	vprolq	$55, %zmm22, %zmm22
	vprolq	$39, %zmm16, %zmm16
	vprolq	$41, %zmm10, %zmm10
	vprolq	$2, %zmm9, %zmm9
	vprolq	$27, %zmm1, %zmm1
	vprolq	$36, %zmm20, %zmm20
	vprolq	$10, %zmm19, %zmm19
	vprolq	$15, %zmm13, %zmm13
	vprolq	$56, %zmm7, %zmm7
	vprolq	$28, %zmm2, %zmm2
	vprolq	$20, %zmm21, %zmm21
	vprolq	$3, %zmm15, %zmm15
	vprolq	$45, %zmm14, %zmm14
	vprolq	$61, %zmm8, %zmm8
	vprolq	$44, %zmm24, %zmm24
	vprolq	$43, %zmm18, %zmm18
	vprolq	$21, %zmm12, %zmm12
	vprolq	$14, %zmm6, %zmm6
	vmovdqa64	%zmm4, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vpternlogq	$0xd2, %zmm17, %zmm23, %zmm4
	vpternlogq	$0xd2, %zmm11, %zmm17, %zmm23
	vpternlogq	$0xd2, %zmm5, %zmm11, %zmm17
	vpternlogq	$0xd2, %zmm25, %zmm5, %zmm11
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm5
	vmovdqa64	%zmm3, %zmm25
	vmovdqa64	%zmm22, %zmm26
	vpternlogq	$0xd2, %zmm16, %zmm22, %zmm3
	vpternlogq	$0xd2, %zmm10, %zmm16, %zmm22
	vpternlogq	$0xd2, %zmm9, %zmm10, %zmm16
	vpternlogq	$0xd2, %zmm25, %zmm9, %zmm10
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm9
	vmovdqa64	%zmm1, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vpternlogq	$0xd2, %zmm19, %zmm20, %zmm1
	vpternlogq	$0xd2, %zmm13, %zmm19, %zmm20
	vpternlogq	$0xd2, %zmm7, %zmm13, %zmm19
	vpternlogq	$0xd2, %zmm25, %zmm7, %zmm13
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm7
	vmovdqa64	%zmm2, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vpternlogq	$0xd2, %zmm15, %zmm21, %zmm2
	vpternlogq	$0xd2, %zmm14, %zmm15, %zmm21
	vpternlogq	$0xd2, %zmm8, %zmm14, %zmm15
	vpternlogq	$0xd2, %zmm25, %zmm8, %zmm14
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm8
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vpternlogq	$0xd2, %zmm18, %zmm24, %zmm0
	vpternlogq	$0xd2, %zmm12, %zmm18, %zmm24
	vpternlogq	$0xd2, %zmm6, %zmm12, %zmm18
	vpternlogq	$0xd2, %zmm25, %zmm6, %zmm12
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm6
	vpxorq	.Lrf_keccak_rc+96(%rip){1to8}, %zmm0, %zmm0
# Round 13
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vmovdqa64	%zmm18, %zmm27
	vmovdqa64	%zmm12, %zmm28
	vmovdqa64	%zmm6, %zmm29
	vpternlogq	$0x96, %zmm4, %zmm2, %zmm25
	vpternlogq	$0x96, %zmm23, %zmm21, %zmm26
	vpternlogq	$0x96, %zmm17, %zmm15, %zmm27
	vpternlogq	$0x96, %zmm11, %zmm14, %zmm28
	vpternlogq	$0x96, %zmm5, %zmm8, %zmm29
	vpternlogq	$0x96, %zmm3, %zmm1, %zmm25
	vpternlogq	$0x96, %zmm22, %zmm20, %zmm26
	vpternlogq	$0x96, %zmm16, %zmm19, %zmm27
	vpternlogq	$0x96, %zmm10, %zmm13, %zmm28
	vpternlogq	$0x96, %zmm9, %zmm7, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm22
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm16
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm3
	vprolq	$1, %zmm24, %zmm24
	vprolq	$6, %zmm15, %zmm15
	vprolq	$25, %zmm11, %zmm11
	vprolq	$8, %zmm7, %zmm7
	vprolq	$18, %zmm3, %zmm3
	vprolq	$62, %zmm18, %zmm18
	vprolq	$55, %zmm14, %zmm14
	vprolq	$39, %zmm5, %zmm5
	vprolq	$41, %zmm1, %zmm1
	vprolq	$2, %zmm22, %zmm22
	vprolq	$27, %zmm6, %zmm6
	vprolq	$36, %zmm2, %zmm2
	vprolq	$10, %zmm23, %zmm23
	vprolq	$15, %zmm19, %zmm19
	vprolq	$56, %zmm10, %zmm10
	vprolq	$28, %zmm12, %zmm12
	vprolq	$20, %zmm8, %zmm8
	vprolq	$3, %zmm4, %zmm4
	vprolq	$45, %zmm20, %zmm20
	vprolq	$61, %zmm16, %zmm16
	vprolq	$44, %zmm21, %zmm21
	vprolq	$43, %zmm17, %zmm17
	vprolq	$21, %zmm13, %zmm13
	vprolq	$14, %zmm9, %zmm9
	vmovdqa64	%zmm24, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm15, %zmm24
	vpternlogq	$0xd2, %zmm7, %zmm11, %zmm15
	vpternlogq	$0xd2, %zmm3, %zmm7, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm3, %zmm7
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm3
	vmovdqa64	%zmm18, %zmm25
	vmovdqa64	%zmm14, %zmm26
	vpternlogq	$0xd2, %zmm5, %zmm14, %zmm18
	vpternlogq	$0xd2, %zmm1, %zmm5, %zmm14
	vpternlogq	$0xd2, %zmm22, %zmm1, %zmm5
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm1
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vmovdqa64	%zmm6, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vpternlogq	$0xd2, %zmm23, %zmm2, %zmm6
	vpternlogq	$0xd2, %zmm19, %zmm23, %zmm2
	vpternlogq	$0xd2, %zmm10, %zmm19, %zmm23
	vpternlogq	$0xd2, %zmm25, %zmm10, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm10
	vmovdqa64	%zmm12, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm4, %zmm8, %zmm12
	vpternlogq	$0xd2, %zmm20, %zmm4, %zmm8
	vpternlogq	$0xd2, %zmm16, %zmm20, %zmm4
	vpternlogq	$0xd2, %zmm25, %zmm16, %zmm20
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm16
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vpternlogq	$0xd2, %zmm17, %zmm21, %zmm0
	vpternlogq	$0xd2, %zmm13, %zmm17, %zmm21
	vpternlogq	$0xd2, %zmm9, %zmm13, %zmm17
	vpternlogq	$0xd2, %zmm25, %zmm9, %zmm13
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm9
	vpxorq	.Lrf_keccak_rc+104(%rip){1to8}, %zmm0, %zmm0
# Round 14
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vmovdqa64	%zmm17, %zmm27
	vmovdqa64	%zmm13, %zmm28
	vmovdqa64	%zmm9, %zmm29
	vpternlogq	$0x96, %zmm24, %zmm12, %zmm25
	vpternlogq	$0x96, %zmm15, %zmm8, %zmm26
	vpternlogq	$0x96, %zmm11, %zmm4, %zmm27
	vpternlogq	$0x96, %zmm7, %zmm20, %zmm28
	vpternlogq	$0x96, %zmm3, %zmm16, %zmm29
	vpternlogq	$0x96, %zmm18, %zmm6, %zmm25
	vpternlogq	$0x96, %zmm14, %zmm2, %zmm26
	vpternlogq	$0x96, %zmm5, %zmm23, %zmm27
	vpternlogq	$0x96, %zmm1, %zmm19, %zmm28
	vpternlogq	$0x96, %zmm22, %zmm10, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm14
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm5
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm18
	vprolq	$1, %zmm21, %zmm21
	vprolq	$6, %zmm4, %zmm4
	vprolq	$25, %zmm7, %zmm7
	vprolq	$8, %zmm10, %zmm10
	vprolq	$18, %zmm18, %zmm18
	vprolq	$62, %zmm17, %zmm17
	vprolq	$55, %zmm20, %zmm20
	vprolq	$39, %zmm3, %zmm3
	vprolq	$41, %zmm6, %zmm6
	vprolq	$2, %zmm14, %zmm14
	vprolq	$27, %zmm9, %zmm9
	vprolq	$36, %zmm12, %zmm12
	vprolq	$10, %zmm15, %zmm15
	vprolq	$15, %zmm23, %zmm23
	vprolq	$56, %zmm1, %zmm1
	vprolq	$28, %zmm13, %zmm13
	vprolq	$20, %zmm16, %zmm16
	vprolq	$3, %zmm24, %zmm24
	vprolq	$45, %zmm2, %zmm2
	vprolq	$61, %zmm5, %zmm5
	vprolq	$44, %zmm8, %zmm8
	vprolq	$43, %zmm11, %zmm11
	vprolq	$21, %zmm19, %zmm19
	vprolq	$14, %zmm22, %zmm22
	vmovdqa64	%zmm21, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vpternlogq	$0xd2, %zmm7, %zmm4, %zmm21
	vpternlogq	$0xd2, %zmm10, %zmm7, %zmm4
	vpternlogq	$0xd2, %zmm18, %zmm10, %zmm7
	vpternlogq	$0xd2, %zmm25, %zmm18, %zmm10
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm18
	vmovdqa64	%zmm17, %zmm25
	vmovdqa64	%zmm20, %zmm26
	vpternlogq	$0xd2, %zmm3, %zmm20, %zmm17
	vpternlogq	$0xd2, %zmm6, %zmm3, %zmm20
	vpternlogq	$0xd2, %zmm14, %zmm6, %zmm3
	vpternlogq	$0xd2, %zmm25, %zmm14, %zmm6
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm14
	vmovdqa64	%zmm9, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vpternlogq	$0xd2, %zmm15, %zmm12, %zmm9
	vpternlogq	$0xd2, %zmm23, %zmm15, %zmm12
	vpternlogq	$0xd2, %zmm1, %zmm23, %zmm15
	vpternlogq	$0xd2, %zmm25, %zmm1, %zmm23
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm1
	vmovdqa64	%zmm13, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vpternlogq	$0xd2, %zmm24, %zmm16, %zmm13
	vpternlogq	$0xd2, %zmm2, %zmm24, %zmm16
	vpternlogq	$0xd2, %zmm5, %zmm2, %zmm24
	vpternlogq	$0xd2, %zmm25, %zmm5, %zmm2
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm5
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm8, %zmm0
	vpternlogq	$0xd2, %zmm19, %zmm11, %zmm8
	vpternlogq	$0xd2, %zmm22, %zmm19, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vpxorq	.Lrf_keccak_rc+112(%rip){1to8}, %zmm0, %zmm0
# Round 15
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vmovdqa64	%zmm11, %zmm27
	vmovdqa64	%zmm19, %zmm28
	vmovdqa64	%zmm22, %zmm29
	vpternlogq	$0x96, %zmm21, %zmm13, %zmm25
	vpternlogq	$0x96, %zmm4, %zmm16, %zmm26
	vpternlogq	$0x96, %zmm7, %zmm24, %zmm27
	vpternlogq	$0x96, %zmm10, %zmm2, %zmm28
	vpternlogq	$0x96, %zmm18, %zmm5, %zmm29
	vpternlogq	$0x96, %zmm17, %zmm9, %zmm25
	vpternlogq	$0x96, %zmm20, %zmm12, %zmm26
	vpternlogq	$0x96, %zmm3, %zmm15, %zmm27
	vpternlogq	$0x96, %zmm6, %zmm23, %zmm28
	vpternlogq	$0x96, %zmm14, %zmm1, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm20
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm3
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm17
	vprolq	$1, %zmm8, %zmm8
	vprolq	$6, %zmm24, %zmm24
	vprolq	$25, %zmm10, %zmm10
	vprolq	$8, %zmm1, %zmm1
	vprolq	$18, %zmm17, %zmm17
	vprolq	$62, %zmm11, %zmm11
	vprolq	$55, %zmm2, %zmm2
	vprolq	$39, %zmm18, %zmm18
	vprolq	$41, %zmm9, %zmm9
	vprolq	$2, %zmm20, %zmm20
	vprolq	$27, %zmm22, %zmm22
	vprolq	$36, %zmm13, %zmm13
	vprolq	$10, %zmm4, %zmm4
	vprolq	$15, %zmm15, %zmm15
	vprolq	$56, %zmm6, %zmm6
	vprolq	$28, %zmm19, %zmm19
	vprolq	$20, %zmm5, %zmm5
	vprolq	$3, %zmm21, %zmm21
	vprolq	$45, %zmm12, %zmm12
	vprolq	$61, %zmm3, %zmm3
	vprolq	$44, %zmm16, %zmm16
	vprolq	$43, %zmm7, %zmm7
	vprolq	$21, %zmm23, %zmm23
	vprolq	$14, %zmm14, %zmm14
	vmovdqa64	%zmm8, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm24, %zmm8
	vpternlogq	$0xd2, %zmm1, %zmm10, %zmm24
	vpternlogq	$0xd2, %zmm17, %zmm1, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm17, %zmm1
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm17
	vmovdqa64	%zmm11, %zmm25
	vmovdqa64	%zmm2, %zmm26
	vpternlogq	$0xd2, %zmm18, %zmm2, %zmm11
	vpternlogq	$0xd2, %zmm9, %zmm18, %zmm2
	vpternlogq	$0xd2, %zmm20, %zmm9, %zmm18
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm9
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vmovdqa64	%zmm22, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vpternlogq	$0xd2, %zmm4, %zmm13, %zmm22
	vpternlogq	$0xd2, %zmm15, %zmm4, %zmm13
	vpternlogq	$0xd2, %zmm6, %zmm15, %zmm4
	vpternlogq	$0xd2, %zmm25, %zmm6, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm6
	vmovdqa64	%zmm19, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm21, %zmm5, %zmm19
	vpternlogq	$0xd2, %zmm12, %zmm21, %zmm5
	vpternlogq	$0xd2, %zmm3, %zmm12, %zmm21
	vpternlogq	$0xd2, %zmm25, %zmm3, %zmm12
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm3
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vpternlogq	$0xd2, %zmm7, %zmm16, %zmm0
	vpternlogq	$0xd2, %zmm23, %zmm7, %zmm16
	vpternlogq	$0xd2, %zmm14, %zmm23, %zmm7
	vpternlogq	$0xd2, %zmm25, %zmm14, %zmm23
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm14
	vpxorq	.Lrf_keccak_rc+120(%rip){1to8}, %zmm0, %zmm0
# Round 16
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vmovdqa64	%zmm7, %zmm27
	vmovdqa64	%zmm23, %zmm28
	vmovdqa64	%zmm14, %zmm29
	vpternlogq	$0x96, %zmm8, %zmm19, %zmm25
	vpternlogq	$0x96, %zmm24, %zmm5, %zmm26
	vpternlogq	$0x96, %zmm10, %zmm21, %zmm27
	vpternlogq	$0x96, %zmm1, %zmm12, %zmm28
	vpternlogq	$0x96, %zmm17, %zmm3, %zmm29
	vpternlogq	$0x96, %zmm11, %zmm22, %zmm25
	vpternlogq	$0x96, %zmm2, %zmm13, %zmm26
	vpternlogq	$0x96, %zmm18, %zmm4, %zmm27
	vpternlogq	$0x96, %zmm9, %zmm15, %zmm28
	vpternlogq	$0x96, %zmm20, %zmm6, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm2
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm18
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm11
	vprolq	$1, %zmm16, %zmm16
	vprolq	$6, %zmm21, %zmm21
	vprolq	$25, %zmm1, %zmm1
	vprolq	$8, %zmm6, %zmm6
	vprolq	$18, %zmm11, %zmm11
	vprolq	$62, %zmm7, %zmm7
	vprolq	$55, %zmm12, %zmm12
	vprolq	$39, %zmm17, %zmm17
	vprolq	$41, %zmm22, %zmm22
	vprolq	$2, %zmm2, %zmm2
	vprolq	$27, %zmm14, %zmm14
	vprolq	$36, %zmm19, %zmm19
	vprolq	$10, %zmm24, %zmm24
	vprolq	$15, %zmm4, %zmm4
	vprolq	$56, %zmm9, %zmm9
	vprolq	$28, %zmm23, %zmm23
	vprolq	$20, %zmm3, %zmm3
	vprolq	$3, %zmm8, %zmm8
	vprolq	$45, %zmm13, %zmm13
	vprolq	$61, %zmm18, %zmm18
	vprolq	$44, %zmm5, %zmm5
	vprolq	$43, %zmm10, %zmm10
	vprolq	$21, %zmm15, %zmm15
	vprolq	$14, %zmm20, %zmm20
	vmovdqa64	%zmm16, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vpternlogq	$0xd2, %zmm1, %zmm21, %zmm16
	vpternlogq	$0xd2, %zmm6, %zmm1, %zmm21
	vpternlogq	$0xd2, %zmm11, %zmm6, %zmm1
	vpternlogq	$0xd2, %zmm25, %zmm11, %zmm6
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm11
	vmovdqa64	%zmm7, %zmm25
	vmovdqa64	%zmm12, %zmm26
	vpternlogq	$0xd2, %zmm17, %zmm12, %zmm7
	vpternlogq	$0xd2, %zmm22, %zmm17, %zmm12
	vpternlogq	$0xd2, %zmm2, %zmm22, %zmm17
	vpternlogq	$0xd2, %zmm25, %zmm2, %zmm22
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm2
	vmovdqa64	%zmm14, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vpternlogq	$0xd2, %zmm24, %zmm19, %zmm14
	vpternlogq	$0xd2, %zmm4, %zmm24, %zmm19
	vpternlogq	$0xd2, %zmm9, %zmm4, %zmm24
	vpternlogq	$0xd2, %zmm25, %zmm9, %zmm4
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm9
	vmovdqa64	%zmm23, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vpternlogq	$0xd2, %zmm8, %zmm3, %zmm23
	vpternlogq	$0xd2, %zmm13, %zmm8, %zmm3
	vpternlogq	$0xd2, %zmm18, %zmm13, %zmm8
	vpternlogq	$0xd2, %zmm25, %zmm18, %zmm13
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm18
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm5, %zmm0
	vpternlogq	$0xd2, %zmm15, %zmm10, %zmm5
	vpternlogq	$0xd2, %zmm20, %zmm15, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vpxorq	.Lrf_keccak_rc+128(%rip){1to8}, %zmm0, %zmm0
# Round 17
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vmovdqa64	%zmm10, %zmm27
	vmovdqa64	%zmm15, %zmm28
	vmovdqa64	%zmm20, %zmm29
	vpternlogq	$0x96, %zmm16, %zmm23, %zmm25
	vpternlogq	$0x96, %zmm21, %zmm3, %zmm26
	vpternlogq	$0x96, %zmm1, %zmm8, %zmm27
	vpternlogq	$0x96, %zmm6, %zmm13, %zmm28
	vpternlogq	$0x96, %zmm11, %zmm18, %zmm29
	vpternlogq	$0x96, %zmm7, %zmm14, %zmm25
	vpternlogq	$0x96, %zmm12, %zmm19, %zmm26
	vpternlogq	$0x96, %zmm17, %zmm24, %zmm27
	vpternlogq	$0x96, %zmm22, %zmm4, %zmm28
	vpternlogq	$0x96, %zmm2, %zmm9, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm12
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm17
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm18, %zmm18
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm7
	vprolq	$1, %zmm5, %zmm5
	vprolq	$6, %zmm8, %zmm8
	vprolq	$25, %zmm6, %zmm6
	vprolq	$8, %zmm9, %zmm9
	vprolq	$18, %zmm7, %zmm7
	vprolq	$62, %zmm10, %zmm10
	vprolq	$55, %zmm13, %zmm13
	vprolq	$39, %zmm11, %zmm11
	vprolq	$41, %zmm14, %zmm14
	vprolq	$2, %zmm12, %zmm12
	vprolq	$27, %zmm20, %zmm20
	vprolq	$36, %zmm23, %zmm23
	vprolq	$10, %zmm21, %zmm21
	vprolq	$15, %zmm24, %zmm24
	vprolq	$56, %zmm22, %zmm22
	vprolq	$28, %zmm15, %zmm15
	vprolq	$20, %zmm18, %zmm18
	vprolq	$3, %zmm16, %zmm16
	vprolq	$45, %zmm19, %zmm19
	vprolq	$61, %zmm17, %zmm17
	vprolq	$44, %zmm3, %zmm3
	vprolq	$43, %zmm1, %zmm1
	vprolq	$21, %zmm4, %zmm4
	vprolq	$14, %zmm2, %zmm2
	vmovdqa64	%zmm5, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm6, %zmm8, %zmm5
	vpternlogq	$0xd2, %zmm9, %zmm6, %zmm8
	vpternlogq	$0xd2, %zmm7, %zmm9, %zmm6
	vpternlogq	$0xd2, %zmm25, %zmm7, %zmm9
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm7
	vmovdqa64	%zmm10, %zmm25
	vmovdqa64	%zmm13, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm13, %zmm10
	vpternlogq	$0xd2, %zmm14, %zmm11, %zmm13
	vpternlogq	$0xd2, %zmm12, %zmm14, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm12, %zmm14
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm12
	vmovdqa64	%zmm20, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vpternlogq	$0xd2, %zmm21, %zmm23, %zmm20
	vpternlogq	$0xd2, %zmm24, %zmm21, %zmm23
	vpternlogq	$0xd2, %zmm22, %zmm24, %zmm21
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm24
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vmovdqa64	%zmm15, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vpternlogq	$0xd2, %zmm16, %zmm18, %zmm15
	vpternlogq	$0xd2, %zmm19, %zmm16, %zmm18
	vpternlogq	$0xd2, %zmm17, %zmm19, %zmm16
	vpternlogq	$0xd2, %zmm25, %zmm17, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm17
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vpternlogq	$0xd2, %zmm1, %zmm3, %zmm0
	vpternlogq	$0xd2, %zmm4, %zmm1, %zmm3
	vpternlogq	$0xd2, %zmm2, %zmm4, %zmm1
	vpternlogq	$0xd2, %zmm25, %zmm2, %zmm4
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm2
	vpxorq	.Lrf_keccak_rc+136(%rip){1to8}, %zmm0, %zmm0
# Round 18
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vmovdqa64	%zmm1, %zmm27
	vmovdqa64	%zmm4, %zmm28
	vmovdqa64	%zmm2, %zmm29
	vpternlogq	$0x96, %zmm5, %zmm15, %zmm25
	vpternlogq	$0x96, %zmm8, %zmm18, %zmm26
	vpternlogq	$0x96, %zmm6, %zmm16, %zmm27
	vpternlogq	$0x96, %zmm9, %zmm19, %zmm28
	vpternlogq	$0x96, %zmm7, %zmm17, %zmm29
	vpternlogq	$0x96, %zmm10, %zmm20, %zmm25
	vpternlogq	$0x96, %zmm13, %zmm23, %zmm26
	vpternlogq	$0x96, %zmm11, %zmm21, %zmm27
	vpternlogq	$0x96, %zmm14, %zmm24, %zmm28
	vpternlogq	$0x96, %zmm12, %zmm22, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm13
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm11
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm17, %zmm17
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm10
	vprolq	$1, %zmm3, %zmm3
	vprolq	$6, %zmm16, %zmm16
	vprolq	$25, %zmm9, %zmm9
	vprolq	$8, %zmm22, %zmm22
	vprolq	$18, %zmm10, %zmm10
	vprolq	$62, %zmm1, %zmm1
	vprolq	$55, %zmm19, %zmm19
	vprolq	$39, %zmm7, %zmm7
	vprolq	$41, %zmm20, %zmm20
	vprolq	$2, %zmm13, %zmm13
	vprolq	$27, %zmm2, %zmm2
	vprolq	$36, %zmm15, %zmm15
	vprolq	$10, %zmm8, %zmm8
	vprolq	$15, %zmm21, %zmm21
	vprolq	$56, %zmm14, %zmm14
	vprolq	$28, %zmm4, %zmm4
	vprolq	$20, %zmm17, %zmm17
	vprolq	$3, %zmm5, %zmm5
	vprolq	$45, %zmm23, %zmm23
	vprolq	$61, %zmm11, %zmm11
	vprolq	$44, %zmm18, %zmm18
	vprolq	$43, %zmm6, %zmm6
	vprolq	$21, %zmm24, %zmm24
	vprolq	$14, %zmm12, %zmm12
	vmovdqa64	%zmm3, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vpternlogq	$0xd2, %zmm9, %zmm16, %zmm3
	vpternlogq	$0xd2, %zmm22, %zmm9, %zmm16
	vpternlogq	$0xd2, %zmm10, %zmm22, %zmm9
	vpternlogq	$0xd2, %zmm25, %zmm10, %zmm22
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm10
	vmovdqa64	%zmm1, %zmm25
	vmovdqa64	%zmm19, %zmm26
	vpternlogq	$0xd2, %zmm7, %zmm19, %zmm1
	vpternlogq	$0xd2, %zmm20, %zmm7, %zmm19
	vpternlogq	$0xd2, %zmm13, %zmm20, %zmm7
	vpternlogq	$0xd2, %zmm25, %zmm13, %zmm20
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm13
	vmovdqa64	%zmm2, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vpternlogq	$0xd2, %zmm8, %zmm15, %zmm2
	vpternlogq	$0xd2, %zmm21, %zmm8, %zmm15
	vpternlogq	$0xd2, %zmm14, %zmm21, %zmm8
	vpternlogq	$0xd2, %zmm25, %zmm14, %zmm21
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm14
	vmovdqa64	%zmm4, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vpternlogq	$0xd2, %zmm5, %zmm17, %zmm4
	vpternlogq	$0xd2, %zmm23, %zmm5, %zmm17
	vpternlogq	$0xd2, %zmm11, %zmm23, %zmm5
	vpternlogq	$0xd2, %zmm25, %zmm11, %zmm23
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm11
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vpternlogq	$0xd2, %zmm6, %zmm18, %zmm0
	vpternlogq	$0xd2, %zmm24, %zmm6, %zmm18
	vpternlogq	$0xd2, %zmm12, %zmm24, %zmm6
	vpternlogq	$0xd2, %zmm25, %zmm12, %zmm24
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm12
	vpxorq	.Lrf_keccak_rc+144(%rip){1to8}, %zmm0, %zmm0
# Round 19
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vmovdqa64	%zmm6, %zmm27
	vmovdqa64	%zmm24, %zmm28
	vmovdqa64	%zmm12, %zmm29
	vpternlogq	$0x96, %zmm3, %zmm4, %zmm25
	vpternlogq	$0x96, %zmm16, %zmm17, %zmm26
	vpternlogq	$0x96, %zmm9, %zmm5, %zmm27
	vpternlogq	$0x96, %zmm22, %zmm23, %zmm28
	vpternlogq	$0x96, %zmm10, %zmm11, %zmm29
	vpternlogq	$0x96, %zmm1, %zmm2, %zmm25
	vpternlogq	$0x96, %zmm19, %zmm15, %zmm26
	vpternlogq	$0x96, %zmm7, %zmm8, %zmm27
	vpternlogq	$0x96, %zmm20, %zmm21, %zmm28
	vpternlogq	$0x96, %zmm13, %zmm14, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm19
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm22, %zmm22
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm7
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm1
	vprolq	$1, %zmm18, %zmm18
	vprolq	$6, %zmm5, %zmm5
	vprolq	$25, %zmm22, %zmm22
	vprolq	$8, %zmm14, %zmm14
	vprolq	$18, %zmm1, %zmm1
	vprolq	$62, %zmm6, %zmm6
	vprolq	$55, %zmm23, %zmm23
	vprolq	$39, %zmm10, %zmm10
	vprolq	$41, %zmm2, %zmm2
	vprolq	$2, %zmm19, %zmm19
	vprolq	$27, %zmm12, %zmm12
	vprolq	$36, %zmm4, %zmm4
	vprolq	$10, %zmm16, %zmm16
	vprolq	$15, %zmm8, %zmm8
	vprolq	$56, %zmm20, %zmm20
	vprolq	$28, %zmm24, %zmm24
	vprolq	$20, %zmm11, %zmm11
	vprolq	$3, %zmm3, %zmm3
	vprolq	$45, %zmm15, %zmm15
	vprolq	$61, %zmm7, %zmm7
	vprolq	$44, %zmm17, %zmm17
	vprolq	$43, %zmm9, %zmm9
	vprolq	$21, %zmm21, %zmm21
	vprolq	$14, %zmm13, %zmm13
	vmovdqa64	%zmm18, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm22, %zmm5, %zmm18
	vpternlogq	$0xd2, %zmm14, %zmm22, %zmm5
	vpternlogq	$0xd2, %zmm1, %zmm14, %zmm22
	vpternlogq	$0xd2, %zmm25, %zmm1, %zmm14
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm1
	vmovdqa64	%zmm6, %zmm25
	vmovdqa64	%zmm23, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm23, %zmm6
	vpternlogq	$0xd2, %zmm2, %zmm10, %zmm23
	vpternlogq	$0xd2, %zmm19, %zmm2, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm19, %zmm2
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm19
	vmovdqa64	%zmm12, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vpternlogq	$0xd2, %zmm16, %zmm4, %zmm12
	vpternlogq	$0xd2, %zmm8, %zmm16, %zmm4
	vpternlogq	$0xd2, %zmm20, %zmm8, %zmm16
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm8
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vmovdqa64	%zmm24, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vpternlogq	$0xd2, %zmm3, %zmm11, %zmm24
	vpternlogq	$0xd2, %zmm15, %zmm3, %zmm11
	vpternlogq	$0xd2, %zmm7, %zmm15, %zmm3
	vpternlogq	$0xd2, %zmm25, %zmm7, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm7
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vpternlogq	$0xd2, %zmm9, %zmm17, %zmm0
	vpternlogq	$0xd2, %zmm21, %zmm9, %zmm17
	vpternlogq	$0xd2, %zmm13, %zmm21, %zmm9
	vpternlogq	$0xd2, %zmm25, %zmm13, %zmm21
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm13
	vpxorq	.Lrf_keccak_rc+152(%rip){1to8}, %zmm0, %zmm0
# Round 20
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vmovdqa64	%zmm9, %zmm27
	vmovdqa64	%zmm21, %zmm28
	vmovdqa64	%zmm13, %zmm29
	vpternlogq	$0x96, %zmm18, %zmm24, %zmm25
	vpternlogq	$0x96, %zmm5, %zmm11, %zmm26
	vpternlogq	$0x96, %zmm22, %zmm3, %zmm27
	vpternlogq	$0x96, %zmm14, %zmm15, %zmm28
	vpternlogq	$0x96, %zmm1, %zmm7, %zmm29
	vpternlogq	$0x96, %zmm6, %zmm12, %zmm25
	vpternlogq	$0x96, %zmm23, %zmm4, %zmm26
	vpternlogq	$0x96, %zmm10, %zmm16, %zmm27
	vpternlogq	$0x96, %zmm2, %zmm8, %zmm28
	vpternlogq	$0x96, %zmm19, %zmm20, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm4
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm23
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vpxorq	%zmm30, %zmm15, %zmm15
	vpxorq	%zmm30, %zmm14, %zmm14
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm9
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm10
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm6
	vprolq	$1, %zmm17, %zmm17
	vprolq	$6, %zmm3, %zmm3
	vprolq	$25, %zmm14, %zmm14
	vprolq	$8, %zmm20, %zmm20
	vprolq	$18, %zmm6, %zmm6
	vprolq	$62, %zmm9, %zmm9
	vprolq	$55, %zmm15, %zmm15
	vprolq	$39, %zmm1, %zmm1
	vprolq	$41, %zmm12, %zmm12
	vprolq	$2, %zmm23, %zmm23
	vprolq	$27, %zmm13, %zmm13
	vprolq	$36, %zmm24, %zmm24
	vprolq	$10, %zmm5, %zmm5
	vprolq	$15, %zmm16, %zmm16
	vprolq	$56, %zmm2, %zmm2
	vprolq	$28, %zmm21, %zmm21
	vprolq	$20, %zmm7, %zmm7
	vprolq	$3, %zmm18, %zmm18
	vprolq	$45, %zmm4, %zmm4
	vprolq	$61, %zmm10, %zmm10
	vprolq	$44, %zmm11, %zmm11
	vprolq	$43, %zmm22, %zmm22
	vprolq	$21, %zmm8, %zmm8
	vprolq	$14, %zmm19, %zmm19
	vmovdqa64	%zmm17, %zmm25
	vmovdqa64	%zmm3, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm3, %zmm17
	vpternlogq	$0xd2, %zmm20, %zmm14, %zmm3
	vpternlogq	$0xd2, %zmm6, %zmm20, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm6, %zmm20
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm6
	vmovdqa64	%zmm9, %zmm25
	vmovdqa64	%zmm15, %zmm26
	vpternlogq	$0xd2, %zmm1, %zmm15, %zmm9
	vpternlogq	$0xd2, %zmm12, %zmm1, %zmm15
	vpternlogq	$0xd2, %zmm23, %zmm12, %zmm1
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm12
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vmovdqa64	%zmm13, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vpternlogq	$0xd2, %zmm5, %zmm24, %zmm13
	vpternlogq	$0xd2, %zmm16, %zmm5, %zmm24
	vpternlogq	$0xd2, %zmm2, %zmm16, %zmm5
	vpternlogq	$0xd2, %zmm25, %zmm2, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm2
	vmovdqa64	%zmm21, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm18, %zmm7, %zmm21
	vpternlogq	$0xd2, %zmm4, %zmm18, %zmm7
	vpternlogq	$0xd2, %zmm10, %zmm4, %zmm18
	vpternlogq	$0xd2, %zmm25, %zmm10, %zmm4
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm10
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vpternlogq	$0xd2, %zmm22, %zmm11, %zmm0
	vpternlogq	$0xd2, %zmm8, %zmm22, %zmm11
	vpternlogq	$0xd2, %zmm19, %zmm8, %zmm22
	vpternlogq	$0xd2, %zmm25, %zmm19, %zmm8
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm19
	vpxorq	.Lrf_keccak_rc+160(%rip){1to8}, %zmm0, %zmm0
# Round 21
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vmovdqa64	%zmm22, %zmm27
	vmovdqa64	%zmm8, %zmm28
	vmovdqa64	%zmm19, %zmm29
	vpternlogq	$0x96, %zmm17, %zmm21, %zmm25
	vpternlogq	$0x96, %zmm3, %zmm7, %zmm26
	vpternlogq	$0x96, %zmm14, %zmm18, %zmm27
	vpternlogq	$0x96, %zmm20, %zmm4, %zmm28
	vpternlogq	$0x96, %zmm6, %zmm10, %zmm29
	vpternlogq	$0x96, %zmm9, %zmm13, %zmm25
	vpternlogq	$0x96, %zmm15, %zmm24, %zmm26
	vpternlogq	$0x96, %zmm1, %zmm5, %zmm27
	vpternlogq	$0x96, %zmm12, %zmm16, %zmm28
	vpternlogq	$0x96, %zmm23, %zmm2, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm24
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm15
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm20, %zmm20
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm1
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm23, %zmm23
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm9
	vprolq	$1, %zmm11, %zmm11
	vprolq	$6, %zmm18, %zmm18
	vprolq	$25, %zmm20, %zmm20
	vprolq	$8, %zmm2, %zmm2
	vprolq	$18, %zmm9, %zmm9
	vprolq	$62, %zmm22, %zmm22
	vprolq	$55, %zmm4, %zmm4
	vprolq	$39, %zmm6, %zmm6
	vprolq	$41, %zmm13, %zmm13
	vprolq	$2, %zmm15, %zmm15
	vprolq	$27, %zmm19, %zmm19
	vprolq	$36, %zmm21, %zmm21
	vprolq	$10, %zmm3, %zmm3
	vprolq	$15, %zmm5, %zmm5
	vprolq	$56, %zmm12, %zmm12
	vprolq	$28, %zmm8, %zmm8
	vprolq	$20, %zmm10, %zmm10
	vprolq	$3, %zmm17, %zmm17
	vprolq	$45, %zmm24, %zmm24
	vprolq	$61, %zmm1, %zmm1
	vprolq	$44, %zmm7, %zmm7
	vprolq	$43, %zmm14, %zmm14
	vprolq	$21, %zmm16, %zmm16
	vprolq	$14, %zmm23, %zmm23
	vmovdqa64	%zmm11, %zmm25
	vmovdqa64	%zmm18, %zmm26
	vpternlogq	$0xd2, %zmm20, %zmm18, %zmm11
	vpternlogq	$0xd2, %zmm2, %zmm20, %zmm18
	vpternlogq	$0xd2, %zmm9, %zmm2, %zmm20
	vpternlogq	$0xd2, %zmm25, %zmm9, %zmm2
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm9
	vmovdqa64	%zmm22, %zmm25
	vmovdqa64	%zmm4, %zmm26
	vpternlogq	$0xd2, %zmm6, %zmm4, %zmm22
	vpternlogq	$0xd2, %zmm13, %zmm6, %zmm4
	vpternlogq	$0xd2, %zmm15, %zmm13, %zmm6
	vpternlogq	$0xd2, %zmm25, %zmm15, %zmm13
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm15
	vmovdqa64	%zmm19, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vpternlogq	$0xd2, %zmm3, %zmm21, %zmm19
	vpternlogq	$0xd2, %zmm5, %zmm3, %zmm21
	vpternlogq	$0xd2, %zmm12, %zmm5, %zmm3
	vpternlogq	$0xd2, %zmm25, %zmm12, %zmm5
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm12
	vmovdqa64	%zmm8, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0xd2, %zmm17, %zmm10, %zmm8
	vpternlogq	$0xd2, %zmm24, %zmm17, %zmm10
	vpternlogq	$0xd2, %zmm1, %zmm24, %zmm17
	vpternlogq	$0xd2, %zmm25, %zmm1, %zmm24
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm1
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm7, %zmm0
	vpternlogq	$0xd2, %zmm16, %zmm14, %zmm7
	vpternlogq	$0xd2, %zmm23, %zmm16, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vpxorq	.Lrf_keccak_rc+168(%rip){1to8}, %zmm0, %zmm0
# Round 22
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vmovdqa64	%zmm14, %zmm27
	vmovdqa64	%zmm16, %zmm28
	vmovdqa64	%zmm23, %zmm29
	vpternlogq	$0x96, %zmm11, %zmm8, %zmm25
	vpternlogq	$0x96, %zmm18, %zmm10, %zmm26
	vpternlogq	$0x96, %zmm20, %zmm17, %zmm27
	vpternlogq	$0x96, %zmm2, %zmm24, %zmm28
	vpternlogq	$0x96, %zmm9, %zmm1, %zmm29
	vpternlogq	$0x96, %zmm22, %zmm19, %zmm25
	vpternlogq	$0x96, %zmm4, %zmm21, %zmm26
	vpternlogq	$0x96, %zmm6, %zmm3, %zmm27
	vpternlogq	$0x96, %zmm13, %zmm5, %zmm28
	vpternlogq	$0x96, %zmm15, %zmm12, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm4
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vpxorq	%zmm30, %zmm24, %zmm24
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm14
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm6
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm12, %zmm12
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm19
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm22
	vprolq	$1, %zmm7, %zmm7
	vprolq	$6, %zmm17, %zmm17
	vprolq	$25, %zmm2, %zmm2
	vprolq	$8, %zmm12, %zmm12
	vprolq	$18, %zmm22, %zmm22
	vprolq	$62, %zmm14, %zmm14
	vprolq	$55, %zmm24, %zmm24
	vprolq	$39, %zmm9, %zmm9
	vprolq	$41, %zmm19, %zmm19
	vprolq	$2, %zmm4, %zmm4
	vprolq	$27, %zmm23, %zmm23
	vprolq	$36, %zmm8, %zmm8
	vprolq	$10, %zmm18, %zmm18
	vprolq	$15, %zmm3, %zmm3
	vprolq	$56, %zmm13, %zmm13
	vprolq	$28, %zmm16, %zmm16
	vprolq	$20, %zmm1, %zmm1
	vprolq	$3, %zmm11, %zmm11
	vprolq	$45, %zmm21, %zmm21
	vprolq	$61, %zmm6, %zmm6
	vprolq	$44, %zmm10, %zmm10
	vprolq	$43, %zmm20, %zmm20
	vprolq	$21, %zmm5, %zmm5
	vprolq	$14, %zmm15, %zmm15
	vmovdqa64	%zmm7, %zmm25
	vmovdqa64	%zmm17, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm17, %zmm7
	vpternlogq	$0xd2, %zmm12, %zmm2, %zmm17
	vpternlogq	$0xd2, %zmm22, %zmm12, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm12
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vmovdqa64	%zmm14, %zmm25
	vmovdqa64	%zmm24, %zmm26
	vpternlogq	$0xd2, %zmm9, %zmm24, %zmm14
	vpternlogq	$0xd2, %zmm19, %zmm9, %zmm24
	vpternlogq	$0xd2, %zmm4, %zmm19, %zmm9
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vmovdqa64	%zmm23, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm18, %zmm8, %zmm23
	vpternlogq	$0xd2, %zmm3, %zmm18, %zmm8
	vpternlogq	$0xd2, %zmm13, %zmm3, %zmm18
	vpternlogq	$0xd2, %zmm25, %zmm13, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm13
	vmovdqa64	%zmm16, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm1, %zmm16
	vpternlogq	$0xd2, %zmm21, %zmm11, %zmm1
	vpternlogq	$0xd2, %zmm6, %zmm21, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm6, %zmm21
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm6
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0xd2, %zmm20, %zmm10, %zmm0
	vpternlogq	$0xd2, %zmm5, %zmm20, %zmm10
	vpternlogq	$0xd2, %zmm15, %zmm5, %zmm20
	vpternlogq	$0xd2, %zmm25, %zmm15, %zmm5
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm15
	vpxorq	.Lrf_keccak_rc+176(%rip){1to8}, %zmm0, %zmm0
	testq %rcx, %rcx
	jnz .Lrf_keccak_full_round
	cmpl $2, %esi
	jae .Lrf_keccak_pow_result
	testl %esi, %esi
	jnz .Lrf_keccak_digest_row
.Lrf_keccak_full_round:
	vmovdqa64	%zmm0, %zmm25
	vpternlogq	$0x96, %zmm7, %zmm16, %zmm25
	vpternlogq	$0x96, %zmm14, %zmm23, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0x96, %zmm17, %zmm1, %zmm26
	vpternlogq	$0x96, %zmm24, %zmm8, %zmm26
	vmovdqa64	%zmm20, %zmm27
	vpternlogq	$0x96, %zmm2, %zmm11, %zmm27
	vpternlogq	$0x96, %zmm9, %zmm18, %zmm27
	vmovdqa64	%zmm5, %zmm28
	vpternlogq	$0x96, %zmm12, %zmm21, %zmm28
	vpternlogq	$0x96, %zmm19, %zmm3, %zmm28
	vmovdqa64	%zmm15, %zmm29
	vpternlogq	$0x96, %zmm22, %zmm6, %zmm29
	vpternlogq	$0x96, %zmm4, %zmm13, %zmm29
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm16
	vprolq	$36, %zmm16, %zmm16
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm7
	vprolq	$3, %zmm7, %zmm7
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm23
	vprolq	$41, %zmm23, %zmm23
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm14
	vprolq	$18, %zmm14, %zmm14
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm10
	vprolq	$1, %zmm10, %zmm10
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm1
	vprolq	$44, %zmm1, %zmm1
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm17
	vprolq	$10, %zmm17, %zmm17
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm8
	vprolq	$45, %zmm8, %zmm8
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm24
	vprolq	$2, %zmm24, %zmm24
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm20
	vprolq	$62, %zmm20, %zmm20
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm11
	vprolq	$6, %zmm11, %zmm11
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vprolq	$43, %zmm2, %zmm2
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm18
	vprolq	$15, %zmm18, %zmm18
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm9
	vprolq	$61, %zmm9, %zmm9
	vprolq	$1, %zmm29, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm5
	vprolq	$28, %zmm5, %zmm5
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm21
	vprolq	$55, %zmm21, %zmm21
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm12
	vprolq	$25, %zmm12, %zmm12
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm3
	vprolq	$21, %zmm3, %zmm3
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm19
	vprolq	$56, %zmm19, %zmm19
	vprolq	$1, %zmm25, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm15
	vprolq	$27, %zmm15, %zmm15
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm6
	vprolq	$20, %zmm6, %zmm6
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm22
	vprolq	$39, %zmm22, %zmm22
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm13
	vprolq	$8, %zmm13, %zmm13
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm4
	vprolq	$14, %zmm4, %zmm4
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm1, %zmm0
	vpternlogq	$0xd2, %zmm3, %zmm2, %zmm1
	vpternlogq	$0xd2, %zmm4, %zmm3, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vmovdqa64	%zmm5, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm7, %zmm6, %zmm5
	vpternlogq	$0xd2, %zmm8, %zmm7, %zmm6
	vpternlogq	$0xd2, %zmm9, %zmm8, %zmm7
	vpternlogq	$0xd2, %zmm25, %zmm9, %zmm8
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm9
	vmovdqa64	%zmm10, %zmm25
	vmovdqa64	%zmm11, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm11, %zmm10
	vpternlogq	$0xd2, %zmm13, %zmm12, %zmm11
	vpternlogq	$0xd2, %zmm14, %zmm13, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm14, %zmm13
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm14
	vmovdqa64	%zmm15, %zmm25
	vmovdqa64	%zmm16, %zmm26
	vpternlogq	$0xd2, %zmm17, %zmm16, %zmm15
	vpternlogq	$0xd2, %zmm18, %zmm17, %zmm16
	vpternlogq	$0xd2, %zmm19, %zmm18, %zmm17
	vpternlogq	$0xd2, %zmm25, %zmm19, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm19
	vmovdqa64	%zmm20, %zmm25
	vmovdqa64	%zmm21, %zmm26
	vpternlogq	$0xd2, %zmm22, %zmm21, %zmm20
	vpternlogq	$0xd2, %zmm23, %zmm22, %zmm21
	vpternlogq	$0xd2, %zmm24, %zmm23, %zmm22
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm23
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vpxorq	.Lrf_keccak_rc+184(%rip){1to8}, %zmm0, %zmm0
	testq %rcx, %rcx
	jz .Lrf_keccak_full_output
	vpxorq	0(%rdx), %zmm0, %zmm0
	vpxorq	64(%rdx), %zmm1, %zmm1
	vpxorq	128(%rdx), %zmm2, %zmm2
	vpxorq	192(%rdx), %zmm3, %zmm3
	vpxorq	256(%rdx), %zmm4, %zmm4
	vpxorq	320(%rdx), %zmm5, %zmm5
	vpxorq	384(%rdx), %zmm6, %zmm6
	vpxorq	448(%rdx), %zmm7, %zmm7
	vpxorq	512(%rdx), %zmm8, %zmm8
	vpxorq	576(%rdx), %zmm9, %zmm9
	vpxorq	640(%rdx), %zmm10, %zmm10
	vpxorq	704(%rdx), %zmm11, %zmm11
	vpxorq	768(%rdx), %zmm12, %zmm12
	vpxorq	832(%rdx), %zmm13, %zmm13
	vpxorq	896(%rdx), %zmm14, %zmm14
	vpxorq	960(%rdx), %zmm15, %zmm15
	vpxorq	1024(%rdx), %zmm16, %zmm16
	addq $1088, %rdx
	decq %rcx
	jmp .Lrf_keccak_block
.Lrf_keccak_full_output:
	vmovdqu64	%zmm0, 0(%rdi)
	vmovdqu64	%zmm1, 64(%rdi)
	vmovdqu64	%zmm2, 128(%rdi)
	vmovdqu64	%zmm3, 192(%rdi)
	vmovdqu64	%zmm4, 256(%rdi)
	vmovdqu64	%zmm5, 320(%rdi)
	vmovdqu64	%zmm6, 384(%rdi)
	vmovdqu64	%zmm7, 448(%rdi)
	vmovdqu64	%zmm8, 512(%rdi)
	vmovdqu64	%zmm9, 576(%rdi)
	vmovdqu64	%zmm10, 640(%rdi)
	vmovdqu64	%zmm11, 704(%rdi)
	vmovdqu64	%zmm12, 768(%rdi)
	vmovdqu64	%zmm13, 832(%rdi)
	vmovdqu64	%zmm14, 896(%rdi)
	vmovdqu64	%zmm15, 960(%rdi)
	vmovdqu64	%zmm16, 1024(%rdi)
	vmovdqu64	%zmm17, 1088(%rdi)
	vmovdqu64	%zmm18, 1152(%rdi)
	vmovdqu64	%zmm19, 1216(%rdi)
	vmovdqu64	%zmm20, 1280(%rdi)
	vmovdqu64	%zmm21, 1344(%rdi)
	vmovdqu64	%zmm22, 1408(%rdi)
	vmovdqu64	%zmm23, 1472(%rdi)
	vmovdqu64	%zmm24, 1536(%rdi)
	vzeroupper
	ret
.Lrf_keccak_digest_row:
	vmovdqa64	%zmm0, %zmm25
	vpternlogq	$0x96, %zmm7, %zmm16, %zmm25
	vpternlogq	$0x96, %zmm14, %zmm23, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0x96, %zmm17, %zmm1, %zmm26
	vpternlogq	$0x96, %zmm24, %zmm8, %zmm26
	vmovdqa64	%zmm20, %zmm27
	vpternlogq	$0x96, %zmm2, %zmm11, %zmm27
	vpternlogq	$0x96, %zmm9, %zmm18, %zmm27
	vmovdqa64	%zmm5, %zmm28
	vpternlogq	$0x96, %zmm12, %zmm21, %zmm28
	vpternlogq	$0x96, %zmm19, %zmm3, %zmm28
	vmovdqa64	%zmm15, %zmm29
	vpternlogq	$0x96, %zmm22, %zmm6, %zmm29
	vpternlogq	$0x96, %zmm4, %zmm13, %zmm29
	vprolq	$1, %zmm26, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm29, %zmm0
	vprolq	$1, %zmm27, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm25, %zmm1
	vprolq	$44, %zmm1, %zmm1
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vprolq	$43, %zmm2, %zmm2
	vprolq	$1, %zmm29, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm3
	vprolq	$21, %zmm3, %zmm3
	vprolq	$1, %zmm25, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm4
	vprolq	$14, %zmm4, %zmm4
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0xd2, %zmm2, %zmm1, %zmm0
	vpternlogq	$0xd2, %zmm3, %zmm2, %zmm1
	vpternlogq	$0xd2, %zmm4, %zmm3, %zmm2
	vpternlogq	$0xd2, %zmm25, %zmm4, %zmm3
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm4
	vpxorq	.Lrf_keccak_rc+184(%rip){1to8}, %zmm0, %zmm0
	vmovdqu64	%zmm0, 0(%rdi)
	vmovdqu64	%zmm1, 64(%rdi)
	vmovdqu64	%zmm2, 128(%rdi)
	vmovdqu64	%zmm3, 192(%rdi)
	vmovdqu64	%zmm4, 256(%rdi)
	vzeroupper
	ret
.Lrf_keccak_pow_result:
	vmovdqa64	%zmm0, %zmm25
	vpternlogq	$0x96, %zmm7, %zmm16, %zmm25
	vpternlogq	$0x96, %zmm14, %zmm23, %zmm25
	vmovdqa64	%zmm10, %zmm26
	vpternlogq	$0x96, %zmm17, %zmm1, %zmm26
	vpternlogq	$0x96, %zmm24, %zmm8, %zmm26
	vmovdqa64	%zmm20, %zmm27
	vpternlogq	$0x96, %zmm2, %zmm11, %zmm27
	vpternlogq	$0x96, %zmm9, %zmm18, %zmm27
	vmovdqa64	%zmm5, %zmm28
	vpternlogq	$0x96, %zmm12, %zmm21, %zmm28
	vpternlogq	$0x96, %zmm19, %zmm3, %zmm28
	vmovdqa64	%zmm15, %zmm29
	vpternlogq	$0x96, %zmm22, %zmm6, %zmm29
	vpternlogq	$0x96, %zmm4, %zmm13, %zmm29
	vprolq	$1, %zmm28, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm26, %zmm2
	vprolq	$43, %zmm2, %zmm2
	vprolq	$1, %zmm29, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm27, %zmm3
	vprolq	$21, %zmm3, %zmm3
	vprolq	$1, %zmm25, %zmm30
	vpternlogq	$0x96, %zmm30, %zmm28, %zmm4
	vprolq	$14, %zmm4, %zmm4
	vpternlogq	$0xd2, %zmm4, %zmm3, %zmm2
	vpbroadcastq	%r8, %zmm30
	vptestnmq	%zmm30, %zmm2, %k1
	kmovw %k1, %eax
	cmpl $2, %esi
	je .Lrf_keccak_pow_return
	incl %r11d
	testl %eax, %eax
	jnz .Lrf_keccak_pow_scan_return
	decl %esi
	cmpl $2, %esi
	je .Lrf_keccak_pow_scan_return
	addq $8, %rdx
	jmp .Lrf_pow_load
.Lrf_keccak_pow_scan_return:
	shll $8, %r11d
	orl %r11d, %eax
.Lrf_keccak_pow_return:
	vzeroupper
	ret
	.size rf_keccak_permute8, .-rf_keccak_permute8
	.p2align 5
	.globl rf_keccak_aligned_pow_scan
	.hidden rf_keccak_aligned_pow_scan
	.type rf_keccak_aligned_pow_scan, @function
rf_keccak_aligned_pow_scan:
	# Keep nonce in rdx, mask in r8 and the injection target in r9.
	# Mode 2 is a regular PoW call. Modes 3..10 encode remaining
	# scan groups plus 2. r11d counts the groups actually evaluated.
	leaq .Lrf_pow_choices(%rip), %rax
	movslq (%rax,%rsi,4), %r9
	addq %rax, %r9
	leal 2(%r8), %esi
	movq %rcx, %r8
	xorl %ecx, %ecx
	xorl %r11d, %r11d
.Lrf_pow_load:
	vpbroadcastq	0(%rdi), %zmm0
	vpbroadcastq	8(%rdi), %zmm1
	vpbroadcastq	16(%rdi), %zmm2
	vpbroadcastq	24(%rdi), %zmm3
	vpbroadcastq	32(%rdi), %zmm4
	vpbroadcastq	40(%rdi), %zmm5
	vpbroadcastq	48(%rdi), %zmm6
	vpbroadcastq	56(%rdi), %zmm7
	vpbroadcastq	64(%rdi), %zmm8
	vpbroadcastq	72(%rdi), %zmm9
	vpbroadcastq	80(%rdi), %zmm10
	vpbroadcastq	88(%rdi), %zmm11
	vpbroadcastq	96(%rdi), %zmm12
	vpbroadcastq	104(%rdi), %zmm13
	vpbroadcastq	112(%rdi), %zmm14
	vpbroadcastq	120(%rdi), %zmm15
	vpbroadcastq	128(%rdi), %zmm16
	vpbroadcastq	136(%rdi), %zmm17
	vpbroadcastq	144(%rdi), %zmm18
	vpbroadcastq	152(%rdi), %zmm19
	vpbroadcastq	160(%rdi), %zmm20
	vpbroadcastq	168(%rdi), %zmm21
	vpbroadcastq	176(%rdi), %zmm22
	vpbroadcastq	184(%rdi), %zmm23
	vpbroadcastq	192(%rdi), %zmm24
	vpbroadcastq %rdx, %zmm31
	vpaddq .Lrf_pow_offsets(%rip), %zmm31, %zmm31
	jmp *%r9
.Lrf_pow_at_0:
	vpxorq	%zmm31, %zmm0, %zmm0
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$10, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$40, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$9, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_1:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm0, %zmm0
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$37, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$6, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$4, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$43, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$42, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$19, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$61, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	jmp .Lrf_pow_chi
.Lrf_pow_at_2:
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$55, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$11, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$25, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$46, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_3:
	vprolq	$63, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$27, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$7, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$20, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$39, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$16, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$8, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$14, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_4:
	vpxorq	%zmm31, %zmm0, %zmm0
	vprolq	$29, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$27, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$36, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$26, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$41, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$22, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$18, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$57, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_5:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$36, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$10, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$40, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$9, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_6:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm0, %zmm0
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$37, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$6, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$4, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$43, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$42, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$19, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$61, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	jmp .Lrf_pow_chi
.Lrf_pow_at_7:
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$6, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$55, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$11, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$25, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$46, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_8:
	vprolq	$63, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$27, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$7, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$55, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$20, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$39, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$16, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$8, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$14, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_9:
	vpxorq	%zmm31, %zmm0, %zmm0
	vprolq	$29, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$36, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$20, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$26, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$41, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$22, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$18, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$57, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_10:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$10, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$40, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$9, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_11:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm0, %zmm0
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$37, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$6, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$4, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$10, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$43, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$42, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$19, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$61, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	jmp .Lrf_pow_chi
.Lrf_pow_at_12:
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$55, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$11, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$43, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$25, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$46, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_13:
	vprolq	$63, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vprolq	$27, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$7, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm7, %zmm7
	vprolq	$20, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$25, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$39, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$16, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm17, %zmm17
	vprolq	$8, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$62, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm22, %zmm22
	vprolq	$14, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_at_14:
	vpxorq	%zmm31, %zmm0, %zmm0
	vprolq	$29, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vprolq	$36, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm5, %zmm5
	vprolq	$56, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm8, %zmm8
	vprolq	$3, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm10, %zmm10
	vprolq	$26, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$39, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$41, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$22, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm18, %zmm18
	vprolq	$18, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm20, %zmm20
	vprolq	$57, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm23, %zmm23
	jmp .Lrf_pow_chi
.Lrf_pow_at_15:
	vprolq	$1, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vprolq	$28, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vprolq	$44, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm6, %zmm6
	vprolq	$21, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm9, %zmm9
	vprolq	$10, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm11, %zmm11
	vprolq	$40, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$41, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$45, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$9, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm19, %zmm19
	vprolq	$2, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm21, %zmm21
	vprolq	$15, %zmm31, %zmm30
	vpxorq	%zmm30, %zmm24, %zmm24
	jmp .Lrf_pow_chi
.Lrf_pow_chi:
	vmovdqa64	%zmm0, %zmm25
	vmovdqa64	%zmm6, %zmm26
	vpternlogq	$0xd2, %zmm12, %zmm6, %zmm0
	vpternlogq	$0xd2, %zmm18, %zmm12, %zmm6
	vpternlogq	$0xd2, %zmm24, %zmm18, %zmm12
	vpternlogq	$0xd2, %zmm25, %zmm24, %zmm18
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm24
	vmovdqa64	%zmm3, %zmm25
	vmovdqa64	%zmm9, %zmm26
	vpternlogq	$0xd2, %zmm10, %zmm9, %zmm3
	vpternlogq	$0xd2, %zmm16, %zmm10, %zmm9
	vpternlogq	$0xd2, %zmm22, %zmm16, %zmm10
	vpternlogq	$0xd2, %zmm25, %zmm22, %zmm16
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm22
	vmovdqa64	%zmm1, %zmm25
	vmovdqa64	%zmm7, %zmm26
	vpternlogq	$0xd2, %zmm13, %zmm7, %zmm1
	vpternlogq	$0xd2, %zmm19, %zmm13, %zmm7
	vpternlogq	$0xd2, %zmm20, %zmm19, %zmm13
	vpternlogq	$0xd2, %zmm25, %zmm20, %zmm19
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm20
	vmovdqa64	%zmm4, %zmm25
	vmovdqa64	%zmm5, %zmm26
	vpternlogq	$0xd2, %zmm11, %zmm5, %zmm4
	vpternlogq	$0xd2, %zmm17, %zmm11, %zmm5
	vpternlogq	$0xd2, %zmm23, %zmm17, %zmm11
	vpternlogq	$0xd2, %zmm25, %zmm23, %zmm17
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm23
	vmovdqa64	%zmm2, %zmm25
	vmovdqa64	%zmm8, %zmm26
	vpternlogq	$0xd2, %zmm14, %zmm8, %zmm2
	vpternlogq	$0xd2, %zmm15, %zmm14, %zmm8
	vpternlogq	$0xd2, %zmm21, %zmm15, %zmm14
	vpternlogq	$0xd2, %zmm25, %zmm21, %zmm15
	vpternlogq	$0xd2, %zmm26, %zmm25, %zmm21
	vpxorq	.Lrf_keccak_rc+0(%rip){1to8}, %zmm0, %zmm0
	jmp .Lrf_keccak_after_first
	.size rf_keccak_aligned_pow_scan, .-rf_keccak_aligned_pow_scan
	.p2align 5
	.globl rf_keccak_permute8_zero_cap
	.hidden rf_keccak_permute8_zero_cap
	.type rf_keccak_permute8_zero_cap, @function
rf_keccak_permute8_zero_cap:
	vmovdqu64	0(%rdi), %zmm0
	vmovdqu64	64(%rdi), %zmm1
	vmovdqu64	128(%rdi), %zmm2
	vmovdqu64	192(%rdi), %zmm3
	vmovdqu64	256(%rdi), %zmm4
	vmovdqu64	320(%rdi), %zmm5
	vmovdqu64	384(%rdi), %zmm6
	vmovdqu64	448(%rdi), %zmm7
	vmovdqu64	512(%rdi), %zmm8
	vmovdqu64	576(%rdi), %zmm9
	vmovdqu64	640(%rdi), %zmm10
	vmovdqu64	704(%rdi), %zmm11
	vmovdqu64	768(%rdi), %zmm12
	vmovdqu64	832(%rdi), %zmm13
	vmovdqu64	896(%rdi), %zmm14
	vmovdqu64	960(%rdi), %zmm15
	vmovdqu64	1024(%rdi), %zmm16
	# Round 0 with zero capacity (zmm17..zmm24 == 0)
	vmovdqa64	%zmm0, %zmm25
	vpternlogq	$0x96, %zmm10, %zmm5, %zmm25
	vpxorq	%zmm15, %zmm25, %zmm25
	vmovdqa64	%zmm1, %zmm26
	vpternlogq	$0x96, %zmm11, %zmm6, %zmm26
	vpxorq	%zmm16, %zmm26, %zmm26
	vmovdqa64	%zmm2, %zmm27
	vpternlogq	$0x96, %zmm12, %zmm7, %zmm27
	vmovdqa64	%zmm3, %zmm28
	vpternlogq	$0x96, %zmm13, %zmm8, %zmm28
	vmovdqa64	%zmm4, %zmm29
	vpternlogq	$0x96, %zmm14, %zmm9, %zmm29
	vprolq	$1, %zmm27, %zmm30
	vpxorq	%zmm25, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm1, %zmm1
	vpxorq	%zmm30, %zmm6, %zmm6
	vpxorq	%zmm30, %zmm11, %zmm11
	vpxorq	%zmm30, %zmm16, %zmm16
	vprolq	$2, %zmm30, %zmm21
	vprolq	$1, %zmm29, %zmm30
	vpxorq	%zmm27, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm3, %zmm3
	vpxorq	%zmm30, %zmm8, %zmm8
	vpxorq	%zmm30, %zmm13, %zmm13
	vprolq	$21, %zmm30, %zmm18
	vprolq	$56, %zmm30, %zmm23
	vprolq	$1, %zmm28, %zmm30
	vpxorq	%zmm26, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm2, %zmm2
	vpxorq	%zmm30, %zmm7, %zmm7
	vpxorq	%zmm30, %zmm12, %zmm12
	vprolq	$15, %zmm30, %zmm17
	vprolq	$61, %zmm30, %zmm22
	vprolq	$1, %zmm25, %zmm30
	vpxorq	%zmm28, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm4, %zmm4
	vpxorq	%zmm30, %zmm9, %zmm9
	vpxorq	%zmm30, %zmm14, %zmm14
	vprolq	$8, %zmm30, %zmm19
	vprolq	$14, %zmm30, %zmm24
	vprolq	$1, %zmm26, %zmm30
	vpxorq	%zmm29, %zmm30, %zmm30
	vpxorq	%zmm30, %zmm0, %zmm0
	vpxorq	%zmm30, %zmm5, %zmm5
	vpxorq	%zmm30, %zmm10, %zmm10
	vpxorq	%zmm30, %zmm15, %zmm15
	vprolq	$18, %zmm30, %zmm20
	vprolq	$1, %zmm1, %zmm1
	vprolq	$6, %zmm7, %zmm7
	vprolq	$25, %zmm13, %zmm13
	vprolq	$62, %zmm2, %zmm2
	vprolq	$55, %zmm8, %zmm8
	vprolq	$39, %zmm14, %zmm14
	vprolq	$41, %zmm15, %zmm15
	vprolq	$27, %zmm4, %zmm4
	vprolq	$36, %zmm5, %zmm5
	vprolq	$10, %zmm11, %zmm11
	vprolq	$28, %zmm3, %zmm3
	vprolq	$20, %zmm9, %zmm9
	vprolq	$3, %zmm10, %zmm10
	vprolq	$45, %zmm16, %zmm16
	vprolq	$44, %zmm6, %zmm6
	vprolq	$43, %zmm12, %zmm12
	jmp	.Lrf_keccak_r0_chi
	.size rf_keccak_permute8_zero_cap, .-rf_keccak_permute8_zero_cap
	.section	.rodata,"a",@progbits
	.p2align	3, 0x0
.Lrf_keccak_rc:
	.quad	1
	.quad	32898
	.quad	-9223372036854742902
	.quad	-9223372034707259392
	.quad	32907
	.quad	2147483649
	.quad	-9223372034707259263
	.quad	-9223372036854743031
	.quad	138
	.quad	136
	.quad	2147516425
	.quad	2147483658
	.quad	2147516555
	.quad	-9223372036854775669
	.quad	-9223372036854742903
	.quad	-9223372036854743037
	.quad	-9223372036854743038
	.quad	-9223372036854775680
	.quad	32778
	.quad	-9223372034707292150
	.quad	-9223372034707259263
	.quad	-9223372036854742912
	.quad	2147483649
	.quad	-9223372034707259384
	.p2align	6, 0x0
.Lrf_pow_offsets:
	.quad	0
	.quad	1
	.quad	2
	.quad	3
	.quad	4
	.quad	5
	.quad	6
	.quad	7
.Lrf_pow_choices:
	.long	.Lrf_pow_at_0-.Lrf_pow_choices
	.long	.Lrf_pow_at_1-.Lrf_pow_choices
	.long	.Lrf_pow_at_2-.Lrf_pow_choices
	.long	.Lrf_pow_at_3-.Lrf_pow_choices
	.long	.Lrf_pow_at_4-.Lrf_pow_choices
	.long	.Lrf_pow_at_5-.Lrf_pow_choices
	.long	.Lrf_pow_at_6-.Lrf_pow_choices
	.long	.Lrf_pow_at_7-.Lrf_pow_choices
	.long	.Lrf_pow_at_8-.Lrf_pow_choices
	.long	.Lrf_pow_at_9-.Lrf_pow_choices
	.long	.Lrf_pow_at_10-.Lrf_pow_choices
	.long	.Lrf_pow_at_11-.Lrf_pow_choices
	.long	.Lrf_pow_at_12-.Lrf_pow_choices
	.long	.Lrf_pow_at_13-.Lrf_pow_choices
	.long	.Lrf_pow_at_14-.Lrf_pow_choices
	.long	.Lrf_pow_at_15-.Lrf_pow_choices
	.text

	.text
