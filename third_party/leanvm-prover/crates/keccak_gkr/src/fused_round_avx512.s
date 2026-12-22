	.text
	.text
	.p2align	5
	.globl	rf_fused_round
	.hidden	rf_fused_round
	.type	rf_fused_round,@function
rf_fused_round:
	.cfi_startproc
	subq	$4096, %rsp
	.cfi_adjust_cfa_offset 4096
	movq	$0, (%rsp)
	subq	$4096, %rsp
	.cfi_adjust_cfa_offset 4096
	movq	$0, (%rsp)
	subq	$4096, %rsp
	.cfi_adjust_cfa_offset 4096
	movq	$0, (%rsp)
	subq	$4096, %rsp
	.cfi_adjust_cfa_offset 4096
	movq	$0, (%rsp)
	subq	$4096, %rsp
	.cfi_adjust_cfa_offset 4096
	movq	$0, (%rsp)
	subq	$64, %rsp
	.cfi_adjust_cfa_offset 64
	movq	$0, (%rsp)
	leaq	63(%rsp), %r9
	andq	$-64, %r9
	xorl	%eax, %eax
	.p2align	4
.Lfused_par_0:
	vmovdqu64	(%rdi,%rax), %zmm16
	vmovdqu64	20480(%rdi,%rax), %zmm17
	vpternlogq	$150, 40960(%rdi,%rax), %zmm17, %zmm16
	vmovdqu64	61440(%rdi,%rax), %zmm17
	vpternlogq	$150, 81920(%rdi,%rax), %zmm17, %zmm16
	vmovdqa64	%zmm16, (%r9,%rax)
	vmovdqu64	64(%rdi,%rax), %zmm18
	vmovdqu64	20544(%rdi,%rax), %zmm19
	vpternlogq	$150, 41024(%rdi,%rax), %zmm19, %zmm18
	vmovdqu64	61504(%rdi,%rax), %zmm19
	vpternlogq	$150, 81984(%rdi,%rax), %zmm19, %zmm18
	vmovdqa64	%zmm18, 64(%r9,%rax)
	vmovdqu64	128(%rdi,%rax), %zmm20
	vmovdqu64	20608(%rdi,%rax), %zmm21
	vpternlogq	$150, 41088(%rdi,%rax), %zmm21, %zmm20
	vmovdqu64	61568(%rdi,%rax), %zmm21
	vpternlogq	$150, 82048(%rdi,%rax), %zmm21, %zmm20
	vmovdqa64	%zmm20, 128(%r9,%rax)
	vmovdqu64	192(%rdi,%rax), %zmm22
	vmovdqu64	20672(%rdi,%rax), %zmm23
	vpternlogq	$150, 41152(%rdi,%rax), %zmm23, %zmm22
	vmovdqu64	61632(%rdi,%rax), %zmm23
	vpternlogq	$150, 82112(%rdi,%rax), %zmm23, %zmm22
	vmovdqa64	%zmm22, 192(%r9,%rax)
	addl	$256, %eax
	cmpl	$4096, %eax
	jb	.Lfused_par_0
	xorl	%eax, %eax
	.p2align	4
.Lfused_par_1:
	vmovdqu64	4096(%rdi,%rax), %zmm16
	vmovdqu64	24576(%rdi,%rax), %zmm17
	vpternlogq	$150, 45056(%rdi,%rax), %zmm17, %zmm16
	vmovdqu64	65536(%rdi,%rax), %zmm17
	vpternlogq	$150, 86016(%rdi,%rax), %zmm17, %zmm16
	vmovdqa64	%zmm16, 4096(%r9,%rax)
	vmovdqu64	4160(%rdi,%rax), %zmm18
	vmovdqu64	24640(%rdi,%rax), %zmm19
	vpternlogq	$150, 45120(%rdi,%rax), %zmm19, %zmm18
	vmovdqu64	65600(%rdi,%rax), %zmm19
	vpternlogq	$150, 86080(%rdi,%rax), %zmm19, %zmm18
	vmovdqa64	%zmm18, 4160(%r9,%rax)
	vmovdqu64	4224(%rdi,%rax), %zmm20
	vmovdqu64	24704(%rdi,%rax), %zmm21
	vpternlogq	$150, 45184(%rdi,%rax), %zmm21, %zmm20
	vmovdqu64	65664(%rdi,%rax), %zmm21
	vpternlogq	$150, 86144(%rdi,%rax), %zmm21, %zmm20
	vmovdqa64	%zmm20, 4224(%r9,%rax)
	vmovdqu64	4288(%rdi,%rax), %zmm22
	vmovdqu64	24768(%rdi,%rax), %zmm23
	vpternlogq	$150, 45248(%rdi,%rax), %zmm23, %zmm22
	vmovdqu64	65728(%rdi,%rax), %zmm23
	vpternlogq	$150, 86208(%rdi,%rax), %zmm23, %zmm22
	vmovdqa64	%zmm22, 4288(%r9,%rax)
	addl	$256, %eax
	cmpl	$4096, %eax
	jb	.Lfused_par_1
	xorl	%eax, %eax
	.p2align	4
.Lfused_par_2:
	vmovdqu64	8192(%rdi,%rax), %zmm16
	vmovdqu64	28672(%rdi,%rax), %zmm17
	vpternlogq	$150, 49152(%rdi,%rax), %zmm17, %zmm16
	vmovdqu64	69632(%rdi,%rax), %zmm17
	vpternlogq	$150, 90112(%rdi,%rax), %zmm17, %zmm16
	vmovdqa64	%zmm16, 8192(%r9,%rax)
	vmovdqu64	8256(%rdi,%rax), %zmm18
	vmovdqu64	28736(%rdi,%rax), %zmm19
	vpternlogq	$150, 49216(%rdi,%rax), %zmm19, %zmm18
	vmovdqu64	69696(%rdi,%rax), %zmm19
	vpternlogq	$150, 90176(%rdi,%rax), %zmm19, %zmm18
	vmovdqa64	%zmm18, 8256(%r9,%rax)
	vmovdqu64	8320(%rdi,%rax), %zmm20
	vmovdqu64	28800(%rdi,%rax), %zmm21
	vpternlogq	$150, 49280(%rdi,%rax), %zmm21, %zmm20
	vmovdqu64	69760(%rdi,%rax), %zmm21
	vpternlogq	$150, 90240(%rdi,%rax), %zmm21, %zmm20
	vmovdqa64	%zmm20, 8320(%r9,%rax)
	vmovdqu64	8384(%rdi,%rax), %zmm22
	vmovdqu64	28864(%rdi,%rax), %zmm23
	vpternlogq	$150, 49344(%rdi,%rax), %zmm23, %zmm22
	vmovdqu64	69824(%rdi,%rax), %zmm23
	vpternlogq	$150, 90304(%rdi,%rax), %zmm23, %zmm22
	vmovdqa64	%zmm22, 8384(%r9,%rax)
	addl	$256, %eax
	cmpl	$4096, %eax
	jb	.Lfused_par_2
	xorl	%eax, %eax
	.p2align	4
.Lfused_par_3:
	vmovdqu64	12288(%rdi,%rax), %zmm16
	vmovdqu64	32768(%rdi,%rax), %zmm17
	vpternlogq	$150, 53248(%rdi,%rax), %zmm17, %zmm16
	vmovdqu64	73728(%rdi,%rax), %zmm17
	vpternlogq	$150, 94208(%rdi,%rax), %zmm17, %zmm16
	vmovdqa64	%zmm16, 12288(%r9,%rax)
	vmovdqu64	12352(%rdi,%rax), %zmm18
	vmovdqu64	32832(%rdi,%rax), %zmm19
	vpternlogq	$150, 53312(%rdi,%rax), %zmm19, %zmm18
	vmovdqu64	73792(%rdi,%rax), %zmm19
	vpternlogq	$150, 94272(%rdi,%rax), %zmm19, %zmm18
	vmovdqa64	%zmm18, 12352(%r9,%rax)
	vmovdqu64	12416(%rdi,%rax), %zmm20
	vmovdqu64	32896(%rdi,%rax), %zmm21
	vpternlogq	$150, 53376(%rdi,%rax), %zmm21, %zmm20
	vmovdqu64	73856(%rdi,%rax), %zmm21
	vpternlogq	$150, 94336(%rdi,%rax), %zmm21, %zmm20
	vmovdqa64	%zmm20, 12416(%r9,%rax)
	vmovdqu64	12480(%rdi,%rax), %zmm22
	vmovdqu64	32960(%rdi,%rax), %zmm23
	vpternlogq	$150, 53440(%rdi,%rax), %zmm23, %zmm22
	vmovdqu64	73920(%rdi,%rax), %zmm23
	vpternlogq	$150, 94400(%rdi,%rax), %zmm23, %zmm22
	vmovdqa64	%zmm22, 12480(%r9,%rax)
	addl	$256, %eax
	cmpl	$4096, %eax
	jb	.Lfused_par_3
	xorl	%eax, %eax
	.p2align	4
.Lfused_par_4:
	vmovdqu64	16384(%rdi,%rax), %zmm16
	vmovdqu64	36864(%rdi,%rax), %zmm17
	vpternlogq	$150, 57344(%rdi,%rax), %zmm17, %zmm16
	vmovdqu64	77824(%rdi,%rax), %zmm17
	vpternlogq	$150, 98304(%rdi,%rax), %zmm17, %zmm16
	vmovdqa64	%zmm16, 16384(%r9,%rax)
	vmovdqu64	16448(%rdi,%rax), %zmm18
	vmovdqu64	36928(%rdi,%rax), %zmm19
	vpternlogq	$150, 57408(%rdi,%rax), %zmm19, %zmm18
	vmovdqu64	77888(%rdi,%rax), %zmm19
	vpternlogq	$150, 98368(%rdi,%rax), %zmm19, %zmm18
	vmovdqa64	%zmm18, 16448(%r9,%rax)
	vmovdqu64	16512(%rdi,%rax), %zmm20
	vmovdqu64	36992(%rdi,%rax), %zmm21
	vpternlogq	$150, 57472(%rdi,%rax), %zmm21, %zmm20
	vmovdqu64	77952(%rdi,%rax), %zmm21
	vpternlogq	$150, 98432(%rdi,%rax), %zmm21, %zmm20
	vmovdqa64	%zmm20, 16512(%r9,%rax)
	vmovdqu64	16576(%rdi,%rax), %zmm22
	vmovdqu64	37056(%rdi,%rax), %zmm23
	vpternlogq	$150, 57536(%rdi,%rax), %zmm23, %zmm22
	vmovdqu64	78016(%rdi,%rax), %zmm23
	vpternlogq	$150, 98496(%rdi,%rax), %zmm23, %zmm22
	vmovdqa64	%zmm22, 16576(%r9,%rax)
	addl	$256, %eax
	cmpl	$4096, %eax
	jb	.Lfused_par_4
	vmovdqa64	4032(%r9), %zmm16
	vmovdqa64	8128(%r9), %zmm17
	vmovdqa64	12224(%r9), %zmm18
	vmovdqa64	16320(%r9), %zmm19
	vmovdqa64	20416(%r9), %zmm20
	xorl	%eax, %eax
	.p2align	4
.Lfused_theta:
	vmovdqa64	(%r9,%rax), %zmm21
	vmovdqa64	4096(%r9,%rax), %zmm22
	vmovdqa64	8192(%r9,%rax), %zmm23
	vmovdqa64	12288(%r9,%rax), %zmm24
	vmovdqa64	16384(%r9,%rax), %zmm25
	vpxorq	%zmm25, %zmm17, %zmm28
	vmovdqa64	%zmm28, (%r9,%rax)
	vpxorq	%zmm21, %zmm18, %zmm28
	vmovdqa64	%zmm28, 4096(%r9,%rax)
	vpxorq	%zmm22, %zmm19, %zmm28
	vmovdqa64	%zmm28, 8192(%r9,%rax)
	vpxorq	%zmm23, %zmm20, %zmm28
	vmovdqa64	%zmm28, 12288(%r9,%rax)
	vpxorq	%zmm24, %zmm16, %zmm28
	vmovdqa64	%zmm28, 16384(%r9,%rax)
	vmovdqa64	64(%r9,%rax), %zmm16
	vmovdqa64	4160(%r9,%rax), %zmm17
	vmovdqa64	8256(%r9,%rax), %zmm18
	vmovdqa64	12352(%r9,%rax), %zmm19
	vmovdqa64	16448(%r9,%rax), %zmm20
	vpxorq	%zmm20, %zmm22, %zmm28
	vmovdqa64	%zmm28, 64(%r9,%rax)
	vpxorq	%zmm16, %zmm23, %zmm28
	vmovdqa64	%zmm28, 4160(%r9,%rax)
	vpxorq	%zmm17, %zmm24, %zmm28
	vmovdqa64	%zmm28, 8256(%r9,%rax)
	vpxorq	%zmm18, %zmm25, %zmm28
	vmovdqa64	%zmm28, 12352(%r9,%rax)
	vpxorq	%zmm19, %zmm21, %zmm28
	vmovdqa64	%zmm28, 16448(%r9,%rax)
	addl	$128, %eax
	cmpl	$4096, %eax
	jb	.Lfused_theta
	xorl	%eax, %eax
.Lfused_row_0_0:
	vmovdqu64	(%rdi,%rax), %zmm0
	vpxorq	(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, (%rdx,%rax)
	vmovdqu64	25856(%rdi,%rax), %zmm1
	vpxorq	5376(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 4096(%rdx,%rax)
	vmovdqu64	50496(%rdi,%rax), %zmm2
	vpxorq	9536(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 8192(%rdx,%rax)
	vmovdqu64	76480(%rdi,%rax), %zmm3
	vpxorq	15040(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 12288(%rdx,%rax)
	vmovdqu64	101504(%rdi,%rax), %zmm4
	vpxorq	19584(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 16384(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, (%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 4096(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 8192(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 12288(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 16384(%rsi,%rax)
	addl	$64, %eax
	cmpl	$896, %eax
	jb	.Lfused_row_0_0
.Lfused_row_0_14:
	vmovdqu64	(%rdi,%rax), %zmm0
	vpxorq	(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, (%rdx,%rax)
	vmovdqu64	25856(%rdi,%rax), %zmm1
	vpxorq	5376(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 4096(%rdx,%rax)
	vmovdqu64	50496(%rdi,%rax), %zmm2
	vpxorq	9536(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 8192(%rdx,%rax)
	vmovdqu64	76480(%rdi,%rax), %zmm3
	vpxorq	15040(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 12288(%rdx,%rax)
	vmovdqu64	97408(%rdi,%rax), %zmm4
	vpxorq	15488(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 16384(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, (%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 4096(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 8192(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 12288(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 16384(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1344, %eax
	jb	.Lfused_row_0_14
.Lfused_row_0_21:
	vmovdqu64	(%rdi,%rax), %zmm0
	vpxorq	(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, (%rdx,%rax)
	vmovdqu64	25856(%rdi,%rax), %zmm1
	vpxorq	5376(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 4096(%rdx,%rax)
	vmovdqu64	50496(%rdi,%rax), %zmm2
	vpxorq	9536(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 8192(%rdx,%rax)
	vmovdqu64	72384(%rdi,%rax), %zmm3
	vpxorq	10944(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 12288(%rdx,%rax)
	vmovdqu64	97408(%rdi,%rax), %zmm4
	vpxorq	15488(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 16384(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, (%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 4096(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 8192(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 12288(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 16384(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2752, %eax
	jb	.Lfused_row_0_21
.Lfused_row_0_43:
	vmovdqu64	(%rdi,%rax), %zmm0
	vpxorq	(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, (%rdx,%rax)
	vmovdqu64	25856(%rdi,%rax), %zmm1
	vpxorq	5376(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 4096(%rdx,%rax)
	vmovdqu64	46400(%rdi,%rax), %zmm2
	vpxorq	5440(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 8192(%rdx,%rax)
	vmovdqu64	72384(%rdi,%rax), %zmm3
	vpxorq	10944(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 12288(%rdx,%rax)
	vmovdqu64	97408(%rdi,%rax), %zmm4
	vpxorq	15488(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 16384(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, (%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 4096(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 8192(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 12288(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 16384(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2816, %eax
	jb	.Lfused_row_0_43
.Lfused_row_0_44:
	vmovdqu64	(%rdi,%rax), %zmm0
	vpxorq	(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, (%rdx,%rax)
	vmovdqu64	21760(%rdi,%rax), %zmm1
	vpxorq	1280(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 4096(%rdx,%rax)
	vmovdqu64	46400(%rdi,%rax), %zmm2
	vpxorq	5440(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 8192(%rdx,%rax)
	vmovdqu64	72384(%rdi,%rax), %zmm3
	vpxorq	10944(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 12288(%rdx,%rax)
	vmovdqu64	97408(%rdi,%rax), %zmm4
	vpxorq	15488(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 16384(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, (%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 4096(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 8192(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 12288(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 16384(%rsi,%rax)
	addl	$64, %eax
	cmpl	$4096, %eax
	jb	.Lfused_row_0_44
	xorl	%eax, %eax
.Lfused_row_1_0:
	vmovdqu64	14592(%rdi,%rax), %zmm0
	vpxorq	14592(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	39680(%rdi,%rax), %zmm1
	vpxorq	19200(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	44864(%rdi,%rax), %zmm2
	vpxorq	3904(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	66752(%rdi,%rax), %zmm3
	vpxorq	5312(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	90304(%rdi,%rax), %zmm4
	vpxorq	8384(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$192, %eax
	jb	.Lfused_row_1_0
.Lfused_row_1_3:
	vmovdqu64	14592(%rdi,%rax), %zmm0
	vpxorq	14592(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	39680(%rdi,%rax), %zmm1
	vpxorq	19200(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	40768(%rdi,%rax), %zmm2
	vpxorq	-192(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	66752(%rdi,%rax), %zmm3
	vpxorq	5312(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	90304(%rdi,%rax), %zmm4
	vpxorq	8384(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1280, %eax
	jb	.Lfused_row_1_3
.Lfused_row_1_20:
	vmovdqu64	14592(%rdi,%rax), %zmm0
	vpxorq	14592(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	35584(%rdi,%rax), %zmm1
	vpxorq	15104(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	40768(%rdi,%rax), %zmm2
	vpxorq	-192(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	66752(%rdi,%rax), %zmm3
	vpxorq	5312(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	90304(%rdi,%rax), %zmm4
	vpxorq	8384(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1792, %eax
	jb	.Lfused_row_1_20
.Lfused_row_1_28:
	vmovdqu64	10496(%rdi,%rax), %zmm0
	vpxorq	10496(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	35584(%rdi,%rax), %zmm1
	vpxorq	15104(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	40768(%rdi,%rax), %zmm2
	vpxorq	-192(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	66752(%rdi,%rax), %zmm3
	vpxorq	5312(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	90304(%rdi,%rax), %zmm4
	vpxorq	8384(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2880, %eax
	jb	.Lfused_row_1_28
.Lfused_row_1_45:
	vmovdqu64	10496(%rdi,%rax), %zmm0
	vpxorq	10496(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	35584(%rdi,%rax), %zmm1
	vpxorq	15104(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	40768(%rdi,%rax), %zmm2
	vpxorq	-192(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	62656(%rdi,%rax), %zmm3
	vpxorq	1216(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	90304(%rdi,%rax), %zmm4
	vpxorq	8384(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$3904, %eax
	jb	.Lfused_row_1_45
.Lfused_row_1_61:
	vmovdqu64	10496(%rdi,%rax), %zmm0
	vpxorq	10496(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 20480(%rdx,%rax)
	vmovdqu64	35584(%rdi,%rax), %zmm1
	vpxorq	15104(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 24576(%rdx,%rax)
	vmovdqu64	40768(%rdi,%rax), %zmm2
	vpxorq	-192(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 28672(%rdx,%rax)
	vmovdqu64	62656(%rdi,%rax), %zmm3
	vpxorq	1216(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 32768(%rdx,%rax)
	vmovdqu64	86208(%rdi,%rax), %zmm4
	vpxorq	4288(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 36864(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 20480(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 24576(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 28672(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 32768(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 36864(%rsi,%rax)
	addl	$64, %eax
	cmpl	$4096, %eax
	jb	.Lfused_row_1_61
	xorl	%eax, %eax
.Lfused_row_2_0:
	vmovdqu64	8128(%rdi,%rax), %zmm0
	vpxorq	8128(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	32384(%rdi,%rax), %zmm1
	vpxorq	11904(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	55744(%rdi,%rax), %zmm2
	vpxorq	14784(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	81408(%rdi,%rax), %zmm3
	vpxorq	19968(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	84864(%rdi,%rax), %zmm4
	vpxorq	2944(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$64, %eax
	jb	.Lfused_row_2_0
.Lfused_row_2_1:
	vmovdqu64	4032(%rdi,%rax), %zmm0
	vpxorq	4032(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	32384(%rdi,%rax), %zmm1
	vpxorq	11904(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	55744(%rdi,%rax), %zmm2
	vpxorq	14784(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	81408(%rdi,%rax), %zmm3
	vpxorq	19968(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	84864(%rdi,%rax), %zmm4
	vpxorq	2944(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$384, %eax
	jb	.Lfused_row_2_1
.Lfused_row_2_6:
	vmovdqu64	4032(%rdi,%rax), %zmm0
	vpxorq	4032(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	28288(%rdi,%rax), %zmm1
	vpxorq	7808(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	55744(%rdi,%rax), %zmm2
	vpxorq	14784(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	81408(%rdi,%rax), %zmm3
	vpxorq	19968(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	84864(%rdi,%rax), %zmm4
	vpxorq	2944(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$512, %eax
	jb	.Lfused_row_2_6
.Lfused_row_2_8:
	vmovdqu64	4032(%rdi,%rax), %zmm0
	vpxorq	4032(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	28288(%rdi,%rax), %zmm1
	vpxorq	7808(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	55744(%rdi,%rax), %zmm2
	vpxorq	14784(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	77312(%rdi,%rax), %zmm3
	vpxorq	15872(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	84864(%rdi,%rax), %zmm4
	vpxorq	2944(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1152, %eax
	jb	.Lfused_row_2_8
.Lfused_row_2_18:
	vmovdqu64	4032(%rdi,%rax), %zmm0
	vpxorq	4032(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	28288(%rdi,%rax), %zmm1
	vpxorq	7808(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	55744(%rdi,%rax), %zmm2
	vpxorq	14784(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	77312(%rdi,%rax), %zmm3
	vpxorq	15872(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	80768(%rdi,%rax), %zmm4
	vpxorq	-1152(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1600, %eax
	jb	.Lfused_row_2_18
.Lfused_row_2_25:
	vmovdqu64	4032(%rdi,%rax), %zmm0
	vpxorq	4032(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 40960(%rdx,%rax)
	vmovdqu64	28288(%rdi,%rax), %zmm1
	vpxorq	7808(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 45056(%rdx,%rax)
	vmovdqu64	51648(%rdi,%rax), %zmm2
	vpxorq	10688(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 49152(%rdx,%rax)
	vmovdqu64	77312(%rdi,%rax), %zmm3
	vpxorq	15872(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 53248(%rdx,%rax)
	vmovdqu64	80768(%rdi,%rax), %zmm4
	vpxorq	-1152(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 57344(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 40960(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 45056(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 49152(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 53248(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 57344(%rsi,%rax)
	addl	$64, %eax
	cmpl	$4096, %eax
	jb	.Lfused_row_2_25
	xorl	%eax, %eax
.Lfused_row_3_0:
	vmovdqu64	18752(%rdi,%rax), %zmm0
	vpxorq	18752(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	22272(%rdi,%rax), %zmm1
	vpxorq	1792(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	48512(%rdi,%rax), %zmm2
	vpxorq	7552(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	72768(%rdi,%rax), %zmm3
	vpxorq	11328(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	94720(%rdi,%rax), %zmm4
	vpxorq	12800(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$640, %eax
	jb	.Lfused_row_3_0
.Lfused_row_3_10:
	vmovdqu64	18752(%rdi,%rax), %zmm0
	vpxorq	18752(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	22272(%rdi,%rax), %zmm1
	vpxorq	1792(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	44416(%rdi,%rax), %zmm2
	vpxorq	3456(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	72768(%rdi,%rax), %zmm3
	vpxorq	11328(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	94720(%rdi,%rax), %zmm4
	vpxorq	12800(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$960, %eax
	jb	.Lfused_row_3_10
.Lfused_row_3_15:
	vmovdqu64	18752(%rdi,%rax), %zmm0
	vpxorq	18752(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	22272(%rdi,%rax), %zmm1
	vpxorq	1792(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	44416(%rdi,%rax), %zmm2
	vpxorq	3456(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	68672(%rdi,%rax), %zmm3
	vpxorq	7232(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	94720(%rdi,%rax), %zmm4
	vpxorq	12800(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$1728, %eax
	jb	.Lfused_row_3_15
.Lfused_row_3_27:
	vmovdqu64	14656(%rdi,%rax), %zmm0
	vpxorq	14656(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	22272(%rdi,%rax), %zmm1
	vpxorq	1792(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	44416(%rdi,%rax), %zmm2
	vpxorq	3456(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	68672(%rdi,%rax), %zmm3
	vpxorq	7232(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	94720(%rdi,%rax), %zmm4
	vpxorq	12800(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2304, %eax
	jb	.Lfused_row_3_27
.Lfused_row_3_36:
	vmovdqu64	14656(%rdi,%rax), %zmm0
	vpxorq	14656(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	18176(%rdi,%rax), %zmm1
	vpxorq	-2304(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	44416(%rdi,%rax), %zmm2
	vpxorq	3456(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	68672(%rdi,%rax), %zmm3
	vpxorq	7232(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	94720(%rdi,%rax), %zmm4
	vpxorq	12800(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$3584, %eax
	jb	.Lfused_row_3_36
.Lfused_row_3_56:
	vmovdqu64	14656(%rdi,%rax), %zmm0
	vpxorq	14656(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 61440(%rdx,%rax)
	vmovdqu64	18176(%rdi,%rax), %zmm1
	vpxorq	-2304(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 65536(%rdx,%rax)
	vmovdqu64	44416(%rdi,%rax), %zmm2
	vpxorq	3456(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 69632(%rdx,%rax)
	vmovdqu64	68672(%rdi,%rax), %zmm3
	vpxorq	7232(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 73728(%rdx,%rax)
	vmovdqu64	90624(%rdi,%rax), %zmm4
	vpxorq	8704(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 77824(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 61440(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 65536(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 69632(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 73728(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 77824(%rsi,%rax)
	addl	$64, %eax
	cmpl	$4096, %eax
	jb	.Lfused_row_3_56
	xorl	%eax, %eax
.Lfused_row_4_0:
	vmovdqu64	8320(%rdi,%rax), %zmm0
	vpxorq	8320(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	33344(%rdi,%rax), %zmm1
	vpxorq	12864(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	58944(%rdi,%rax), %zmm2
	vpxorq	17984(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	62912(%rdi,%rax), %zmm3
	vpxorq	1472(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	89984(%rdi,%rax), %zmm4
	vpxorq	8064(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$128, %eax
	jb	.Lfused_row_4_0
.Lfused_row_4_2:
	vmovdqu64	8320(%rdi,%rax), %zmm0
	vpxorq	8320(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	33344(%rdi,%rax), %zmm1
	vpxorq	12864(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	58944(%rdi,%rax), %zmm2
	vpxorq	17984(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	62912(%rdi,%rax), %zmm3
	vpxorq	1472(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	85888(%rdi,%rax), %zmm4
	vpxorq	3968(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2496, %eax
	jb	.Lfused_row_4_2
.Lfused_row_4_39:
	vmovdqu64	8320(%rdi,%rax), %zmm0
	vpxorq	8320(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	33344(%rdi,%rax), %zmm1
	vpxorq	12864(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	54848(%rdi,%rax), %zmm2
	vpxorq	13888(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	62912(%rdi,%rax), %zmm3
	vpxorq	1472(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	85888(%rdi,%rax), %zmm4
	vpxorq	3968(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$2624, %eax
	jb	.Lfused_row_4_39
.Lfused_row_4_41:
	vmovdqu64	8320(%rdi,%rax), %zmm0
	vpxorq	8320(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	33344(%rdi,%rax), %zmm1
	vpxorq	12864(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	54848(%rdi,%rax), %zmm2
	vpxorq	13888(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	58816(%rdi,%rax), %zmm3
	vpxorq	-2624(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	85888(%rdi,%rax), %zmm4
	vpxorq	3968(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$3520, %eax
	jb	.Lfused_row_4_41
.Lfused_row_4_55:
	vmovdqu64	8320(%rdi,%rax), %zmm0
	vpxorq	8320(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	29248(%rdi,%rax), %zmm1
	vpxorq	8768(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	54848(%rdi,%rax), %zmm2
	vpxorq	13888(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	58816(%rdi,%rax), %zmm3
	vpxorq	-2624(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	85888(%rdi,%rax), %zmm4
	vpxorq	3968(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$3968, %eax
	jb	.Lfused_row_4_55
.Lfused_row_4_62:
	vmovdqu64	4224(%rdi,%rax), %zmm0
	vpxorq	4224(%r9,%rax), %zmm0, %zmm0
	vmovntdq	%zmm0, 81920(%rdx,%rax)
	vmovdqu64	29248(%rdi,%rax), %zmm1
	vpxorq	8768(%r9,%rax), %zmm1, %zmm1
	vmovntdq	%zmm1, 86016(%rdx,%rax)
	vmovdqu64	54848(%rdi,%rax), %zmm2
	vpxorq	13888(%r9,%rax), %zmm2, %zmm2
	vmovntdq	%zmm2, 90112(%rdx,%rax)
	vmovdqu64	58816(%rdi,%rax), %zmm3
	vpxorq	-2624(%r9,%rax), %zmm3, %zmm3
	vmovntdq	%zmm3, 94208(%rdx,%rax)
	vmovdqu64	85888(%rdi,%rax), %zmm4
	vpxorq	3968(%r9,%rax), %zmm4, %zmm4
	vmovntdq	%zmm4, 98304(%rdx,%rax)
	vmovdqa64	%zmm0, %zmm5
	vmovdqa64	%zmm1, %zmm6
	vpternlogq	$210, %zmm2, %zmm1, %zmm0
	vmovdqu64	%zmm0, 81920(%rsi,%rax)
	vpternlogq	$210, %zmm3, %zmm2, %zmm1
	vmovdqu64	%zmm1, 86016(%rsi,%rax)
	vpternlogq	$210, %zmm4, %zmm3, %zmm2
	vmovdqu64	%zmm2, 90112(%rsi,%rax)
	vpternlogq	$210, %zmm5, %zmm4, %zmm3
	vmovdqu64	%zmm3, 94208(%rsi,%rax)
	vpternlogq	$210, %zmm6, %zmm5, %zmm4
	vmovdqu64	%zmm4, 98304(%rsi,%rax)
	addl	$64, %eax
	cmpl	$4096, %eax
	jb	.Lfused_row_4_62
	addq	$20544, %rsp
	.cfi_adjust_cfa_offset -20544
	vzeroupper
	retq
	.cfi_endproc
.Ltmp0:
	.size	rf_fused_round, .Ltmp0-rf_fused_round

	.text
