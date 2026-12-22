# Affine chi products for four 3200-word rows, in the power basis.
# SysV AMD64: rdi points to out[8][3][8], rsi,rdx,rcx,r8 to A,B,C,D.
# zmm0..23 hold the eight (low, mixed, high) unreduced products.
# zmm24..31 hold at most four pairs of operands or three and two products.
# The slabs at words 0 and 640 are multiplied, with high words 1600 later.
# Combining the low and high inputs before the linear maps preserves XOR.

    .text
    .p2align 5
    .globl rf_cycle_products
    .hidden rf_cycle_products
    .type rf_cycle_products,@function
rf_cycle_products:
    .cfi_startproc
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
    vpxord %zmm\r, %zmm\r, %zmm\r
    .endr

    .macro rf_cp_load base,x,y,offset,mixed
    vmovdqu64 \offset(\base,%rax), %zmm\x
    vmovdqu64 5120+\offset(\base,%rax), %zmm\y
    .if \mixed
    vpxorq 12800(\base,%rax), %zmm\x, %zmm\x
    vpxorq 17920(\base,%rax), %zmm\y, %zmm\y
    .endif
    .endm

    .macro rf_cp_product x,y,target
    vpclmulqdq $0,  %zmm\y, %zmm\x, %zmm30
    vpclmulqdq $17, %zmm\y, %zmm\x, %zmm31
    vpternlogq $150, %zmm30, %zmm31, %zmm\target
    .endm

    .macro rf_cp_limb offset,mixed,t0,t1,t2,t3,t4,t5,t6,t7
    rf_cp_load %rsi,24,25,\offset,\mixed
    rf_cp_load %rdx,26,27,\offset,\mixed
    rf_cp_product 24,25,\t0
    rf_cp_product 26,27,\t4
    vpxorq %zmm24, %zmm26, %zmm28
    vpxorq %zmm25, %zmm27, %zmm29
    rf_cp_product 28,29,\t1
    rf_cp_load %rcx,28,29,\offset,\mixed
    rf_cp_product 28,29,\t2
    vpxorq %zmm28, %zmm24, %zmm24
    vpxorq %zmm29, %zmm25, %zmm25
    rf_cp_product 24,25,\t5
    # D is used only in C+D and B+D. Form both in place before
    # reclaiming zmm30..31 for the products.
    rf_cp_load %r8,30,31,\offset,\mixed
    vpxorq %zmm30, %zmm28, %zmm28
    vpxorq %zmm31, %zmm29, %zmm29
    vpxorq %zmm30, %zmm26, %zmm26
    vpxorq %zmm31, %zmm27, %zmm27
    rf_cp_product 28,29,\t3
    rf_cp_product 26,27,\t6
    vpxorq %zmm26, %zmm24, %zmm24
    vpxorq %zmm27, %zmm25, %zmm25
    rf_cp_product 24,25,\t7
    .endm

    xorl %eax, %eax
    .p2align 5
.Lrf_cp_rows:
    rf_cp_limb 0,0,0,3,6,9,12,15,18,21
    rf_cp_limb 12800,0,2,5,8,11,14,17,20,23
    rf_cp_limb 0,1,1,4,7,10,13,16,19,22
    addl $64, %eax
    cmpl $5120, %eax
    jb .Lrf_cp_rows
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
    vmovdqu64 %zmm\r, 64*\r(%rdi)
    .endr
    retq
    .cfi_endproc
    .size rf_cycle_products, .-rf_cycle_products
    .purgem rf_cp_limb
    .purgem rf_cp_product
    .purgem rf_cp_load
