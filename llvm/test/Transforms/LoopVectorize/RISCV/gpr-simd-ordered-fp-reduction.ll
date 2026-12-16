; RUN: opt -passes=loop-vectorize -mtriple=riscv32 \
; RUN:   -mattr=+m,+c,+zfinx,+zhinx,+xgap,+xpulpv,+xpulpf16alt,+xpulpfvec \
; RUN:   -riscv-pulp-vectorize -S < %s | FileCheck %s
; RUN: opt -passes=loop-vectorize -mtriple=riscv32 \
; RUN:   -mattr=+m,+zhinx,+xcvsimd,+xcvmac,+xcvhv,+xcvbfv \
; RUN:   -riscv-xcv-packed-fp-vectorize -S < %s | FileCheck %s

; An FP reduction without reassoc, Acc += x*y, in a GPR vector (GAP9 PULP,
; CORE-V packed FP) is not vectorized as an in-order reduction: that would be
; a <2 x bfloat> fmul and one scalar fadd per lane, the multiply rounded
; apart from the add, where contraction makes the scalar loop one fmadd per
; element (rounded once, as GAP9 GCC). The scalar loop is kept.

; CHECK-LABEL: @dot_bf16(
; CHECK-NOT:   vector.body:
; CHECK-NOT:   @llvm.vector.reduce.fadd
; CHECK:       fmul contract bfloat
; CHECK:       fadd contract bfloat
define bfloat @dot_bf16(ptr noalias %a, ptr noalias %b, i32 %n, bfloat %bias) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi bfloat [ %bias, %entry ], [ %acc.next, %loop ]
  %pa = getelementptr inbounds bfloat, ptr %a, i32 %i
  %pb = getelementptr inbounds bfloat, ptr %b, i32 %i
  %va = load bfloat, ptr %pa, align 2
  %vb = load bfloat, ptr %pb, align 2
  %m = fmul contract bfloat %va, %vb
  %acc.next = fadd contract bfloat %acc, %m
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi bfloat [ %bias, %entry ], [ %acc.next, %loop ]
  ret bfloat %r
}

; CHECK-LABEL: @dot_half(
; CHECK-NOT:   vector.body:
; CHECK-NOT:   @llvm.vector.reduce.fadd
; CHECK:       fmul contract half
; CHECK:       fadd contract half
define half @dot_half(ptr noalias %a, ptr noalias %b, i32 %n, half %bias) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi half [ %bias, %entry ], [ %acc.next, %loop ]
  %pa = getelementptr inbounds half, ptr %a, i32 %i
  %pb = getelementptr inbounds half, ptr %b, i32 %i
  %va = load half, ptr %pa, align 2
  %vb = load half, ptr %pb, align 2
  %m = fmul contract half %va, %vb
  %acc.next = fadd contract half %acc, %m
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi half [ %bias, %entry ], [ %acc.next, %loop ]
  ret half %r
}
