; RUN: opt -passes=loop-vectorize -mtriple=riscv32 \
; RUN:   -mattr=+m,+zhinx,+xcvsimd,+xcvmac,+xcvhv -riscv-xcv-packed-fp-vectorize \
; RUN:   -S < %s | FileCheck %s
; RUN: opt -passes=loop-vectorize -mtriple=riscv32 -mattr=+m,+c,+xgap,+xpulpv \
; RUN:   -riscv-pulp-vectorize -S < %s | FileCheck %s
; RUN: opt -passes=loop-vectorize -mtriple=riscv32 -mattr=+m,+c,+xgap,+xpulpv \
; RUN:   -riscv-pulp-vectorize=false -S < %s | FileCheck %s --check-prefix=NOVEC

; A dot product of i16 arrays into an i32: vectorized by the i16 loads (two
; lanes, a GPR), with the reduction in the loop, which is a pv.sdotsp.h /
; cv.sdotsp.h per iteration. -riscv-pulp-vectorize=false: not vectorized.

; CHECK-LABEL: @dot(
; CHECK:       vector.body:
; CHECK:         [[A:%.*]] = load <2 x i16>
; CHECK:         [[B:%.*]] = load <2 x i16>
; CHECK-DAG:     sext <2 x i16> [[A]] to <2 x i32>
; CHECK-DAG:     sext <2 x i16> [[B]] to <2 x i32>
; CHECK:         [[M:%.*]] = mul nsw <2 x i32>
; CHECK:         [[R:%.*]] = call i32 @llvm.vector.reduce.add.v2i32(<2 x i32> [[M]])
; CHECK:         add i32 {{.*}}[[R]]
; NOVEC-LABEL: @dot(
; NOVEC-NOT:   vector.body:
define i32 @dot(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  %pa = getelementptr inbounds i16, ptr %a, i32 %i
  %pb = getelementptr inbounds i16, ptr %b, i32 %i
  %va = load i16, ptr %pa, align 2
  %vb = load i16, ptr %pb, align 2
  %ea = sext i16 %va to i32
  %eb = sext i16 %vb to i32
  %m = mul nsw i32 %eb, %ea
  %s.next = add nsw i32 %m, %s
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  ret i32 %r
}

; i8 lanes: four per GPR (pv.sdotsp.b / cv.sdotsp.b)
; CHECK-LABEL: @dot8(
; CHECK:       vector.body:
; CHECK:         call i32 @llvm.vector.reduce.add.v4i32(<4 x i32>
define i32 @dot8(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  %pa = getelementptr inbounds i8, ptr %a, i32 %i
  %pb = getelementptr inbounds i8, ptr %b, i32 %i
  %va = load i8, ptr %pa, align 1
  %vb = load i8, ptr %pb, align 1
  %ea = sext i8 %va to i32
  %eb = sext i8 %vb to i32
  %m = mul nsw i32 %eb, %ea
  %s.next = add nsw i32 %m, %s
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  ret i32 %r
}

; The i32 operations of a loop over i8 loads have no GPR vector form: not
; vectorized (by its i8 loads, a <4 x i32> scalarized)
; CHECK-LABEL: @widen(
; CHECK-NOT:   vector.body:
; CHECK:       ret void
define void @widen(ptr noalias %out, ptr noalias %a, i32 %bias, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pa = getelementptr inbounds i8, ptr %a, i32 %i
  %va = load i8, ptr %pa, align 1
  %ea = sext i8 %va to i32
  %v = add nsw i32 %ea, %bias
  %sh = shl i32 %v, 3
  %po = getelementptr inbounds i32, ptr %out, i32 %i
  store i32 %sh, ptr %po, align 4
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
