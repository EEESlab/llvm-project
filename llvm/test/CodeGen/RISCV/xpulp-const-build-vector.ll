; RUN: llc --asm-verbose=0 -mtriple=riscv32 -mattr=+m,+xpulpv -verify-machineinstrs < %s | FileCheck %s

; A constant v4i8 / v2i16 BUILD_VECTOR is one 32-bit immediate in a GPR (as
; GAP9 GCC materializes it), not pv.packhi.b + pv.packlo.b (pv.pack.h) of the
; elements: in a loop nest those were rebuilt in the inner loop body on every
; iteration (SQ8 average pooling: the C0..C3 byte selectors of pv.sdotup.b).

declare i32 @llvm.riscv.pulp.sdotup4(<4 x i8>, <4 x i8>, i32)

define <4 x i8> @v4i8_const() {
; CHECK-LABEL: v4i8_const:
; CHECK:         lui a0, 16432
; CHECK-NEXT:    addi a0, a0, 513
; CHECK-NEXT:    ret
  ret <4 x i8> <i8 1, i8 2, i8 3, i8 4>
}

define <2 x i16> @v2i16_const() {
; CHECK-LABEL: v2i16_const:
; CHECK:         lui a0, 96
; CHECK-NEXT:    addi a0, a0, -1
; CHECK-NEXT:    ret
  ret <2 x i16> <i16 -1, i16 5>
}

; Inner loop body: one load and four dot products, the four selectors held in
; registers set up before the loop nest.
define void @sum_bytes(ptr %in, ptr %out, i32 %n, i32 %m, i32 %stride) {
; CHECK-LABEL: sum_bytes:
; CHECK-NOT:     pv.pack
; CHECK:         li [[C0:[a-z0-9]+]], 1
; CHECK:         li [[C1:[a-z0-9]+]], 256
; CHECK:         lui [[C2:[a-z0-9]+]], 16
; CHECK:         lui [[C3:[a-z0-9]+]], 4096
; CHECK-NOT:     pv.pack
; CHECK:         p.lw [[X:[a-z0-9]+]], 4([[P:[a-z0-9]+]]!)
; CHECK-NEXT:    pv.sdotup.b {{[a-z0-9]+}}, [[X]], [[C0]]
; CHECK-NEXT:    pv.sdotup.b {{[a-z0-9]+}}, [[X]], [[C1]]
; CHECK-NEXT:    pv.sdotup.b {{[a-z0-9]+}}, [[X]], [[C2]]
; CHECK-NEXT:  .LBB2_{{[0-9]+}}:
; CHECK-NEXT:    pv.sdotup.b {{[a-z0-9]+}}, [[X]], [[C3]]
; CHECK-NOT:     pv.pack
; CHECK:         ret
entry:
  %cmp.m = icmp sgt i32 %m, 0
  br i1 %cmp.m, label %outer, label %exit

outer:
  %j = phi i32 [ 0, %entry ], [ %j.next, %outer.latch ]
  %o = phi ptr [ %out, %entry ], [ %o.next, %outer.latch ]
  %row.off = mul i32 %j, %stride
  %row = getelementptr inbounds i8, ptr %in, i32 %row.off
  %cmp.n = icmp sgt i32 %n, 0
  br i1 %cmp.n, label %inner, label %outer.latch

inner:
  %i = phi i32 [ 0, %outer ], [ %i.next, %inner ]
  %s0 = phi i32 [ 0, %outer ], [ %s0.n, %inner ]
  %s1 = phi i32 [ 0, %outer ], [ %s1.n, %inner ]
  %s2 = phi i32 [ 0, %outer ], [ %s2.n, %inner ]
  %s3 = phi i32 [ 0, %outer ], [ %s3.n, %inner ]
  %p = getelementptr inbounds <4 x i8>, ptr %row, i32 %i
  %x = load <4 x i8>, ptr %p, align 4
  %s0.n = tail call i32 @llvm.riscv.pulp.sdotup4(<4 x i8> %x, <4 x i8> <i8 1, i8 0, i8 0, i8 0>, i32 %s0)
  %s1.n = tail call i32 @llvm.riscv.pulp.sdotup4(<4 x i8> %x, <4 x i8> <i8 0, i8 1, i8 0, i8 0>, i32 %s1)
  %s2.n = tail call i32 @llvm.riscv.pulp.sdotup4(<4 x i8> %x, <4 x i8> <i8 0, i8 0, i8 1, i8 0>, i32 %s2)
  %s3.n = tail call i32 @llvm.riscv.pulp.sdotup4(<4 x i8> %x, <4 x i8> <i8 0, i8 0, i8 0, i8 1>, i32 %s3)
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %inner.exit, label %inner

inner.exit:
  %a = add i32 %s0.n, %s1.n
  %b = add i32 %s2.n, %s3.n
  %r = add i32 %a, %b
  br label %outer.latch

outer.latch:
  %res = phi i32 [ 0, %outer ], [ %r, %inner.exit ]
  store i32 %res, ptr %o, align 4
  %o.next = getelementptr inbounds i32, ptr %o, i32 1
  %j.next = add nuw nsw i32 %j, 1
  %done.m = icmp eq i32 %j.next, %m
  br i1 %done.m, label %exit, label %outer

exit:
  ret void
}
