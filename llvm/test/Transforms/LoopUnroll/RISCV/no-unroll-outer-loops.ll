; RUN: opt -passes=loop-unroll -mtriple=riscv32 -mattr=+xpulpv -S < %s \
; RUN:   | FileCheck %s --check-prefix=KEEP
; RUN: opt -passes=loop-unroll -mtriple=riscv32 -mattr=+xpulpv -S < %s \
; RUN:   -riscv-no-unroll-outer-loops=false | FileCheck %s --check-prefix=UNROLL
; RUN: opt -passes=loop-unroll -mtriple=riscv32 -mattr=+xcvhwlp -S < %s \
; RUN:   | FileCheck %s --check-prefix=UNROLL
; RUN: opt -passes=loop-unroll -mtriple=riscv32 -mattr=+xcvhwlp -S < %s \
; RUN:   -riscv-no-unroll-outer-loops=true | FileCheck %s --check-prefix=KEEP

; A loop that contains a loop is not unrolled on PULP (each copy would
; duplicate the inner hardware loop), by default; on other targets (CORE-V)
; with -riscv-no-unroll-outer-loops=true. The inner loop has a single copy.

; KEEP-LABEL: @stages(
; KEEP:         br label %inner
; KEEP-NOT:     br label %inner
; KEEP:         ret void
; UNROLL-LABEL: @stages(
; UNROLL-COUNT-4: br label %inner
; UNROLL:         ret void
define void @stages(ptr %p, i32 %n) {
entry:
  br label %outer

outer:
  %s = phi i32 [ 0, %entry ], [ %s.next, %outer.latch ]
  br label %inner

inner:
  %i = phi i32 [ 0, %outer ], [ %i.next, %inner ]
  %q = getelementptr inbounds i32, ptr %p, i32 %i
  %v = load i32, ptr %q, align 4
  %w = add i32 %v, %s
  store i32 %w, ptr %q, align 4
  %i.next = add nuw nsw i32 %i, 1
  %c = icmp ult i32 %i.next, %n
  br i1 %c, label %inner, label %outer.latch

outer.latch:
  %s.next = add nuw nsw i32 %s, 1
  %d = icmp ult i32 %s.next, 4
  br i1 %d, label %outer, label %exit

exit:
  ret void
}
