; RUN: llc -mtriple=riscv32 -mattr=+xpulpv < %s | FileCheck %s

; Debug instructions at the end of a hardware loop must not change the code.
; PULPFixupHwLoops puts a NOP at the loop end when the loop ends with inline
; asm (which may hold several instructions) or when the latch emits nothing;
; a DBG_VALUE there used to be taken for the last instruction of the loop.
; Each function below has a copy without debug info (_nodbg), which must get
; the same code: with -g, asm_last ended the loop at the first instruction of
; the inline asm, and empty_latch had no NOP and ended the loop after it.

; Inline asm, then a DBG_VALUE.
; CHECK-LABEL: asm_last:
; CHECK:         lp.setupi x0, 100, [[END:.LBB[0-9]+_[0-9]+]]
; CHECK:         #APP
; CHECK-NEXT:    nop
; CHECK-NEXT:    nop
; CHECK-NEXT:    #NO_APP
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:       [[END]]:
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         nop
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         ret
define void @asm_last(i32 %n) !dbg !5 {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %i.next = add nuw i32 %i, 1
  call void asm sideeffect "nop\0Anop", ""(), !dbg !9
    #dbg_value(i32 %i.next, !8, !DIExpression(), !9)
  %c = icmp eq i32 %i.next, 100
  br i1 %c, label %exit, label %loop
exit:
  ret void
}

; A latch block with only a DBG_VALUE and the loop branch.
; CHECK-LABEL: empty_latch:
; CHECK:         lp.setup x0, a3, [[END:.LBB[0-9]+_[0-9]+]]
; CHECK:         p.sw a2, 4(a0!)
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:       [[END]]:
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         nop
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         ret
define void @empty_latch(ptr %p) !dbg !10 {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %a = phi ptr [ %p, %entry ], [ %a.next, %latch ]
  store volatile i32 1, ptr %a, align 4
  %a.next = getelementptr inbounds i8, ptr %a, i32 4
  %i.next = add nuw i32 %i, 1
  %c = icmp eq i32 %i.next, 100
  br label %latch
latch:
    #dbg_value(i32 %i.next, !11, !DIExpression(), !12)
  br i1 %c, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: asm_last_nodbg:
; CHECK:         lp.setupi x0, 100, [[END:.LBB[0-9]+_[0-9]+]]
; CHECK:         #APP
; CHECK-NEXT:    nop
; CHECK-NEXT:    nop
; CHECK-NEXT:    #NO_APP
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:       [[END]]:
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         nop
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         ret
define void @asm_last_nodbg(i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %i.next = add nuw i32 %i, 1
  call void asm sideeffect "nop\0Anop", ""()
  %c = icmp eq i32 %i.next, 100
  br i1 %c, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: empty_latch_nodbg:
; CHECK:         lp.setup x0, a3, [[END:.LBB[0-9]+_[0-9]+]]
; CHECK:         p.sw a2, 4(a0!)
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:       [[END]]:
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         nop
; CHECK-NOT:     {{^[[:space:]]+[a-z]}}
; CHECK:         ret
define void @empty_latch_nodbg(ptr %p) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %a = phi ptr [ %p, %entry ], [ %a.next, %latch ]
  store volatile i32 1, ptr %a, align 4
  %a.next = getelementptr inbounds i8, ptr %a, i32 4
  %i.next = add nuw i32 %i, 1
  %c = icmp eq i32 %i.next, 100
  br label %latch
latch:
  br i1 %c, label %exit, label %loop
exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "t", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"Dwarf Version", i32 5}
!5 = distinct !DISubprogram(name: "asm_last", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !DILocalVariable(name: "i", scope: !5, file: !1, line: 2, type: !13)
!9 = !DILocation(line: 3, column: 5, scope: !5)
!10 = distinct !DISubprogram(name: "empty_latch", scope: !1, file: !1, line: 10, type: !6, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocalVariable(name: "i", scope: !10, file: !1, line: 11, type: !13)
!12 = !DILocation(line: 12, column: 5, scope: !10)
!13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
