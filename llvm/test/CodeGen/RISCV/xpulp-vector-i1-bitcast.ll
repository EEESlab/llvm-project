; RUN: llc -mtriple=riscv32 -mattr=+m,+xpulpv -verify-machineinstrs < %s | FileCheck %s

; A vector of compares bitcast to an integer (as SLP forms for an
; and-reduction) goes through the stack: the truncating stores of the
; v4i8 pieces to v4i1 are scalarized (was "Cannot select: store ... trunc
; to i8").

; CHECK-LABEL: mask8:
; CHECK:         ret
define i8 @mask8(<8 x i32> %a, <8 x i32> %b) {
  %c = icmp ult <8 x i32> %a, %b
  %r = bitcast <8 x i1> %c to i8
  ret i8 %r
}

; CHECK-LABEL: mask4:
; CHECK:         ret
define i4 @mask4(<4 x i8> %a, <4 x i8> %b) {
  %c = icmp ult <4 x i8> %a, %b
  %r = bitcast <4 x i1> %c to i4
  ret i4 %r
}
