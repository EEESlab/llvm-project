//===-- RISCVInstrInfoXCVmulh.td - CORE-V High-Half Multiply -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the CORE-V XCVmulh extension: the signed high-half
// multiply (mulh of the M extension) with rounding and/or accumulation.
// With P = rs1 * rs2 the signed 64-bit product, H = P[63:32], R = P[31] and
// A the previous value of rd: cv.mulhr = H + R, cv.mulha = A + H,
// cv.mulhar = A + H + R.
//
// The encodings are R-type in the custom-1 opcode space with funct3 = 011
// (the format of cv.mac), defined for the CV32 RTL.
//
// These instructions are only available for riscv32.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXCVmulh, IsRV32], DecoderNamespace = "XCV" in {
  // rd = mulh(rs1, rs2) + P[31]: high half of the signed product, rounded
  def CV_MULHR  : CVInstAluRR<0b1010010, 0b011, "cv.mulhr">, Sched<[]>;
  // rd = rd + mulh(rs1, rs2): accumulate the high half of the signed product
  def CV_MULHA  : CVInstMac<0b1010100, 0b011, "cv.mulha">, Sched<[]>;
  // rd = rd + mulh(rs1, rs2) + P[31]: accumulate the rounded high half
  def CV_MULHAR : CVInstMac<0b1010110, 0b011, "cv.mulhar">, Sched<[]>;
} // Predicates = [HasVendorXCVmulh, IsRV32], DecoderNamespace = "XCV"

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXCVmulh, IsRV32] in {
  def : PatGprGpr<int_riscv_cv_mulh_mulhr, CV_MULHR>;
  // The accumulator is the last intrinsic operand and the tied rd of the
  // instruction, as for cv.mac.
  def : Pat<(int_riscv_cv_mulh_mulha GPR:$rs1, GPR:$rs2, GPR:$rd),
            (CV_MULHA GPR:$rd, GPR:$rs1, GPR:$rs2)>;
  def : Pat<(int_riscv_cv_mulh_mulhar GPR:$rs1, GPR:$rs2, GPR:$rd),
            (CV_MULHAR GPR:$rd, GPR:$rs1, GPR:$rs2)>;
} // Predicates = [HasVendorXCVmulh, IsRV32]
