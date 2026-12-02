//===-- RISCVInstrInfoXCVealu.td - CORE-V 64-bit ALU -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the CORE-V XCVealu extension: 64-bit integer ALU
// operations on pairs of general purpose registers (GAP "ealu64"). A 64-bit
// value lives in an even/odd register pair, the low word in the even register
// (GPRPair, as the Zacas and P extensions use on RV32).
//
// The encodings are those of the GAP toolchain (riscv32-unknown-elf-as,
// -march=rv32imcxgap9): R-type in the OP opcode space, I-type in OP-IMM and,
// for the comparisons and logical operations with an immediate, in the
// OP-IMM-32 space, which RV32 leaves free. The mnemonics are the GAP ones
// with the cv. prefix (GAP add.d -> cv.add.d).
//
// Two encodings collide with standard extensions: cv.xor.d is Zba sh2add and
// cv.sra.d is Zbb ror. The instructions decode in the XCV namespace, tried
// before the standard tables, and XCVealu is declared incompatible with Zba
// and Zbb in RISCVISAInfo.cpp.
//
// These instructions are only available for riscv32.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// SDNode definitions
//===----------------------------------------------------------------------===//

// Two-result nodes on split i64 values (lo, hi) = op(lo1, hi1, lo2, hi2), the
// profile of the P extension ADDD/SUBD nodes (RISCVInstrInfoP.td), for the
// operations P has no node for.
def riscv_andd : RVSDNode<"ANDD", SDT_RISCVIntBinOpD,
                          [SDNPCommutative, SDNPAssociative]>;
def riscv_ord  : RVSDNode<"ORD", SDT_RISCVIntBinOpD,
                          [SDNPCommutative, SDNPAssociative]>;
def riscv_xord : RVSDNode<"XORD", SDT_RISCVIntBinOpD,
                          [SDNPCommutative, SDNPAssociative]>;
def riscv_smind : RVSDNode<"SMIND", SDT_RISCVIntBinOpD,
                           [SDNPCommutative, SDNPAssociative]>;
def riscv_umind : RVSDNode<"UMIND", SDT_RISCVIntBinOpD,
                           [SDNPCommutative, SDNPAssociative]>;
def riscv_smaxd : RVSDNode<"SMAXD", SDT_RISCVIntBinOpD,
                           [SDNPCommutative, SDNPAssociative]>;
def riscv_umaxd : RVSDNode<"UMAXD", SDT_RISCVIntBinOpD,
                           [SDNPCommutative, SDNPAssociative]>;
// Shifts: the amount is a register pair too (GAP sll.d rs2 is a pair), so the
// node keeps the four-input profile with (amount, 0) as the second pair.
def riscv_slld : RVSDNode<"SLLD", SDT_RISCVIntBinOpD>;
def riscv_srld : RVSDNode<"SRLD", SDT_RISCVIntBinOpD>;
def riscv_srad : RVSDNode<"SRAD", SDT_RISCVIntBinOpD>;

// (lo, hi) = op(lo1, hi1): one pair in, one pair out, the generic two-result
// two-input integer profile (the one of the P extension WADDU/WMULSU nodes).
def riscv_absd : RVSDNode<"ABSD", SDTIntBinHiLoOp>;

// rd = op(lo1, hi1): one 32-bit result from one pair, the generic one-result
// two-input integer profile.
def riscv_cntd : RVSDNode<"CNTD", SDTIntBinOp>;

// (lo, hi) = ext(rs1): one pair from one 32-bit register, the halfword (or
// byte) in it extended to 64 bits.
def SDT_RISCVIntExtOpD : SDTypeProfile<2, 1, [SDTCisVT<0, i32>,
                                              SDTCisSameAs<0, 1>,
                                              SDTCisSameAs<0, 2>]>;
def riscv_exthsd : RVSDNode<"EXTHSD", SDT_RISCVIntExtOpD>;
def riscv_exthzd : RVSDNode<"EXTHZD", SDT_RISCVIntExtOpD>;
def riscv_extbsd : RVSDNode<"EXTBSD", SDT_RISCVIntExtOpD>;
def riscv_extbzd : RVSDNode<"EXTBZD", SDT_RISCVIntExtOpD>;

// rd = (lo1, hi1) cmp (lo2, hi2): one 32-bit result from two pairs.
def SDT_RISCVIntCmpOpD : SDTypeProfile<1, 4, [SDTCisVT<0, i32>,
                                              SDTCisVT<1, i32>,
                                              SDTCisSameAs<1, 2>,
                                              SDTCisSameAs<1, 3>,
                                              SDTCisSameAs<1, 4>]>;
def riscv_sltd : RVSDNode<"SLTD", SDT_RISCVIntCmpOpD>;
def riscv_sltud : RVSDNode<"SLTUD", SDT_RISCVIntCmpOpD>;
def riscv_seqd : RVSDNode<"SEQD", SDT_RISCVIntCmpOpD>;
def riscv_sned : RVSDNode<"SNED", SDT_RISCVIntCmpOpD>;
def riscv_sletd : RVSDNode<"SLETD", SDT_RISCVIntCmpOpD>;
def riscv_sletud : RVSDNode<"SLETUD", SDT_RISCVIntCmpOpD>;

//===----------------------------------------------------------------------===//
// Instruction class templates
//===----------------------------------------------------------------------===//

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {
// rd = rs1 op rs2: the R-type format of CVInstAluRR. The sources are register
// pairs, or GPRs for the multiplies; rd is a pair, or a GPR for the
// comparisons.
class CVInstEaluRR<bits<7> funct7, bits<3> funct3, string opcodestr,
                   bit Commutable = 0, DAGOperand Rd = GPRPairRV32,
                   DAGOperand Rs = GPRPairRV32>
    : RVInstR<funct7, funct3, OPC_OP, (outs Rd:$rd), (ins Rs:$rs1, Rs:$rs2),
              opcodestr, "$rd, $rs1, $rs2"> {
  let isCommutable = Commutable;
}

// rd = op(rs1): the R-type format of CVInstAluR, rs2 unused. rd is a pair,
// or a GPR for the population count; rs1 is a pair, or a GPR for the
// extensions.
class CVInstEaluR<bits<7> funct7, bits<3> funct3, string opcodestr,
                  DAGOperand Rd = GPRPairRV32, DAGOperand Rs1 = GPRPairRV32>
    : RVInstR<funct7, funct3, OPC_OP, (outs Rd:$rd), (ins Rs1:$rs1),
              opcodestr, "$rd, $rs1"> {
  let rs2 = 0b00000;
}

// rd = rs1(pair) op imm5: the format of the RV64 W shifts (RVInstIShiftW, a
// funct7 over a 5-bit immediate in the rs2 field), with the source a register
// pair. The shifts are in the OP-IMM space; the other forms in OP-IMM-32 (free
// on RV32). The immediate is signed for cv.addi.d and cv.slti.d, unsigned for
// the rest (the hardware zero extends it: cv.xori.d, cv.ori.d, cv.andi.d and
// cv.sltiu.d take 0 to 31). rd is a pair, or a GPR for the comparisons.
class CVInstEaluRI<bits<7> funct7, bits<3> funct3, string opcodestr,
                   RISCVOpcode opcode = OPC_OP_IMM, DAGOperand ImmTy = uimm5,
                   DAGOperand Rd = GPRPairRV32>
    : RVInstIShiftW<funct7, funct3, opcode, (outs Rd:$rd),
                    (ins GPRPairRV32:$rs1, ImmTy:$shamt), opcodestr,
                    "$rd, $rs1, $shamt">;

// rd(pair) = rd(pair) +/- rs1 * rs2: the R-type format with the accumulator
// pair both read and written (tied operands, as CVInstMac of the 32-bit
// CORE-V multiply-accumulates and WMACC of the P extension), the factors
// GPRs.
class CVInstEaluMac<bits<7> funct7, bits<3> funct3, string opcodestr>
    : RVInstR<funct7, funct3, OPC_OP, (outs GPRPairRV32:$rd_wb),
              (ins GPRPairRV32:$rd, GPR:$rs1, GPR:$rs2), opcodestr,
              "$rd, $rs1, $rs2"> {
  let Constraints = "$rd = $rd_wb";
}
} // hasSideEffects = 0, mayLoad = 0, mayStore = 0

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXCVealu, IsRV32], DecoderNamespace = "XCV" in {
  def CV_ADD_D : CVInstEaluRR<0b0010000, 0b000, "cv.add.d", Commutable=1>,
                 Sched<[]>;
  def CV_SUB_D : CVInstEaluRR<0b0110000, 0b000, "cv.sub.d">, Sched<[]>;
  def CV_AND_D : CVInstEaluRR<0b0110000, 0b111, "cv.and.d", Commutable=1>,
                 Sched<[]>;
  def CV_OR_D  : CVInstEaluRR<0b0110000, 0b110, "cv.or.d", Commutable=1>,
                 Sched<[]>;
  def CV_XOR_D : CVInstEaluRR<0b0010000, 0b100, "cv.xor.d", Commutable=1>,
                 Sched<[]>;
  def CV_MIN_D : CVInstEaluRR<0b0010010, 0b100, "cv.min.d", Commutable=1>,
                 Sched<[]>;
  def CV_MINU_D : CVInstEaluRR<0b0010010, 0b101, "cv.minu.d", Commutable=1>,
                  Sched<[]>;
  def CV_MAX_D : CVInstEaluRR<0b0010010, 0b110, "cv.max.d", Commutable=1>,
                 Sched<[]>;
  def CV_MAXU_D : CVInstEaluRR<0b0010010, 0b111, "cv.maxu.d", Commutable=1>,
                  Sched<[]>;
  def CV_SLL_D : CVInstEaluRR<0b0010000, 0b001, "cv.sll.d">, Sched<[]>;
  def CV_SRL_D : CVInstEaluRR<0b0010000, 0b101, "cv.srl.d">, Sched<[]>;
  def CV_SRA_D : CVInstEaluRR<0b0110000, 0b101, "cv.sra.d">, Sched<[]>;
  def CV_ABS_D : CVInstEaluR<0b0010010, 0b000, "cv.abs.d">, Sched<[]>;
  def CV_SLT_D : CVInstEaluRR<0b0011000, 0b010, "cv.slt.d", Rd=GPR>, Sched<[]>;
  def CV_SLTU_D : CVInstEaluRR<0b0011000, 0b011, "cv.sltu.d", Rd=GPR>,
                  Sched<[]>;
  def CV_SEQ_D : CVInstEaluRR<0b0011011, 0b010, "cv.seq.d", Rd=GPR>, Sched<[]>;
  def CV_SNE_D : CVInstEaluRR<0b0011011, 0b011, "cv.sne.d", Rd=GPR>, Sched<[]>;
  def CV_SLET_D : CVInstEaluRR<0b0011010, 0b010, "cv.slet.d", Rd=GPR>,
                  Sched<[]>;
  def CV_SLETU_D : CVInstEaluRR<0b0011010, 0b011, "cv.sletu.d", Rd=GPR>,
                   Sched<[]>;
  def CV_CNT_D : CVInstEaluR<0b0011010, 0b001, "cv.cnt.d", Rd=GPR>, Sched<[]>;
  def CV_EXTHS_D : CVInstEaluR<0b0110010, 0b000, "cv.exths.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_EXTHZ_D : CVInstEaluR<0b0110010, 0b001, "cv.exthz.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_EXTBS_D : CVInstEaluR<0b0110010, 0b010, "cv.extbs.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_EXTBZ_D : CVInstEaluR<0b0110010, 0b011, "cv.extbz.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_EXTWS_D : CVInstEaluR<0b0110010, 0b100, "cv.extws.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_EXTWZ_D : CVInstEaluR<0b0110010, 0b101, "cv.extwz.d", Rs1=GPR>,
                   Sched<[]>;
  def CV_SLLI_D : CVInstEaluRI<0b0010000, 0b001, "cv.slli.d">, Sched<[]>;
  def CV_SRLI_D : CVInstEaluRI<0b0010010, 0b101, "cv.srli.d">, Sched<[]>;
  def CV_SRAI_D : CVInstEaluRI<0b0110010, 0b101, "cv.srai.d">, Sched<[]>;
  def CV_ADDI_D : CVInstEaluRI<0b0010001, 0b001, "cv.addi.d", ImmTy=simm5>,
                  Sched<[]>;
  def CV_XORI_D : CVInstEaluRI<0b0010000, 0b100, "cv.xori.d",
                               opcode=OPC_OP_IMM_32>, Sched<[]>;
  def CV_ORI_D : CVInstEaluRI<0b0010000, 0b110, "cv.ori.d",
                              opcode=OPC_OP_IMM_32>, Sched<[]>;
  def CV_ANDI_D : CVInstEaluRI<0b0010000, 0b111, "cv.andi.d",
                               opcode=OPC_OP_IMM_32>, Sched<[]>;
  def CV_SLTI_D : CVInstEaluRI<0b0011000, 0b010, "cv.slti.d",
                               opcode=OPC_OP_IMM_32, ImmTy=simm5, Rd=GPR>,
                  Sched<[]>;
  def CV_SLTIU_D : CVInstEaluRI<0b0011000, 0b011, "cv.sltiu.d",
                                opcode=OPC_OP_IMM_32, Rd=GPR>,
                   Sched<[]>;
  def CV_MULU_D : CVInstEaluRR<0b0111001, 0b101, "cv.mulu.d", Commutable=1,
                               Rs=GPR>, Sched<[]>;
  def CV_MULS_D : CVInstEaluRR<0b0111001, 0b100, "cv.muls.d", Commutable=1,
                               Rs=GPR>, Sched<[]>;
  // The GAP excel calls these p.muluh.d/p.mulsh.d, the GAP gcc p.mulhu.d/
  // p.mulhs.d: the gcc names.
  def CV_MULHU_D : CVInstEaluRR<0b0111001, 0b111, "cv.mulhu.d", Commutable=1,
                                Rd=GPR, Rs=GPR>, Sched<[]>;
  def CV_MULHS_D : CVInstEaluRR<0b0111001, 0b110, "cv.mulhs.d", Commutable=1,
                                Rd=GPR, Rs=GPR>, Sched<[]>;
  def CV_MACU_D : CVInstEaluMac<0b0111001, 0b010, "cv.macu.d">, Sched<[]>;
  def CV_MAC_D : CVInstEaluMac<0b0111001, 0b000, "cv.mac.d">, Sched<[]>;
  def CV_MSUU_D : CVInstEaluMac<0b0111001, 0b011, "cv.msuu.d">, Sched<[]>;
  def CV_MSU_D : CVInstEaluMac<0b0111001, 0b001, "cv.msu.d">, Sched<[]>;
} // Predicates = [HasVendorXCVealu, IsRV32], DecoderNamespace = "XCV"

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//

// A 64-bit add/sub/and/or/xor/smin/umin/smax/umax/shl/srl/sra/abs is
// legalised to the two-result RISCVISD::ADDD/SUBD/ANDD/ORD/XORD/SMIND/UMIND/
// SMAXD/UMAXD/SLLD/SRLD/SRAD/ABSD node, a 64-bit population count to the
// one-result RISCVISD::CNTD node, a 64-bit zero extension of a halfword/byte
// to the two-result RISCVISD::EXTHZD/EXTBZD node (RISCVISelLowering.cpp,
// ReplaceNodeResults), a 64-bit sign extension of a halfword/byte to the
// two-result RISCVISD::EXTHSD/EXTBSD node (performSRACombine, after type
// legalisation), a 64-bit compare to the one-result RISCVISD::SLTD/SLTUD/
// SEQD/SNED/SLETD/SLETUD node (LowerOperation); they are selected to
// CV_ADD_D/CV_SUB_D/CV_AND_D/CV_OR_D/CV_XOR_D/CV_MIN_D/CV_MINU_D/CV_MAX_D/
// CV_MAXU_D/CV_SLL_D/CV_SRL_D/CV_SRA_D/CV_ABS_D/CV_CNT_D/CV_EXTHS_D/
// CV_EXTHZ_D/CV_EXTBS_D/CV_EXTBZ_D/CV_SLT_D/CV_SLTU_D/CV_SEQ_D/CV_SNE_D/
// CV_SLET_D/CV_SLETU_D in
// RISCVISelDAGToDAG.cpp, where the register pair is built with REG_SEQUENCE:
// an i64 is not a legal type on RV32, so no tablegen pattern can match it.
// A shift by a constant below 32 is selected to CV_SLLI_D/CV_SRLI_D/CV_SRAI_D
// from the same SLLD/SRLD/SRAD node (the constant is the low word of the
// amount pair), an add/xor/or/and of a constant in [-16, 15] to CV_ADDI_D/
// CV_XORI_D/CV_ORI_D/CV_ANDI_D from the ADDD/XORD/ORD/ANDD node (the constant
// is the pair itself), a compare with such a constant to CV_SLTI_D/CV_SLTIU_D
// from the SLTD/SLTUD node. The 32x32->64 multiplies are the standard
// ISD::UMUL_LOHI/SMUL_LOHI nodes, legal on RV32 with the extension and
// selected to CV_MULU_D/CV_MULS_D as the P extension selects them to
// WMULU/WMUL; an ADDD of a pair and a widening multiply is selected to
// CV_MACU_D/CV_MAC_D, a SUBD of a pair and a widening multiply to
// CV_MSUU_D/CV_MSU_D, by the WMACC matcher of P (tryWideningMulAcc).
// CV_EXTWS_D and CV_EXTWZ_D have no selection: the default expansion of a
// 64-bit extension of a word is already one instruction (the high word is a
// srai, or zero). CV_MULHU_D and CV_MULHS_D have no selection either: they
// are mulhu and mulh of the M extension, which the widening multiply above
// requires.

//===----------------------------------------------------------------------===//
// Aliases
//===----------------------------------------------------------------------===//

// The pseudo instructions of the GAP assembler for the 64-bit instructions
// (riscv-opc.c, "Alias"): the standard mv/seqz/snez/sltz/sgtz/sgt/sgtu forms
// on register pairs. The pair with x0 as low register reads as zero (X0_Pair,
// as in the P extension; confirmed on the RTL). As for the standard sgt/sgtu,
// the canonical slt/sltu form is always printed (zero weight).
let Predicates = [HasVendorXCVealu, IsRV32] in {
  def : InstAlias<"cv.mv.d $rd, $rs",
                  (CV_ADDI_D GPRPairRV32:$rd, GPRPairRV32:$rs, 0)>;
  def : InstAlias<"cv.seqz.d $rd, $rs",
                  (CV_SLTIU_D GPR:$rd, GPRPairRV32:$rs, 1)>;
  def : InstAlias<"cv.snez.d $rd, $rs",
                  (CV_SLTU_D GPR:$rd, X0_Pair, GPRPairRV32:$rs)>;
  def : InstAlias<"cv.sltz.d $rd, $rs",
                  (CV_SLT_D GPR:$rd, GPRPairRV32:$rs, X0_Pair)>;
  def : InstAlias<"cv.sgtz.d $rd, $rs",
                  (CV_SLT_D GPR:$rd, X0_Pair, GPRPairRV32:$rs)>;
  def : InstAlias<"cv.sgt.d $rd, $rs, $rt",
                  (CV_SLT_D GPR:$rd, GPRPairRV32:$rt, GPRPairRV32:$rs), 0>;
  def : InstAlias<"cv.sgtu.d $rd, $rs, $rt",
                  (CV_SLTU_D GPR:$rd, GPRPairRV32:$rt, GPRPairRV32:$rs), 0>;
} // Predicates = [HasVendorXCVealu, IsRV32]
