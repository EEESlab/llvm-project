//===-- RISCVInstrInfoXpulpfloat.td - GAP9 half-precision --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// GAP9 half-precision float instructions that are not standard Zhinx, with
// their operands in the integer registers (Zfinx style):
//
//  - Xpulpf16alt: scalar bfloat16 ("float16alt", suffix .ah). Each op is
//    the Zfh .h instruction with the rounding-mode field (funct3) fixed to
//    0b101 (ALTF) for ops that round, and the .h funct3 with bit 2 set
//    (0b1xx) for ops that do not (sign injection, min/max, compares,
//    fclass). The .ah ops always round to nearest-even; they have no rm
//    operand. fcvt.h.ah is the one exception: its funct3 is a real rm.
//  - Xpulpfvec: packed 2 x binary16 (.h) and 2 x bfloat16 (.ah) in one GPR,
//    opcode OP, funct7 = 0b10 ++ op, funct3 = r ++ vfmt with vfmt 0b10 (.h)
//    or 0b01 (.ah). r = 1 selects the .r form, where rs2 is a scalar that is
//    replicated to both lanes.
//
// Encodings come from GVSoC (gvsoc2/core/models/cpu/iss/isa_gen/
// isa_smallfloats.py, classes Xf16alt and Xfvec) and were checked
// byte for byte against GAP9 GNU as (-march=rv32imcxgap9). GAP9 has no Xf8
// and no Xfaux, so there are no .b, vfdotp*, vfavg, fmulex or fmacex here.
// vfdiv/vfsqrt are modelled by GVSoC but rejected by GAP9 GNU as; they are
// defined with GVSoC's encoding.
//
// These are not the Snitch smallfloat instructions (RISCVInstrInfoXsmallfloat
// *.td, features xfalthalf/xfvec*): Snitch keeps operands in the F registers
// and encodes .ah exactly like .h (the format comes from a CSR). The two sets
// share mnemonics and some encodings, so this file uses its own decoder
// namespace and _INX record names, the way upstream separates Zhinx from Zfh.
//
// Selection patterns for scalar bfloat16 (task 20/F053) and for packed
// binary16 (v2f16) and packed bfloat16 (v2bf16) arithmetic are at the end of
// this file; the packed compare and conversion instructions are still MC
// only.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Instruction classes
//===----------------------------------------------------------------------===//

// GAP9 Xpulpf16alt: bfloat16 ("float16alt") in the low 16 bits of a GPR, the
// same registers as Zhinx's GPRF16. The register class GPRBF16 is the one of
// CORE-V XCVbf (RISCVRegisterInfo.td): same members and spill size as GPRF16.

// A bfloat16 operand in a GPR (register class GPRBF16). It parses, prints and decodes exactly like Zhinx's
// FPR16INX; only the value type the selection patterns see differs.
def FPR16AHINX : RegisterOperand<GPRBF16> {
  let ParserMatchClass = GPRAsFPR16;
}

// Scalar .ah fused multiply-add: R4 format with funct3 fixed to ALTF.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, mayRaiseFPException = 1 in
class XpulpFPFMA_AH<RISCVOpcode opcode, string opcodestr>
    : RVInstR4<0b10, 0b101, opcode, (outs FPR16AHINX:$rd),
               (ins FPR16AHINX:$rs1, FPR16AHINX:$rs2, FPR16AHINX:$rs3),
               opcodestr, "$rd, $rs1, $rs2, $rs3">, Sched<[]>;

// Packed ops: funct7 = 0b10 ++ op, funct3 = r ++ vfmt.
defvar XpulpVFmtH = 0b10;
defvar XpulpVFmtAH = 0b01;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0, mayRaiseFPException = 1 in {
class XpulpVF_rr<bits<5> op, bit r, bits<2> vfmt, dag outs, dag ins,
                 string opcodestr>
    : RVInstR<{0b10, op}, {r, vfmt}, OPC_OP, outs, ins, opcodestr,
              "$rd, $rs1, $rs2">, Sched<[]>;

class XpulpVF_r<bits<5> op, bits<5> rs2val, bit r, bits<2> vfmt,
                DAGOperand rdty, DAGOperand rs1ty, string opcodestr>
    : RVInstR<{0b10, op}, {r, vfmt}, OPC_OP, (outs rdty:$rd), (ins rs1ty:$rs1),
              opcodestr, "$rd, $rs1">, Sched<[]> {
  let rs2 = rs2val;
}

// Ops that read rd (vfmac, vfmre, vfcpka): rd is tied, as in XCV cv.mac.
let Constraints = "$rd = $rd_wb" in
class XpulpVF_rrr<bits<5> op, bit r, bits<2> vfmt, DAGOperand rs1ty,
                  DAGOperand rs2ty, string opcodestr, DAGOperand rdty = GPR>
    : RVInstR<{0b10, op}, {r, vfmt}, OPC_OP, (outs rdty:$rd_wb),
              (ins rdty:$rd, rs1ty:$rs1, rs2ty:$rs2), opcodestr,
              "$rd, $rs1, $rs2">, Sched<[]>;
} // hasSideEffects = 0, mayLoad = 0, mayStore = 0, mayRaiseFPException = 1

// Plain and .r forms of a two-operand packed op. In the .r form rs2 is a
// scalar half (low 16 bits of the GPR). vty is the register class of the
// packed operands: GPRAV2F16 (v2f16) or GPRAV2BF16 (v2bf16) for the ops
// that have selection patterns, GPR for the others.
multiclass XpulpVF_rr_m<bits<5> op, string mnemonic, DAGOperand rdty = GPR,
                        DAGOperand vty = GPR> {
  def _H_INX : XpulpVF_rr<op, 0, XpulpVFmtH, (outs rdty:$rd),
                          (ins vty:$rs1, vty:$rs2), mnemonic # ".h">;
  def _R_H_INX : XpulpVF_rr<op, 1, XpulpVFmtH, (outs rdty:$rd),
                            (ins vty:$rs1, FPR16INX:$rs2), mnemonic # ".r.h">;
}
multiclass XpulpVF_rr_ah_m<bits<5> op, string mnemonic, DAGOperand rdty = GPR,
                           DAGOperand vty = GPR> {
  def _AH_INX : XpulpVF_rr<op, 0, XpulpVFmtAH, (outs rdty:$rd),
                           (ins vty:$rs1, vty:$rs2), mnemonic # ".ah">;
  def _R_AH_INX : XpulpVF_rr<op, 1, XpulpVFmtAH, (outs rdty:$rd),
                             (ins vty:$rs1, FPR16AHINX:$rs2), mnemonic # ".r.ah">;
}

//===----------------------------------------------------------------------===//
// Xpulpf16alt: scalar bfloat16 in GPRs
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXpulpf16alt], DecoderNamespace = "Xpulpfloat" in {
def FMADD_AH_INX  : XpulpFPFMA_AH<OPC_MADD,  "fmadd.ah">;
def FMSUB_AH_INX  : XpulpFPFMA_AH<OPC_MSUB,  "fmsub.ah">;
def FNMSUB_AH_INX : XpulpFPFMA_AH<OPC_NMSUB, "fnmsub.ah">;
def FNMADD_AH_INX : XpulpFPFMA_AH<OPC_NMADD, "fnmadd.ah">;

def FADD_AH_INX : FPALU_rr<0b0000010, 0b101, "fadd.ah", FPR16AHINX, Commutable=1>,
                  Sched<[]>;
def FSUB_AH_INX : FPALU_rr<0b0000110, 0b101, "fsub.ah", FPR16AHINX, Commutable=0>,
                  Sched<[]>;
def FMUL_AH_INX : FPALU_rr<0b0001010, 0b101, "fmul.ah", FPR16AHINX, Commutable=1>,
                  Sched<[]>;
def FDIV_AH_INX : FPALU_rr<0b0001110, 0b101, "fdiv.ah", FPR16AHINX, Commutable=0>,
                  Sched<[]>;
def FSQRT_AH_INX : FPUnaryOp_r<0b0101110, 0b00000, 0b101, FPR16AHINX, FPR16AHINX,
                               "fsqrt.ah">, Sched<[]>;

let mayRaiseFPException = 0 in {
def FSGNJ_AH_INX  : FPALU_rr<0b0010010, 0b100, "fsgnj.ah",  FPR16AHINX,
                             Commutable=0>, Sched<[]>;
def FSGNJN_AH_INX : FPALU_rr<0b0010010, 0b101, "fsgnjn.ah", FPR16AHINX,
                             Commutable=0>, Sched<[]>;
def FSGNJX_AH_INX : FPALU_rr<0b0010010, 0b110, "fsgnjx.ah", FPR16AHINX,
                             Commutable=0>, Sched<[]>;
}
def FMIN_AH_INX : FPALU_rr<0b0010110, 0b100, "fmin.ah", FPR16AHINX, Commutable=1>,
                  Sched<[]>;
def FMAX_AH_INX : FPALU_rr<0b0010110, 0b101, "fmax.ah", FPR16AHINX, Commutable=1>,
                  Sched<[]>;

def FEQ_AH_INX : FPCmp_rr<0b1010010, 0b110, "feq.ah", FPR16AHINX, Commutable=1>,
                 Sched<[]>;
def FLT_AH_INX : FPCmp_rr<0b1010010, 0b101, "flt.ah", FPR16AHINX>, Sched<[]>;
def FLE_AH_INX : FPCmp_rr<0b1010010, 0b100, "fle.ah", FPR16AHINX>, Sched<[]>;

def FCVT_W_AH_INX  : FPUnaryOp_r<0b1100010, 0b00000, 0b101, GPR, FPR16AHINX,
                                 "fcvt.w.ah">, Sched<[]>;
def FCVT_WU_AH_INX : FPUnaryOp_r<0b1100010, 0b00001, 0b101, GPR, FPR16AHINX,
                                 "fcvt.wu.ah">, Sched<[]>;
def FCVT_AH_W_INX  : FPUnaryOp_r<0b1101010, 0b00000, 0b101, FPR16AHINX, GPR,
                                 "fcvt.ah.w">, Sched<[]>;
def FCVT_AH_WU_INX : FPUnaryOp_r<0b1101010, 0b00001, 0b101, FPR16AHINX, GPR,
                                 "fcvt.ah.wu">, Sched<[]>;

let mayRaiseFPException = 0 in
def FCLASS_AH_INX : FPUnaryOp_r<0b1110010, 0b00000, 0b101, GPR, FPR16AHINX,
                                "fclass.ah">, Sched<[]>;

// bfloat16 <-> float. fcvt.s.ah is exact and has funct3 000 (the encoding of
// Zfbfmin's fcvt.s.bf16); fcvt.ah.s rounds and has funct3 ALTF with rs2 = 0
// (unlike Zfbfmin's fcvt.bf16.s, rs2 = 01000).
def FCVT_S_AH_INX : FPUnaryOp_r<0b0100000, 0b00110, 0b000, FPR32INX, FPR16AHINX,
                                "fcvt.s.ah">, Sched<[]>;
def FCVT_AH_S_INX : FPUnaryOp_r<0b0100010, 0b00000, 0b101, FPR16AHINX, FPR32INX,
                                "fcvt.ah.s">, Sched<[]>;
} // Predicates = [HasVendorXpulpf16alt], DecoderNamespace = "Xpulpfloat"

// bfloat16 <-> binary16. fcvt.h.ah rounds to binary16 and takes a real rm
// (dynamic by default); fcvt.ah.h rounds to bfloat16 with funct3 ALTF.
let Predicates = [HasVendorXpulpf16alt, HasStdExtZhinx],
    DecoderNamespace = "Xpulpfloat" in {
def FCVT_H_AH_INX : FPUnaryOp_r_frm<0b0100010, 0b00110, FPR16INX, FPR16AHINX,
                                    "fcvt.h.ah">, Sched<[]>;
def FCVT_AH_H_INX : FPUnaryOp_r<0b0100010, 0b00010, 0b101, FPR16AHINX, FPR16INX,
                                "fcvt.ah.h">, Sched<[]>;
}

// Assembler-only aliases accepted by GAP9 GNU as. GNU objdump prints the
// underlying instruction, so these are never used for printing.
let Predicates = [HasVendorXpulpf16alt] in {
def : InstAlias<"fabs.ah $rd, $rs",
                (FSGNJX_AH_INX FPR16AHINX:$rd, FPR16AHINX:$rs, FPR16AHINX:$rs), 0>;
def : InstAlias<"fneg.ah $rd, $rs",
                (FSGNJN_AH_INX FPR16AHINX:$rd, FPR16AHINX:$rs, FPR16AHINX:$rs), 0>;
def : InstAlias<"fgt.ah $rd, $rs, $rt",
                (FLT_AH_INX GPR:$rd, FPR16AHINX:$rt, FPR16AHINX:$rs), 0>;
def : InstAlias<"fge.ah $rd, $rs, $rt",
                (FLE_AH_INX GPR:$rd, FPR16AHINX:$rt, FPR16AHINX:$rs), 0>;
}

//===----------------------------------------------------------------------===//
// Xpulpfvec: packed 2 x binary16 / 2 x bfloat16 in one GPR
//===----------------------------------------------------------------------===//

// .h lanes are binary16 (needs Zhinx), .ah lanes are bfloat16 (needs
// Xpulpf16alt), as GVSoC's f16vec / f16altvec tags.
// Arithmetic ops (Typed = 1) take and give v2f16 (GPRAV2F16) in their .h
// forms and v2bf16 (GPRAV2BF16) in their .ah forms; the compares keep GPR,
// they have no patterns yet.
multiclass XpulpVFArith_m<bits<5> op, string mnemonic, bit Typed = 0> {
  defvar VTy = !if(Typed, GPRAV2F16, GPR);
  defvar VTyAH = !if(Typed, GPRAV2BF16, GPR);
  let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in
  defm NAME : XpulpVF_rr_m<op, mnemonic, VTy, VTy>;
  let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in
  defm NAME : XpulpVF_rr_ah_m<op, mnemonic, VTyAH, VTyAH>;
}
// vfmac/vfmre: rd += / -= rs1 * rs2 lane-wise; rd is read.
multiclass XpulpVFMac_m<bits<5> op, string mnemonic> {
  let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in {
  def _H_INX   : XpulpVF_rrr<op, 0, XpulpVFmtH, GPRAV2F16, GPRAV2F16,
                             mnemonic # ".h", GPRAV2F16>;
  def _R_H_INX : XpulpVF_rrr<op, 1, XpulpVFmtH, GPRAV2F16, FPR16INX,
                             mnemonic # ".r.h", GPRAV2F16>;
  }
  let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in {
  def _AH_INX   : XpulpVF_rrr<op, 0, XpulpVFmtAH, GPRAV2BF16, GPRAV2BF16,
                              mnemonic # ".ah", GPRAV2BF16>;
  def _R_AH_INX : XpulpVF_rrr<op, 1, XpulpVFmtAH, GPRAV2BF16, FPR16AHINX,
                              mnemonic # ".r.ah", GPRAV2BF16>;
  }
}

let DecoderNamespace = "Xpulpfloat" in {
defm VFADD  : XpulpVFArith_m<0b00001, "vfadd", Typed = 1>;
defm VFSUB  : XpulpVFArith_m<0b00010, "vfsub", Typed = 1>;
defm VFMUL  : XpulpVFArith_m<0b00011, "vfmul", Typed = 1>;
defm VFDIV  : XpulpVFArith_m<0b00100, "vfdiv", Typed = 1>;
defm VFMIN  : XpulpVFArith_m<0b00101, "vfmin", Typed = 1>;
defm VFMAX  : XpulpVFArith_m<0b00110, "vfmax", Typed = 1>;
defm VFMAC  : XpulpVFMac_m<0b01000, "vfmac">;
defm VFMRE  : XpulpVFMac_m<0b01001, "vfmre">;
let mayRaiseFPException = 0 in {
defm VFSGNJ  : XpulpVFArith_m<0b01101, "vfsgnj", Typed = 1>;
defm VFSGNJN : XpulpVFArith_m<0b01110, "vfsgnjn", Typed = 1>;
defm VFSGNJX : XpulpVFArith_m<0b01111, "vfsgnjx", Typed = 1>;
}
// Compares write a lane mask to rd.
defm VFEQ : XpulpVFArith_m<0b10000, "vfeq">;
defm VFNE : XpulpVFArith_m<0b10001, "vfne">;
defm VFLT : XpulpVFArith_m<0b10010, "vflt">;
defm VFGE : XpulpVFArith_m<0b10011, "vfge">;
defm VFLE : XpulpVFArith_m<0b10100, "vfle">;
defm VFGT : XpulpVFArith_m<0b10101, "vfgt">;

let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in {
def VFSQRT_H_INX  : XpulpVF_r<0b00111, 0b00000, 0, XpulpVFmtH, GPR, GPR,
                              "vfsqrt.h">;
let mayRaiseFPException = 0 in
def VFCLASS_H_INX : XpulpVF_r<0b01100, 0b00001, 0, XpulpVFmtH, GPR, GPR,
                              "vfclass.h">;
// Lane-wise binary16 <-> 16-bit integer; the r bit selects unsigned.
def VFCVT_X_H_INX  : XpulpVF_r<0b01100, 0b00010, 0, XpulpVFmtH, GPR, GPR,
                               "vfcvt.x.h">;
def VFCVT_XU_H_INX : XpulpVF_r<0b01100, 0b00010, 1, XpulpVFmtH, GPR, GPR,
                               "vfcvt.xu.h">;
def VFCVT_H_X_INX  : XpulpVF_r<0b01100, 0b00011, 0, XpulpVFmtH, GPR, GPR,
                               "vfcvt.h.x">;
def VFCVT_H_XU_INX : XpulpVF_r<0b01100, 0b00011, 1, XpulpVFmtH, GPR, GPR,
                               "vfcvt.h.xu">;
// Rounds two floats to binary16 into the low lane of rd; the high lane of rd
// is kept.
def VFCPKA_H_S_INX : XpulpVF_rrr<0b11000, 0, XpulpVFmtH, FPR32INX, FPR32INX,
                                 "vfcpka.h.s">;
}

let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in {
def VFSQRT_AH_INX  : XpulpVF_r<0b00111, 0b00000, 0, XpulpVFmtAH, GPR, GPR,
                               "vfsqrt.ah">;
let mayRaiseFPException = 0 in
def VFCLASS_AH_INX : XpulpVF_r<0b01100, 0b00001, 0, XpulpVFmtAH, GPR, GPR,
                               "vfclass.ah">;
def VFCVT_X_AH_INX  : XpulpVF_r<0b01100, 0b00010, 0, XpulpVFmtAH, GPR, GPR,
                                "vfcvt.x.ah">;
def VFCVT_XU_AH_INX : XpulpVF_r<0b01100, 0b00010, 1, XpulpVFmtAH, GPR, GPR,
                                "vfcvt.xu.ah">;
def VFCVT_AH_X_INX  : XpulpVF_r<0b01100, 0b00011, 0, XpulpVFmtAH, GPR, GPR,
                                "vfcvt.ah.x">;
def VFCVT_AH_XU_INX : XpulpVF_r<0b01100, 0b00011, 1, XpulpVFmtAH, GPR, GPR,
                                "vfcvt.ah.xu">;
def VFCPKA_AH_S_INX : XpulpVF_rrr<0b11000, 0, XpulpVFmtAH, FPR32INX, FPR32INX,
                                  "vfcpka.ah.s">;
}

// Lane-wise binary16 <-> bfloat16. The vfmt field names the destination
// format.
let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx, HasVendorXpulpf16alt] in {
def VFCVT_H_AH_INX : XpulpVF_r<0b01100, 0b00101, 0, XpulpVFmtH, GPR, GPR,
                               "vfcvt.h.ah">;
def VFCVT_AH_H_INX : XpulpVF_r<0b01100, 0b00110, 0, XpulpVFmtAH, GPR, GPR,
                               "vfcvt.ah.h">;
}
} // DecoderNamespace = "Xpulpfloat"

// Assembler-only aliases accepted by GAP9 GNU as (see above).
let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in {
def : InstAlias<"vfabs.h $rd, $rs",
                (VFSGNJX_H_INX GPRAV2F16:$rd, GPRAV2F16:$rs, GPRAV2F16:$rs), 0>;
def : InstAlias<"vfneg.h $rd, $rs",
                (VFSGNJN_H_INX GPRAV2F16:$rd, GPRAV2F16:$rs, GPRAV2F16:$rs), 0>;
}
let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in {
def : InstAlias<"vfabs.ah $rd, $rs",
                (VFSGNJX_AH_INX GPRAV2BF16:$rd, GPRAV2BF16:$rs, GPRAV2BF16:$rs), 0>;
def : InstAlias<"vfneg.ah $rd, $rs",
                (VFSGNJN_AH_INX GPRAV2BF16:$rd, GPRAV2BF16:$rs, GPRAV2BF16:$rs), 0>;
}

//===----------------------------------------------------------------------===//
// Xpulpf16alt: scalar bfloat16 code generation (task 20/F053)
//===----------------------------------------------------------------------===//

// float16alt is bf16 in GPRBF16 (the GPRF16 registers), the way upstream
// selects f16 with Zhinx (RISCVInstrInfoZfh.td, the HasStdExtZhinx[min]
// blocks). Differences: the .ah ops have no rounding-mode operand (they
// always round to nearest-even), and the patterns are typed bf16 so that
// they never match an f16 node.

let Predicates = [HasVendorXpulpf16alt] in {
/// Arithmetic
def : Pat<(bf16 (any_fadd FPR16AHINX:$rs1, FPR16AHINX:$rs2)),
          (FADD_AH_INX $rs1, $rs2)>;
def : Pat<(bf16 (any_fsub FPR16AHINX:$rs1, FPR16AHINX:$rs2)),
          (FSUB_AH_INX $rs1, $rs2)>;
def : Pat<(bf16 (any_fmul FPR16AHINX:$rs1, FPR16AHINX:$rs2)),
          (FMUL_AH_INX $rs1, $rs2)>;
def : Pat<(bf16 (any_fdiv FPR16AHINX:$rs1, FPR16AHINX:$rs2)),
          (FDIV_AH_INX $rs1, $rs2)>;
def : Pat<(bf16 (any_fsqrt FPR16AHINX:$rs1)), (FSQRT_AH_INX $rs1)>;

// Sign operations only move the sign bit, so NaN payloads (signalling ones
// too) are kept (GAP9 GCC: fneg.ah, fabs.ah).
def : Pat<(bf16 (fneg FPR16AHINX:$rs1)), (FSGNJN_AH_INX $rs1, $rs1)>;
def : Pat<(bf16 (fabs FPR16AHINX:$rs1)), (FSGNJX_AH_INX $rs1, $rs1)>;
def : PatFprFpr<fcopysign, FSGNJ_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<riscv_fsgnjx, FSGNJX_AH_INX, FPR16AHINX, bf16>;
def : Pat<(bf16 (fcopysign FPR16AHINX:$rs1, (bf16 (fneg FPR16AHINX:$rs2)))),
          (FSGNJN_AH_INX $rs1, $rs2)>;
def : Pat<(bf16 (fcopysign FPR16AHINX:$rs1, (f32 FPR32INX:$rs2))),
          (FSGNJ_AH_INX $rs1, (FCVT_AH_S_INX $rs2))>;
def : Pat<(f32 (fcopysign FPR32INX:$rs1, (bf16 FPR16AHINX:$rs2))),
          (FSGNJ_S_INX $rs1, (FCVT_S_AH_INX $rs2))>;

// Fused multiply-add (GAP9 GCC: fmadd/fmsub/fnmsub/fnmadd.ah).
def : Pat<(bf16 (any_fma FPR16AHINX:$rs1, FPR16AHINX:$rs2, FPR16AHINX:$rs3)),
          (FMADD_AH_INX $rs1, $rs2, $rs3)>;
def : Pat<(bf16 (any_fma FPR16AHINX:$rs1, FPR16AHINX:$rs2,
                         (fneg FPR16AHINX:$rs3))),
          (FMSUB_AH_INX $rs1, $rs2, $rs3)>;
def : Pat<(bf16 (any_fma (fneg FPR16AHINX:$rs1), FPR16AHINX:$rs2,
                         FPR16AHINX:$rs3)),
          (FNMSUB_AH_INX $rs1, $rs2, $rs3)>;
def : Pat<(bf16 (any_fma (fneg FPR16AHINX:$rs1), FPR16AHINX:$rs2,
                         (fneg FPR16AHINX:$rs3))),
          (FNMADD_AH_INX $rs1, $rs2, $rs3)>;
def : Pat<(bf16 (fneg (any_fma_nsz FPR16AHINX:$rs1, FPR16AHINX:$rs2,
                                   FPR16AHINX:$rs3))),
          (FNMADD_AH_INX $rs1, $rs2, $rs3)>;

// fmin/fmax are IEEE 754-2019 minimumNumber/maximumNumber, as upstream maps
// fmin.h/fmax.h.
def : PatFprFpr<fminnum, FMIN_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<fmaxnum, FMAX_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<fminimumnum, FMIN_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<fmaximumnum, FMAX_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<riscv_fmin, FMIN_AH_INX, FPR16AHINX, bf16>;
def : PatFprFpr<riscv_fmax, FMAX_AH_INX, FPR16AHINX, bf16>;
def : Pat<(bf16 (fcanonicalize FPR16AHINX:$rs1)), (FMIN_AH_INX $rs1, $rs1)>;

def : Pat<(riscv_fclass (bf16 FPR16AHINX:$rs1)), (FCLASS_AH_INX $rs1)>;

/// Compares (quiet strict compares are promoted to f32 in lowering).
def : PatSetCC<FPR16AHINX, any_fsetcc, SETEQ, FEQ_AH_INX, bf16>;
def : PatSetCC<FPR16AHINX, any_fsetcc, SETOEQ, FEQ_AH_INX, bf16>;
def : PatSetCC<FPR16AHINX, setcc, SETLT, FLT_AH_INX, bf16>;
def : PatSetCC<FPR16AHINX, setcc, SETOLT, FLT_AH_INX, bf16>;
def : PatSetCC<FPR16AHINX, setcc, SETLE, FLE_AH_INX, bf16>;
def : PatSetCC<FPR16AHINX, setcc, SETOLE, FLE_AH_INX, bf16>;

defm Select_FPR16AHINX : SelectCC_GPR_rrirr<FPR16AHINX, bf16>;

/// Loads and stores: the bf16 is the low half (sub_16) of the GPR that lh
/// loads or sh stores, as the Zhinx (riscv_fmv_h_x) patterns move it.
def : Pat<(bf16 (load (AddrRegImm (XLenVT GPR:$rs1), simm12_lo:$imm12))),
          (EXTRACT_SUBREG (LH GPR:$rs1, simm12_lo:$imm12), sub_16)>;
def : Pat<(store (bf16 FPR16AHINX:$rs2),
                 (AddrRegImm (XLenVT GPR:$rs1), simm12_lo:$imm12)),
          (SH (INSERT_SUBREG (XLenVT (IMPLICIT_DEF)), FPR16AHINX:$rs2, sub_16),
              GPR:$rs1, simm12_lo:$imm12)>;

/// Moves (no conversion), e.g. bitcasts from and to i16.
def : Pat<(bf16 (riscv_fmv_h_x GPR:$src)), (EXTRACT_SUBREG GPR:$src, sub_16)>;
def : Pat<(riscv_fmv_x_anyexth (bf16 FPR16AHINX:$src)),
          (INSERT_SUBREG (XLenVT (IMPLICIT_DEF)), FPR16AHINX:$src, sub_16)>;

/// Conversions
// bfloat16 <-> float.
def : Pat<(bf16 (any_fpround FPR32INX:$rs1)), (FCVT_AH_S_INX $rs1)>;
def : Pat<(f32 (any_fpextend (bf16 FPR16AHINX:$rs1))), (FCVT_S_AH_INX $rs1)>;

// bfloat16 <-> int32. fcvt.w[u].ah rounds to nearest-even (the .ah ops have
// no rounding-mode field), which is what GAP9 GCC emits for (int)float16alt;
// owner decision D6 (Q1) is to match GCC rather than C truncation.
def : Pat<(i32 (any_fp_to_sint (bf16 FPR16AHINX:$rs1))), (FCVT_W_AH_INX $rs1)>;
def : Pat<(i32 (any_fp_to_uint (bf16 FPR16AHINX:$rs1))), (FCVT_WU_AH_INX $rs1)>;
def : Pat<(bf16 (any_sint_to_fp (i32 GPR:$rs1))), (FCVT_AH_W_INX $rs1)>;
def : Pat<(bf16 (any_uint_to_fp (i32 GPR:$rs1))), (FCVT_AH_WU_INX $rs1)>;
} // Predicates = [HasVendorXpulpf16alt]

// bfloat16 <-> binary16. Clang converts through float; the extension is
// exact, so one fcvt.h.ah / fcvt.ah.h rounds the same way (GAP9 GCC emits
// them for these casts).
let Predicates = [HasVendorXpulpf16alt, HasStdExtZhinx] in {
def : Pat<(f16 (any_fpround (f32 (any_fpextend (bf16 FPR16AHINX:$rs1))))),
          (FCVT_H_AH_INX $rs1, FRM_DYN)>;
def : Pat<(bf16 (any_fpround (f32 (any_fpextend (f16 FPR16INX:$rs1))))),
          (FCVT_AH_H_INX $rs1)>;
def : Pat<(bf16 (fcopysign FPR16AHINX:$rs1, (f16 FPR16INX:$rs2))),
          (FSGNJ_AH_INX $rs1, (FCVT_AH_H_INX $rs2))>;
def : Pat<(f16 (fcopysign FPR16INX:$rs1, (bf16 FPR16AHINX:$rs2))),
          (FSGNJ_H_INX $rs1, (FCVT_H_AH_INX $rs2, FRM_DYN))>;
}

// Xpulpv2 addressing: register + register (p.lhu / p.sh). Post-increment
// loads (p.lhu rd, 2(rs1!), as GAP9 GCC) are selected in
// RISCVISelDAGToDAG.cpp (tryPulpIndexedLoad). Post-increment stores are not
// enabled, as for f32 (RISCVISelLowering.cpp): the PULP hardware-loop pass
// does not take a post-increment store as the loop's induction update.
let Predicates = [HasVendorXpulpf16alt, HasPULPExtV2] in {
def : Pat<(bf16 (load (add (i32 GPR:$base), (i32 GPR:$offset)))),
          (EXTRACT_SUBREG (P_LHU_rr (i32 GPR:$base), (i32 GPR:$offset)),
                          sub_16)>;
def : Pat<(store (bf16 FPR16AHINX:$val),
                 (add (i32 GPR:$base), (i32 GPR:$offset))),
          (P_SH_rr (INSERT_SUBREG (XLenVT (IMPLICIT_DEF)), FPR16AHINX:$val,
                                  sub_16),
                   (i32 GPR:$base), (i32 GPR:$offset))>;
}

//===----------------------------------------------------------------------===//
// Xpulpfvec: packed binary16 (v2f16) and bfloat16 (v2bf16) code generation
//===----------------------------------------------------------------------===//

// v2f16 (GAP9 GCC's v2h) lives in one GPR (GPRAV2F16), low lane in bits
// 15:0, as v2i16 does. RISCVISelLowering.cpp makes add, sub, mul, fma,
// minnum/maxnum, neg, abs, copysign and splat_vector Legal and lowers the
// other lane operations (build_vector, extract/insert_vector_elt,
// vector_shuffle) on v2i16, so
// they select the pv.pack/extract/insert/shuffle instructions. Everything
// else is expanded (unrolled into the scalar Zhinx .h instructions):
//  - vfdiv.h / vfsqrt.h are modelled by GVSoC but rejected by GAP9 GNU as,
//    so they are not emitted;
//  - the compares write 0 / 1 per lane, not the all-ones lane mask that a
//    vector setcc must give (setBooleanVectorContents);
//  - vfmre.h is a*b - c on RI5KY and c - a*b on the other GVSoC cores.
// vfmac.h rounds once (GVSoC: lib_flexfloat_madd_round, as fmadd.h), so it
// is an fma; contraction forms it from fmul + fadd under -ffp-contract=fast,
// as GAP9 GCC does. All of them round with the dynamic rounding mode (frm),
// as the scalar .h instructions selected with FRM_DYN.

// The selection patterns of one packed format: VT in RC, lanes of scalar
// type in the GPR operand ScalarOp, instructions with suffix Sfx ("_H_INX"
// or "_AH_INX", and "_R" # Sfx for the .r forms).
//
// A splat (a VT whose two lanes are the same scalar, in a GPR, low 16 bits)
// is the operand of the .r forms, which replicate rs2[15:0] to both lanes. A
// splat is always a splat_vector (RISCVISelLowering.cpp).
multiclass XpulpVFPats<ValueType VT, RegisterClass RC, DAGOperand ScalarOp,
                       string Sfx> {
  defvar Add = !cast<Instruction>("VFADD" # Sfx);
  defvar Sub = !cast<Instruction>("VFSUB" # Sfx);
  defvar Mul = !cast<Instruction>("VFMUL" # Sfx);
  defvar Mac = !cast<Instruction>("VFMAC" # Sfx);
  defvar Min = !cast<Instruction>("VFMIN" # Sfx);
  defvar Max = !cast<Instruction>("VFMAX" # Sfx);
  defvar AddR = !cast<Instruction>("VFADD_R" # Sfx);
  defvar SubR = !cast<Instruction>("VFSUB_R" # Sfx);
  defvar MulR = !cast<Instruction>("VFMUL_R" # Sfx);
  defvar MacR = !cast<Instruction>("VFMAC_R" # Sfx);
  defvar MinR = !cast<Instruction>("VFMIN_R" # Sfx);
  defvar MaxR = !cast<Instruction>("VFMAX_R" # Sfx);
  defvar SgnJ = !cast<Instruction>("VFSGNJ" # Sfx);
  defvar SgnJN = !cast<Instruction>("VFSGNJN" # Sfx);
  defvar SgnJX = !cast<Instruction>("VFSGNJX" # Sfx);

  def : Pat<(VT (any_fadd RC:$rs1, RC:$rs2)), (Add $rs1, $rs2)>;
  def : Pat<(VT (any_fsub RC:$rs1, RC:$rs2)), (Sub $rs1, $rs2)>;
  def : Pat<(VT (any_fmul RC:$rs1, RC:$rs2)), (Mul $rs1, $rs2)>;
  // fma(rs1, rs2, rd): rd is the accumulator, tied to the result.
  def : Pat<(VT (any_fma RC:$rs1, RC:$rs2, RC:$rd)), (Mac $rd, $rs1, $rs2)>;
  def : Pat<(VT (fminnum RC:$rs1, RC:$rs2)), (Min $rs1, $rs2)>;
  def : Pat<(VT (fmaxnum RC:$rs1, RC:$rs2)), (Max $rs1, $rs2)>;
  // The max/min builtins (lowerPULPFP16Intrinsic).
  def : Pat<(VT (riscv_fmin RC:$rs1, RC:$rs2)), (Min $rs1, $rs2)>;
  def : Pat<(VT (riscv_fmax RC:$rs1, RC:$rs2)), (Max $rs1, $rs2)>;
  def : Pat<(VT (fneg RC:$rs1)), (SgnJN $rs1, $rs1)>;
  def : Pat<(VT (fabs RC:$rs1)), (SgnJX $rs1, $rs1)>;
  def : Pat<(VT (fcopysign RC:$rs1, (VT RC:$rs2))), (SgnJ $rs1, $rs2)>;

  // .r forms: one operand is a scalar broadcast to both lanes.
  def : Pat<(VT (any_fadd RC:$rs1, (VT (splat_vector ScalarOp:$rs2)))),
            (AddR $rs1, $rs2)>;
  def : Pat<(VT (any_fsub RC:$rs1, (VT (splat_vector ScalarOp:$rs2)))),
            (SubR $rs1, $rs2)>;
  def : Pat<(VT (any_fmul RC:$rs1, (VT (splat_vector ScalarOp:$rs2)))),
            (MulR $rs1, $rs2)>;
  def : Pat<(VT (any_fma RC:$rs1, (VT (splat_vector ScalarOp:$rs2)), RC:$rd)),
            (MacR $rd, $rs1, $rs2)>;
  def : Pat<(VT (fminnum RC:$rs1, (VT (splat_vector ScalarOp:$rs2)))),
            (MinR $rs1, $rs2)>;
  def : Pat<(VT (fmaxnum RC:$rs1, (VT (splat_vector ScalarOp:$rs2)))),
            (MaxR $rs1, $rs2)>;

  // The splat itself (when it is not folded into a .r form): pv.pack.h of
  // the scalar with itself. The other build_vectors are lowered on v2i16.
  def : Pat<(VT (splat_vector ScalarOp:$rs1)),
            (COPY_TO_REGCLASS
               (PV_PACK_H (INSERT_SUBREG (XLenVT (IMPLICIT_DEF)), ScalarOp:$rs1,
                                         sub_16),
                          (INSERT_SUBREG (XLenVT (IMPLICIT_DEF)), ScalarOp:$rs1,
                                         sub_16)),
               RC)>;
}

let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in
defm : XpulpVFPats<v2f16, GPRAV2F16, FPR16INX, "_H_INX">;

// Packed bfloat16 (v2bf16, GCC's v2ah) with the .ah forms: the same set of
// operations, for the same reasons. The .ah instructions always round to
// nearest-even, like the scalar .ah ones (no rounding-mode field), and
// vfmac.ah rounds once (GVSoC rv32Xfvec.hpp: VF_OP3(mac, madd_round, ah)).
let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in
defm : XpulpVFPats<v2bf16, GPRAV2BF16, FPR16AHINX, "_AH_INX">;

// v2f16 and v2bf16 are the same 32 bits as i32 / v2i16 / v4i8 in the same
// GPR: a bitcast is a register class change. f32 <-> v2f16 / v2bf16 are in
// RISCVInstrInfoXpulp.td, with the other packed vectors.
let Predicates = [HasVendorXpulpfvec] in {
foreach VTRC = [[v2f16, GPRAV2F16], [v2bf16, GPRAV2BF16]] in {
  defvar VT = !cast<ValueType>(VTRC[0]);
  defvar RC = !cast<RegisterClass>(VTRC[1]);
  def : Pat<(VT (bitconvert (i32 GPR:$rs1))), (COPY_TO_REGCLASS GPR:$rs1, RC)>;
  def : Pat<(i32 (bitconvert (VT RC:$rs1))), (COPY_TO_REGCLASS RC:$rs1, GPR)>;
  def : Pat<(VT (bitconvert (v2i16 GPRAV2:$rs1))),
            (COPY_TO_REGCLASS GPRAV2:$rs1, RC)>;
  def : Pat<(v2i16 (bitconvert (VT RC:$rs1))),
            (COPY_TO_REGCLASS RC:$rs1, GPRAV2)>;
  def : Pat<(VT (bitconvert (v4i8 GPRAV4:$rs1))),
            (COPY_TO_REGCLASS GPRAV4:$rs1, RC)>;
  def : Pat<(v4i8 (bitconvert (VT RC:$rs1))),
            (COPY_TO_REGCLASS RC:$rs1, GPRAV4)>;
}
def : Pat<(v2bf16 (bitconvert (v2f16 GPRAV2F16:$rs1))),
          (COPY_TO_REGCLASS GPRAV2F16:$rs1, GPRAV2BF16)>;
def : Pat<(v2f16 (bitconvert (v2bf16 GPRAV2BF16:$rs1))),
          (COPY_TO_REGCLASS GPRAV2BF16:$rs1, GPRAV2F16)>;
}

// The packed conversion builtins (GAP9 GCC: one vfcvt each). The pairs are
// their 32 bits in a GPR; the to-int forms round with frm and saturate, the
// .ah forms round to nearest-even.
class PulpVFCvtPat<Intrinsic Intr, Instruction Inst>
    : Pat<(i32 (Intr (i32 GPR:$rs1))), (Inst GPR:$rs1)>;
let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx] in {
def : PulpVFCvtPat<int_riscv_pulp_v2hftov2hi, VFCVT_X_H_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2hftov2hi_u, VFCVT_XU_H_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2hitov2hf, VFCVT_H_X_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2hitov2hf_u, VFCVT_H_XU_INX>;
}
let Predicates = [HasVendorXpulpfvec, HasVendorXpulpf16alt] in {
def : PulpVFCvtPat<int_riscv_pulp_v2ohftov2hi, VFCVT_X_AH_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2ohftov2hi_u, VFCVT_XU_AH_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2hitov2ohf, VFCVT_AH_X_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2hitov2ohf_u, VFCVT_AH_XU_INX>;
}
let Predicates = [HasVendorXpulpfvec, HasStdExtZhinx, HasVendorXpulpf16alt] in {
def : PulpVFCvtPat<int_riscv_pulp_v2hftov2ohf, VFCVT_AH_H_INX>;
def : PulpVFCvtPat<int_riscv_pulp_v2ohftov2hf, VFCVT_H_AH_INX>;
}
