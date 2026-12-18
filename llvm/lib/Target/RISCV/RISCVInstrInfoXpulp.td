//===-- RISCVInstrInfoPULP.td - RISC-V PULP extension ----- *- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the RISC-V instructions from the non-standard 'PULP'
// instruction set extension.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// RISC-V specific DAG Nodes
//===----------------------------------------------------------------------===//

def uimm13_lsb0 : Operand<OtherVT>,
                  ImmLeaf<XLenVT, [{return isShiftedUInt<12, 1>(Imm);}]>  {
  let ParserMatchClass = UImmAsmOperand<13, "Lsb0">;
  let EncoderMethod = "getImmOpValueAsrN<1>";
  let DecoderMethod = "decodeUImmOperand<13>";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isShiftedInt<12, 1>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

// PULP-private operand. Upstream (Xwchc) has its own, different uimm6_lsb0.
def uimm6_lsb0_pulp : Operand<OtherVT>,
                      ImmLeaf<XLenVT, [{return isShiftedUInt<5, 1>(Imm);}]>  {
  let ParserMatchClass = UImmAsmOperand<6, "Lsb0Pulp">;
  let EncoderMethod = "getImmOpValueAsrN<1>";
  let DecoderMethod = "decodeUImmOperand<13>";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isShiftedInt<5, 1>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

// End-of-loop / start-of-loop label of the hardware-loop instructions
// (lp.setup, lp.starti, lp.endi; 12-bit field). The assembler accepts either
// a bare symbol (encoded through fixup_pulpv2_loop_setup) or a constant that
// is the raw field value. Like upstream's simm13_lsb0 (SImmAsmOperand<13,
// "Lsb0">, matched by isBareSimmNLsb0), the parser class accepts both.
def uimm12pcrel : Operand<XLenVT>, ImmLeaf<XLenVT, [{return isUInt<12>(Imm);}]> {
  let ParserMatchClass = UImmAsmOperand<12, "PCRel">;
  let DecoderMethod = "decodeUImmOperand<12>";
}

// End-of-loop label of lp.setupi (5-bit field). Upstream's uimm5 now encodes
// through getImmOpValue and accepts constants only (95c5386ddb8a), so the
// label needs its own operand, like uimm12pcrel above, whose default encoder
// (getMachineOpValue) emits fixup_pulpv2_loop_setupi.
// The assembler accepts a bare symbol or a constant, as for uimm12pcrel.
def uimm5pcrel : Operand<XLenVT>, ImmLeaf<XLenVT, [{return isUInt<5>(Imm);}]> {
  let ParserMatchClass = UImmAsmOperand<5, "PCRel">;
  let DecoderMethod = "decodeUImmOperand<5>";
  let OperandType = "OPERAND_UIMM5";
  let OperandNamespace = "RISCVOp";
}

// tuimm12 predicate - same ass uimm, but use TargetConstant (TImmLeaf)
// instead of Constant (ImmLeaf)
// FIXME: factor common code between uimm12 and tuimm12
def tuimm12 : Operand<XLenVT>, TImmLeaf<XLenVT, [{return isUInt<12>(Imm);}]> {
  let ParserMatchClass = UImmAsmOperand<12>;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeUImmOperand<12>";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isUInt<12>(Imm);
    return MCOp.isBareSymbolRef();
  }];
  let OperandType = "OPERAND_UIMM12";
  let OperandNamespace = "RISCVOp";
}

def powerOf2Minus1_pulp : TImmLeaf<XLenVT, [{ return isPowerOf2_32(Imm+1);   }]>;
def negativePowerOf2    : TImmLeaf<XLenVT, [{ return isPowerOf2_32(-Imm);    }]>;
def powerOf2            : TImmLeaf<XLenVT, [{ return isPowerOf2_32(Imm);     }]>;
// ImmLeaf twins of powerOf2Minus1_pulp/negativePowerOf2 for the plain-C clamp idioms: smin/smax
// operands are ordinary constants, which a TImmLeaf (TargetConstant only) never
// matches (upstream CORE-V powerOf2Minus1, RISCVInstrInfoXCV.td:723, is an ImmLeaf
// too). The bound is capped at 2^30-1 so the p.clip/p.clipu field stays <= 31.
def powerOf2Minus1_imm_pulp : ImmLeaf<XLenVT, [{
  return isPowerOf2_32(Imm+1) && isUInt<30>(Imm); }]>;
def negativePowerOf2_imm    : ImmLeaf<XLenVT, [{
  return isPowerOf2_32(-Imm) && -Imm <= (1 << 30); }]>;
def mask                : TImmLeaf<XLenVT, [{ return isMask_32(Imm);         }]>;
def flippedMask         : TImmLeaf<XLenVT, [{ return isMask_32(~Imm);        }]>;
def shiftedMask         : TImmLeaf<XLenVT, [{ return isShiftedMask_32(Imm);  }]>;
def shiftedFlippedMask  : TImmLeaf<XLenVT, [{ return isShiftedMask_32(~Imm); }]>;
// ImmLeaf twins of shiftedMask/shiftedFlippedMask for the plain-C p.bset/p.bclr
// idioms (x | C, x & C): their constant is an ordinary Constant, which a TImmLeaf
// never matches. Like upstream Zbs BCLRMask/SingleBitSetMask
// (RISCVInstrInfoZb.td:61-72), masks that fit a 12-bit signed immediate are left
// to a single andi/ori. 0xffff is left to p.exthz.
def shiftedMask_imm        : ImmLeaf<XLenVT, [{
  return isShiftedMask_32(Imm) && !isInt<12>(Imm); }]>;
def shiftedFlippedMask_imm : ImmLeaf<XLenVT, [{
  return isShiftedMask_32(~Imm) && !isInt<12>(Imm) && Imm != 0xffff; }]>;
// Bit-field width of the bextract builtins, 1..32; p.extract[u] encodes width-1.
def bitFieldWidth       : TImmLeaf<XLenVT, [{ return Imm >= 1 && Imm <= 32; }]>;

//===----------------------------------------------------------------------===//
// Operand and SDNode transformation definitions.
//===----------------------------------------------------------------------===//

// Fields of the mask of p.extract[u]r (width-1 in bits 9:5, offset in bits
// 4:0), as the immediates of p.extract[u].
def extInsMaskWidthMinus1 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant((N->getZExtValue() >> 5) & 0x1f, SDLoc(N),
                                   N->getValueType(0));
}]>;
def extInsMaskOffset : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(N->getZExtValue() & 0x1f, SDLoc(N),
                                   N->getValueType(0));
}]>;

def trailing1sPlus1_pulp : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(
                          countr_one<uint32_t>(N->getSExtValue()) + 1,
                          SDLoc(N), N->getValueType(0));
}]>;

def minus1 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(N->getSExtValue() - 1,
                                   SDLoc(N), N->getValueType(0));
}]>;

def 31minus : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(31 - N->getSExtValue(),
                                   SDLoc(N), N->getValueType(0));
}]>;

def extractOffset : SDNodeXForm<sra, [{
  return CurDAG->getTargetConstant(N->getConstantOperandVal(1)
                                   - N->getOperand(0)->getConstantOperandVal(1),
                                   SDLoc(N), N->getValueType(0));
}]>;

def trailing1s : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(
                          countr_one<uint32_t>(N->getSExtValue()),
                          SDLoc(N), N->getValueType(0));
}]>;

def flippedMaskWidthMinus1 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(31
                          - countl_one<uint32_t>(N->getSExtValue())
                          - countr_one<uint32_t>(N->getSExtValue()),
                          SDLoc(N), N->getValueType(0));
}]>;

def trailing0s : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(
                          countr_zero<uint32_t>(N->getSExtValue()),
                          SDLoc(N), N->getValueType(0));
}]>;

def maskWidthMinus1 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(31
                          - countl_zero<uint32_t>(N->getSExtValue())
                          - countr_zero<uint32_t>(N->getSExtValue()),
                          SDLoc(N), N->getValueType(0));
}]>;

// // Converts an immediate offset into an immediate mask with
// // only one bit set in the position specified by the offset
// // value itself (aka: at an offset from the lsb)
// def offsetMask : SDNodeXForm<timm, [{
//   return CurDAG->getTargetConstant(0x1u << N->getSExtValue(),
//                                    SDLoc(N), N->getValueType(0));
// }]>;

//===----------------------------------------------------------------------===//
// Opcodes
//===----------------------------------------------------------------------===//

// Post-increment operations
// The PULP opcodes are the standard custom-0/1/2, LOAD and STORE opcodes
// (OPC_CUSTOM_0, OPC_CUSTOM_1, OPC_CUSTOM_2, OPC_LOAD, OPC_STORE).

//===----------------------------------------------------------------------===//
// Instruction class templates
//===----------------------------------------------------------------------===//

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {

class Pulp_ALU_r<bits<7> funct7, bits<3> funct3,
                 RISCVOpcode opcode, string opcodestr>
    : RVInstR<funct7, funct3, opcode, (outs GPR:$rd), (ins GPR:$rs1),
              opcodestr, "$rd, $rs1">,
      Sched<[WriteIALU, ReadIALU]> {
  let rs2 = 0;
}

class Pulp_ALU_rr<bits<7> funct7, bits<3> funct3, RISCVOpcode opcode, string opcodestr,
                  RegisterClass ty1 = GPR, RegisterClass ty2 = ty1, RegisterClass resty = ty1>
    : RVInstR<funct7, funct3, opcode, (outs resty:$rd), (ins ty1:$rs1, ty2:$rs2),
              opcodestr, "$rd, $rs1, $rs2">,
      Sched<[WriteIALU, ReadIALU, ReadIALU]>;

class Pulp_ALU_rr_wb<bits<7> funct7, bits<3> funct3, RISCVOpcode opcode, string opcodestr,
                     RegisterClass ty1 = GPR, RegisterClass ty2 = ty1, RegisterClass resty = ty1>
    : RVInstR<funct7, funct3, opcode, (outs resty:$rd_wb), (ins resty:$rd, ty1:$rs1, ty2:$rs2),
              opcodestr, "$rd, $rs1, $rs2">,
      Sched<[WriteIALU, ReadIALU, ReadIALU]> {
  let Constraints = "$rd = $rd_wb";
}

class Pulp_ALU_ri<bits<7> funct7, bits<3> funct3, string opcodestr>
    : RVInstR<funct7, funct3, OPC_OP, (outs GPR:$rd), (ins GPR:$rs1, uimm5:$rs2),
              opcodestr, "$rd, $rs1, $rs2">,
      Sched<[WriteIALU, ReadIALU]>;

class Pulp_ALU_rii<bits<2> funct2, bits<3> funct3, string opcodestr>
    : RVInst<(outs GPR:$rd), (ins GPR:$rs1, uimm5:$Is3, uimm5:$Is2),
              opcodestr, "$rd, $rs1, $Is3, $Is2", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU]> {
  bits<5> Is3;
  bits<5> Is2;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-30} = funct2;
  let Inst{29-25} = Is3;
  let Inst{24-20} = Is2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = 0b0110011;
}

class Pulp_ALU_rii_wb<bits<2> funct2, bits<3> funct3, string opcodestr>
    : RVInst<(outs GPR:$rd_wb), (ins GPR:$rd, GPR:$rs1, uimm5:$Is3, uimm5:$Is2),
              opcodestr, "$rd, $rs1, $Is3, $Is2", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU]> {
  bits<5> Is3;
  bits<5> Is2;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-30} = funct2;
  let Inst{29-25} = Is3;
  let Inst{24-20} = Is2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = 0b0110011;

  let Constraints = "$rd = $rd_wb";
}

class Pulp_ALU_rri<bits<2> funct2, bits<3> funct3, RISCVOpcode opcode, string opcodestr>
    : RVInst<(outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2, uimm5:$Is3),
              opcodestr, "$rd, $rs1, $rs2, $Is3", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU, ReadIALU]> {
  bits<5> Is3;
  bits<5> rs2;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-30} = funct2;
  let Inst{29-25} = Is3;
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = opcode.Value;
}

class Pulp_ALU_rri_wb<bits<2> funct2, bits<3> funct3, RISCVOpcode opcode, string opcodestr>
    : RVInst<(outs GPR:$rd_wb), (ins GPR:$rd, GPR:$rs1, GPR:$rs2, uimm5:$Is3),
              opcodestr, "$rd, $rs1, $rs2, $Is3", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU, ReadIALU]> {
  bits<5> Is3;
  bits<5> rs2;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-30} = funct2;
  let Inst{29-25} = Is3;
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = opcode.Value;

  let Constraints = "$rd = $rd_wb";
}

} // let hasSideEffects = 0, mayLoad = 0, mayStore = 0

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class Pulp_ALU_vsci<bits<5> funct5, bit F, bits<3> funct3, string opcodestr,
                    RegisterClass vec, Operand sci, RegisterClass res = vec>
    : RVInst<(outs res:$rd), (ins vec:$rs1, sci:$Imm6), opcodestr,
             "$rd, $rs1, $Imm6", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU]> {
  bits<6> Imm6;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-27} = funct5;
  let Inst{26} = F;
  let Inst{25} = Imm6{0};
  let Inst{24-20} = Imm6{5-1};
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = 0b1010111;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class Pulp_ALU_vsci_wb<bits<5> funct5, bit F, bits<3> funct3, string opcodestr,
                    RegisterClass vec, Operand sci, RegisterClass res = vec>
    : RVInst<(outs res:$rd_wb), (ins res:$rd, vec:$rs1, sci:$Imm6), opcodestr,
             "$rd, $rs1, $Imm6", [], InstFormatOther>,
      Sched<[WriteIALU, ReadIALU]> {
  bits<6> Imm6;
  bits<5> rs1;
  bits<5> rd;

  let Constraints = "$rd = $rd_wb";
  let Inst{31-27} = funct5;
  let Inst{26} = F;
  let Inst{25} = Imm6{0};
  let Inst{24-20} = Imm6{5-1};
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = 0b1010111;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0, isBranch = 1, isTerminator = 1 in
class Pulp_Immediate_Branch<bits<3> funct3, string opcodestr>
      : RVInstB<funct3, OPC_BRANCH, (outs),
                (ins GPR:$rs1, simm5:$rs2, bare_simm13_lsb0:$imm12),
                opcodestr, "$rs1, $rs2, $imm12">,
        Sched<[WriteJmp, ReadJmp, ReadJmp]>;

multiclass SC_SCI_H_B<bits<5> funct5, bit F, Operand sci, string opcodestr> {
  def _H     : Pulp_ALU_rr<{funct5, F, 0}, 0b000, OPC_OP_V, "pv." # opcodestr # ".h", GPRAV2>;
  def _SC_H  : Pulp_ALU_rr<{funct5, F, 0}, 0b100, OPC_OP_V, "pv." # opcodestr # ".sc.h", GPRAV2, GPR>;
  def _SCI_H : Pulp_ALU_vsci<funct5, F,    0b110,                         "pv." # opcodestr # ".sci.h", GPRAV2, sci>;
  def _B     : Pulp_ALU_rr<{funct5, F, 0}, 0b001, OPC_OP_V, "pv." # opcodestr # ".b", GPRAV4>;
  def _SC_B  : Pulp_ALU_rr<{funct5, F, 0}, 0b101, OPC_OP_V, "pv." # opcodestr # ".sc.b", GPRAV4, GPR>;
  def _SCI_B : Pulp_ALU_vsci<funct5, F,    0b111,                         "pv." # opcodestr # ".sci.b", GPRAV4, sci>;
}

multiclass DOTP<bits<5> funct5, bit F, Operand sci, string opcodestr> {
  def _H     : Pulp_ALU_rr<{funct5, F, 0}, 0b000, OPC_OP_V, "pv." # opcodestr # ".h", GPRAV2, GPRAV2, GPR>;
  def _SC_H  : Pulp_ALU_rr<{funct5, F, 0}, 0b100, OPC_OP_V, "pv." # opcodestr # ".sc.h", GPRAV2, GPR, GPR>;
  def _SCI_H : Pulp_ALU_vsci<funct5, F,    0b110,                         "pv." # opcodestr # ".sci.h", GPRAV2, sci, GPR>;
  def _B     : Pulp_ALU_rr<{funct5, F, 0}, 0b001, OPC_OP_V, "pv." # opcodestr # ".b", GPRAV4, GPRAV4, GPR>;
  def _SC_B  : Pulp_ALU_rr<{funct5, F, 0}, 0b101, OPC_OP_V, "pv." # opcodestr # ".sc.b", GPRAV4, GPR, GPR>;
  def _SCI_B : Pulp_ALU_vsci<funct5, F,    0b111,                         "pv." # opcodestr # ".sci.b", GPRAV4, sci, GPR>;
}

multiclass SDOTP<bits<5> funct5, bit F, Operand sci, string opcodestr> {
  def _H     : Pulp_ALU_rr_wb<{funct5, F, 0}, 0b000, OPC_OP_V, "pv." # opcodestr # ".h", GPRAV2, GPRAV2, GPR>;
  def _SC_H  : Pulp_ALU_rr_wb<{funct5, F, 0}, 0b100, OPC_OP_V, "pv." # opcodestr # ".sc.h", GPRAV2, GPR, GPR>;
  def _SCI_H : Pulp_ALU_vsci_wb<funct5, F,    0b110,                         "pv." # opcodestr # ".sci.h", GPRAV2, sci, GPR>;
  def _B     : Pulp_ALU_rr_wb<{funct5, F, 0}, 0b001, OPC_OP_V, "pv." # opcodestr # ".b", GPRAV4, GPRAV4, GPR>;
  def _SC_B  : Pulp_ALU_rr_wb<{funct5, F, 0}, 0b101, OPC_OP_V, "pv." # opcodestr # ".sc.b", GPRAV4, GPR, GPR>;
  def _SCI_B : Pulp_ALU_vsci_wb<funct5, F,    0b111,                         "pv." # opcodestr # ".sci.b", GPRAV4, sci, GPR>;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in
multiclass Pulp_Store<bits<2> funct2, string opcodestr> {

    def _ri_PostIncrement
      : RVInstS<{0, funct2}, OPC_CUSTOM_1, (outs GPR:$rs1_wb),
      (ins GPR:$rs2, GPR:$rs1, simm12_lo:$imm12), opcodestr, "$rs2, ${imm12}(${rs1}!)">{
        let Constraints = "$rs1 = $rs1_wb";
        let isAdd = 1;
      }

    def _rr_PostIncrement
      : RVInstR<0b0000000, {1, funct2}, OPC_CUSTOM_1, (outs GPR:$rs1_wb),
      (ins GPR:$rs2, GPR:$rs1, GPR:$rd), opcodestr, "$rs2, ${rd}(${rs1}!)">{
        let Constraints = "$rs1 = $rs1_wb";
        let isAdd = 1;
      }

    def _rr
      : RVInstR<0b0000000, {1, funct2}, OPC_STORE, (outs),
      (ins GPR:$rs2, GPR:$rs1, GPR:$rd), opcodestr, "$rs2, ${rd}(${rs1})">;
}

let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in
multiclass Pulp_Load<bits<7> funct7, bits<3> funct3, string opcodestr> {

  def _ri_PostIncrement
    : RVInstI<funct3, OPC_CUSTOM_0, (outs GPR:$rd, GPR:$rs1_wb),
    (ins GPR:$rs1, simm12_lo:$imm12), opcodestr, "$rd, ${imm12}(${rs1}!)">{
      let Constraints = "$rs1 = $rs1_wb";
      let isAdd = 1;
    }

  def _rr_PostIncrement
    : RVInstR<funct7, 0b111, OPC_CUSTOM_0, (outs GPR:$rd, GPR:$rs1_wb),
    (ins GPR:$rs1, GPR:$rs2), opcodestr, "$rd, ${rs2}(${rs1}!)">{
      let Constraints = "$rs1 = $rs1_wb";
      let isAdd = 1;
    }

  def _rr
    : RVInstR<funct7, 0b111, OPC_LOAD, (outs GPR:$rd),
    (ins GPR:$rs1, GPR:$rs2), opcodestr, "$rd, ${rs2}(${rs1})">;
}

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [IsRV32, HasPULPExtV2], DecoderNamespace = "RV32Xpulp" in {

let hasSideEffects = 1, mayStore = 1 in
  def PULP_ELW : Load_ri<0b110, "p.elw">, Sched<[WriteLDW, ReadMemBase]>;

// Hardware loops

// The lp.setup / lp.setupi instructions below are marked isNotDuplicable, so
// tail duplication (and the other passes that honour the flag) never copies
// them. Otherwise tail duplication could copy the preheader
// holding the setup into another predecessor, and one loop would be entered
// by two setups. PULPFixupHwLoops then splits the loop's last block once per
// setup, and the second split ends that setup's loop one instruction early
// (wrong code, backlog B03/B82). This follows ARM's low-overhead-loop start
// instructions (t2WLS, t2DLS, t2DoLoopStart, t2WhileLoopStart*), which are
// isNotDuplicable in ARMInstrThumb2.td; TailDuplicator::shouldTailDuplicate
// refuses to duplicate a block containing such an instruction.

def LOOP0setup : Instruction, Sched<[ReadIALU, WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;
    bits<5> rs1;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;
    let isNotDuplicable = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = rs1;
    let Inst{14-12} = 0b100;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL, GPR:$rs1);
    dag OutOperandList = (outs);

    let AsmString = "lp.setup\tx0, $rs1, $uimmL";
}

def LOOP1setup : Instruction, Sched<[ReadIALU, WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;
    bits<5> rs1;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;
    let isNotDuplicable = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = rs1;
    let Inst{14-12} = 0b100;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL, GPR:$rs1);
    dag OutOperandList = (outs);

    let AsmString = "lp.setup\tx1, $rs1, $uimmL";
}

def LOOP0setupi : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;
    bits<5> uimmS;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;
    let isNotDuplicable = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = uimmS;
    let Inst{14-12} = 0b101;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm5pcrel:$uimmS, uimm12:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.setupi\tx0, $uimmL, $uimmS";

}

def LOOP1setupi : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;
    bits<5> uimmS;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;
    let isNotDuplicable = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = uimmS;
    let Inst{14-12} = 0b101;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm5pcrel:$uimmS, uimm12:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.setupi\tx1, $uimmL, $uimmS";

}

def LOOP0starti : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b000;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.starti\tx0, $uimmL";

}

def LOOP1starti : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b000;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.starti\tx1, $uimmL";

}

def LOOP0endi : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b001;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.endi\tx0, $uimmL";

}

def LOOP1endi : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b001;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12pcrel:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.endi\tx1, $uimmL";

}

def LOOP0counti : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b011;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.counti\tx0, $uimmL";

}

def LOOP1counti : Instruction, Sched<[WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<12> uimmL;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = uimmL;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b011;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm12:$uimmL);
    dag OutOperandList = (outs);

    let AsmString = "lp.counti\tx1, $uimmL";

}

def LOOP0count : Instruction, Sched<[ReadIALU, WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<5> uimmS;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = 0b000000000000;
    let Inst{19-15} = uimmS;
    let Inst{14-12} = 0b010;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b0;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm5:$uimmS);
    dag OutOperandList = (outs);

    let AsmString = "lp.count\tx0, $uimmS";

}

def LOOP1count : Instruction, Sched<[ReadIALU, WriteCSR]> {

    bits<32> Inst;
    bits<32> SoftFail = 0;
    bits<5> uimmS;

    let Namespace = "RISCV";
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
    let Size = 4;
    let isTerminator = 1;

    let Inst{31-20} = 0b000000000000;
    let Inst{19-15} = uimmS;
    let Inst{14-12} = 0b010;
    let Inst{11-8} = 0b0000;
    let Inst{7} = 0b1;
    let Inst{6-0} = 0b1111011;

    dag InOperandList = (ins uimm5:$uimmS);
    dag OutOperandList = (outs);

    let AsmString = "lp.count\tx1, $uimmS";
}

// End of a hardware loop range, placed by PULPFixupHwLoops as the terminator
// of the block that holds the last instruction of the loop. It stands for the
// jump back to the loop start ($header) that the hardware performs when it
// reaches the end address with iterations left, so that the machine CFG
// (whose back edge LoopEnd -> header already exists) is explained by an
// instruction and the machine verifier can check the function. It is not an
// instruction of the ISA: it has size 0 and the asm printer emits nothing for
// it. Same role as Hexagon's ENDLOOP0 (HexagonPseudo.td), which the Hexagon
// MC lowering also turns into no instruction word. isMeta: no code, so no
// line-table row (DwarfDebug) and no asm-printer instruction count either, as
// for AMDGPU's zero-size WAVE_BARRIER/SCHED_BARRIER (SIInstructions.td).
let isBranch = 1, isTerminator = 1, hasSideEffects = 0, mayLoad = 0,
    mayStore = 0, Size = 0, isMeta = 1 in
def PseudoLOOPend : Pseudo<(outs), (ins bare_simm13_lsb0:$header), []>;

// Bit manipulation operations
def P_EXTRACT :   Pulp_ALU_rii   <0b11, 0b000, "p.extract">;
def P_EXTRACTU :  Pulp_ALU_rii   <0b11, 0b001, "p.extractu">;
def P_INSERT :    Pulp_ALU_rii_wb<0b11, 0b010, "p.insert">;
def P_BCLR :      Pulp_ALU_rii   <0b11, 0b011, "p.bclr">;
def P_BSET :      Pulp_ALU_rii   <0b11, 0b100, "p.bset">;

def P_EXTRACTR :  Pulp_ALU_rr   <0b1000000, 0b000, OPC_OP, "p.extractr">;
def P_EXTRACTUR : Pulp_ALU_rr   <0b1000000, 0b001, OPC_OP, "p.extractur">;
def P_INSERTR :   Pulp_ALU_rr_wb<0b1000000, 0b010, OPC_OP, "p.insertr">;
def P_BCLRR :     Pulp_ALU_rr   <0b1000000, 0b011, OPC_OP, "p.bclrr">;
def P_BSETR :     Pulp_ALU_rr   <0b1000000, 0b100, OPC_OP, "p.bsetr">;

def P_ROR :       Pulp_ALU_rr<0b0000100, 0b101, OPC_OP, "p.ror">;
def P_FF1 :       Pulp_ALU_r <0b0001000, 0b000, OPC_OP, "p.ff1">;
def P_FL1 :       Pulp_ALU_r <0b0001000, 0b001, OPC_OP, "p.fl1">;
def P_CLB :       Pulp_ALU_r <0b0001000, 0b010, OPC_OP, "p.clb">;
def P_CNT :       Pulp_ALU_r <0b0001000, 0b011, OPC_OP, "p.cnt">;

// General ALU operations
def P_ABS :    Pulp_ALU_r <0b0000010, 0b000, OPC_OP, "p.abs">;
def P_SLET :   Pulp_ALU_rr<0b0000010, 0b010, OPC_OP, "p.slet">;
def P_SLETU :  Pulp_ALU_rr<0b0000010, 0b011, OPC_OP, "p.sletu">;
def P_MIN :    Pulp_ALU_rr<0b0000010, 0b100, OPC_OP, "p.min">;
def P_MINU :   Pulp_ALU_rr<0b0000010, 0b101, OPC_OP, "p.minu">;
def P_MAX :    Pulp_ALU_rr<0b0000010, 0b110, OPC_OP, "p.max">;
def P_MAXU :   Pulp_ALU_rr<0b0000010, 0b111, OPC_OP, "p.maxu">;
def P_EXTHS :  Pulp_ALU_r <0b0001000, 0b100, OPC_OP, "p.exths">;
def P_EXTHZ :  Pulp_ALU_r <0b0001000, 0b101, OPC_OP, "p.exthz">;
def P_EXTBS :  Pulp_ALU_r <0b0001000, 0b110, OPC_OP, "p.extbs">;
def P_EXTBZ :  Pulp_ALU_r <0b0001000, 0b111, OPC_OP, "p.extbz">;

def P_CLIP :   Pulp_ALU_ri<0b0001010, 0b001, "p.clip">;
def P_CLIPU :  Pulp_ALU_ri<0b0001010, 0b010, "p.clipu">;
def P_CLIPR :  Pulp_ALU_rr<0b0001010, 0b101, OPC_OP, "p.clipr">;
def P_CLIPUR : Pulp_ALU_rr<0b0001010, 0b110, OPC_OP, "p.clipur">;

def P_ADDN :    Pulp_ALU_rri<0b00, 0b010, OPC_CUSTOM_2, "p.addn">;
def P_ADDUN :   Pulp_ALU_rri<0b10, 0b010, OPC_CUSTOM_2, "p.addun">;
def P_ADDRN :   Pulp_ALU_rri<0b00, 0b110, OPC_CUSTOM_2, "p.addrn">;
def P_ADDURN :  Pulp_ALU_rri<0b10, 0b110, OPC_CUSTOM_2, "p.addurn">;
def P_SUBN :    Pulp_ALU_rri<0b00, 0b011, OPC_CUSTOM_2, "p.subn">;
def P_SUBUN :   Pulp_ALU_rri<0b10, 0b011, OPC_CUSTOM_2, "p.subun">;
def P_SUBRN :   Pulp_ALU_rri<0b00, 0b111, OPC_CUSTOM_2, "p.subrn">;
def P_SUBURN :  Pulp_ALU_rri<0b10, 0b111, OPC_CUSTOM_2, "p.suburn">;
def P_ADDNR :   Pulp_ALU_rr_wb<0b0100000, 0b010, OPC_CUSTOM_2, "p.addnr">;
def P_ADDUNR :  Pulp_ALU_rr_wb<0b1100000, 0b010, OPC_CUSTOM_2, "p.addunr">;
def P_ADDRNR :  Pulp_ALU_rr_wb<0b0100000, 0b110, OPC_CUSTOM_2, "p.addrnr">;
def P_ADDURNR : Pulp_ALU_rr_wb<0b1100000, 0b110, OPC_CUSTOM_2, "p.addurnr">;
def P_SUBNR :   Pulp_ALU_rr_wb<0b0100000, 0b011, OPC_CUSTOM_2, "p.subnr">;
def P_SUBUNR :  Pulp_ALU_rr_wb<0b1100000, 0b011, OPC_CUSTOM_2, "p.subunr">;
def P_SUBRNR :  Pulp_ALU_rr_wb<0b0100000, 0b111, OPC_CUSTOM_2, "p.subrnr">;
def P_SUBURNR : Pulp_ALU_rr_wb<0b1100000, 0b111, OPC_CUSTOM_2, "p.suburnr">;

// Instructions: immediate branches
def P_BEQIMM : Pulp_Immediate_Branch<0b010, "p.beqimm">;
def P_BNEIMM : Pulp_Immediate_Branch<0b011, "p.bneimm">;

// Instructions: MAC operations
def P_MAC :      Pulp_ALU_rr_wb<0b0100001, 0b000, OPC_OP, "p.mac">;
def P_MSU :      Pulp_ALU_rr_wb<0b0100001, 0b001, OPC_OP, "p.msu">;

def P_MULS :     Pulp_ALU_rr   <0b1000000, 0b000, OPC_CUSTOM_2, "p.muls">;
def P_MULHHS :   Pulp_ALU_rr   <0b1100000, 0b000, OPC_CUSTOM_2, "p.mulhhs">;
def P_MULSN :    Pulp_ALU_rri       <0b10, 0b000, OPC_CUSTOM_2, "p.mulsn">;
def P_MULHHSN :  Pulp_ALU_rri       <0b11, 0b000, OPC_CUSTOM_2, "p.mulhhsn">;
def P_MULSRN :   Pulp_ALU_rri       <0b10, 0b100, OPC_CUSTOM_2, "p.mulsrn">;
def P_MULHHSRN : Pulp_ALU_rri       <0b11, 0b100, OPC_CUSTOM_2, "p.mulhhsrn">;
def P_MULU :     Pulp_ALU_rr   <0b0000000, 0b000, OPC_CUSTOM_2, "p.mulu">;
def P_MULHHU :   Pulp_ALU_rr   <0b0100000, 0b000, OPC_CUSTOM_2, "p.mulhhu">;
def P_MULUN :    Pulp_ALU_rri       <0b00, 0b000, OPC_CUSTOM_2, "p.mulun">;
def P_MULHHUN :  Pulp_ALU_rri       <0b01, 0b000, OPC_CUSTOM_2, "p.mulhhun">;
def P_MULURN :   Pulp_ALU_rri       <0b00, 0b100, OPC_CUSTOM_2, "p.mulurn">;
def P_MULHHURN : Pulp_ALU_rri       <0b01, 0b100, OPC_CUSTOM_2, "p.mulhhurn">;
def P_MACS :     Pulp_ALU_rr_wb<0b1000000, 0b001, OPC_CUSTOM_2, "p.macs">;
def P_MACHHS :   Pulp_ALU_rr_wb<0b1100000, 0b001, OPC_CUSTOM_2, "p.machhs">;
def P_MACSN :    Pulp_ALU_rri_wb    <0b10, 0b001, OPC_CUSTOM_2, "p.macsn">;
def P_MACHHSN :  Pulp_ALU_rri_wb    <0b11, 0b001, OPC_CUSTOM_2, "p.machhsn">;
def P_MACSRN :   Pulp_ALU_rri_wb    <0b10, 0b101, OPC_CUSTOM_2, "p.macsrn">;
def P_MACHHSRN : Pulp_ALU_rri_wb    <0b11, 0b101, OPC_CUSTOM_2, "p.machhsrn">;
def P_MACU :     Pulp_ALU_rr_wb<0b0000000, 0b001, OPC_CUSTOM_2, "p.macu">;
def P_MACHHU :   Pulp_ALU_rr_wb<0b0100000, 0b001, OPC_CUSTOM_2, "p.machhu">;
def P_MACUN :    Pulp_ALU_rri_wb    <0b00, 0b001, OPC_CUSTOM_2, "p.macun">;
def P_MACHHUN :  Pulp_ALU_rri_wb    <0b01, 0b001, OPC_CUSTOM_2, "p.machhun">;
def P_MACURN :   Pulp_ALU_rri_wb    <0b00, 0b101, OPC_CUSTOM_2, "p.macurn">;
def P_MACHHURN : Pulp_ALU_rri_wb    <0b01, 0b101, OPC_CUSTOM_2, "p.machhurn">;

// Instructions: packed vector ALU
defm PV_ADD  : SC_SCI_H_B<0b00000, 0, simm6, "add">;
defm PV_SUB  : SC_SCI_H_B<0b00001, 0, simm6, "sub">;
defm PV_AVG  : SC_SCI_H_B<0b00010, 0, simm6, "avg">;
defm PV_AVGU : SC_SCI_H_B<0b00011, 0, uimm6, "avgu">;
defm PV_MIN  : SC_SCI_H_B<0b00100, 0, simm6, "min">;
defm PV_MINU : SC_SCI_H_B<0b00101, 0, uimm6, "minu">;
defm PV_MAX  : SC_SCI_H_B<0b00110, 0, simm6, "max">;
defm PV_MAXU : SC_SCI_H_B<0b00111, 0, uimm6, "maxu">;
defm PV_SRL  : SC_SCI_H_B<0b01000, 0, uimm6, "srl">;
defm PV_SRA  : SC_SCI_H_B<0b01001, 0, uimm6, "sra">;
defm PV_SLL  : SC_SCI_H_B<0b01010, 0, uimm6, "sll">;
defm PV_OR   : SC_SCI_H_B<0b01011, 0, simm6, "or">;
defm PV_XOR  : SC_SCI_H_B<0b01100, 0, simm6, "xor">;
defm PV_AND  : SC_SCI_H_B<0b01101, 0, simm6, "and">;

let hasSideEffects = 0, mayStore = 0, mayLoad = 0, rs2 = 0 in {
  def PV_ABS_H : RVInstR<0b0111000, 0b000, OPC_OP_V,
                         (outs GPRAV2:$rd), (ins GPRAV2:$rs1),
                         "pv.abs.h", "$rd, $rs1">, Sched<[WriteIALU, ReadIALU]>;

  def PV_ABS_B : RVInstR<0b0111000, 0b001, OPC_OP_V,
                         (outs GPRAV4:$rd), (ins GPRAV4:$rs1),
                         "pv.abs.b", "$rd, $rs1">, Sched<[WriteIALU, ReadIALU]>;
}

def PV_EXTRACT_H : Pulp_ALU_vsci<0b01111, 0, 0b110, "pv.extract.h", GPRAV2, uimm6, GPR>;
def PV_EXTRACT_B : Pulp_ALU_vsci<0b01111, 0, 0b111, "pv.extract.b", GPRAV4, uimm6, GPR>;
def PV_EXTRACTU_H : Pulp_ALU_vsci<0b10010, 0, 0b110, "pv.extractu.h", GPRAV2, uimm6, GPR>;
def PV_EXTRACTU_B : Pulp_ALU_vsci<0b10010, 0, 0b111, "pv.extractu.b", GPRAV4, uimm6, GPR>;
def PV_INSERT_H   : Pulp_ALU_vsci_wb<0b10110, 0, 0b110, "pv.insert.h", GPR, uimm6, GPRAV2>;
def PV_INSERT_B   : Pulp_ALU_vsci_wb<0b10110, 0, 0b111, "pv.insert.b", GPR, uimm6, GPRAV4>;

defm PV_DOTUP   : DOTP<0b10000, 0, uimm6, "dotup">;
defm PV_DOTUSP  : DOTP<0b10001, 0, simm6, "dotusp">;
defm PV_DOTSP   : DOTP<0b10011, 0, simm6, "dotsp">;
defm PV_SDOTUP  : SDOTP<0b10100, 0, uimm6, "sdotup">;
defm PV_SDOTUSP : SDOTP<0b10101, 0, simm6, "sdotusp">;
defm PV_SDOTSP  : SDOTP<0b10111, 0, simm6, "sdotsp">;

def PV_SHUFFLE_H       : Pulp_ALU_rr<0b1100000, 0b000, OPC_OP_V, "pv.shuffle.h", GPRAV2>;
def PV_SHUFFLE_SCI_H   : Pulp_ALU_vsci<0b11000, 0, 0b110, "pv.shuffle.sci.h", GPRAV2, uimm6>;
def PV_SHUFFLE_B       : Pulp_ALU_rr<0b1100000, 0b001, OPC_OP_V, "pv.shuffle.b", GPRAV4>;
def PV_SHUFFLEI0_SCI_B : Pulp_ALU_vsci<0b11000, 0, 0b111, "pv.shufflei0.sci.b", GPRAV4, uimm6>;
def PV_SHUFFLEI1_SCI_B : Pulp_ALU_vsci<0b11101, 0, 0b111, "pv.shufflei1.sci.b", GPRAV4, uimm6>;
def PV_SHUFFLEI2_SCI_B : Pulp_ALU_vsci<0b11110, 0, 0b111, "pv.shufflei2.sci.b", GPRAV4, uimm6>;
def PV_SHUFFLEI3_SCI_B : Pulp_ALU_vsci<0b11111, 0, 0b111, "pv.shufflei3.sci.b", GPRAV4, uimm6>;

def PV_SHUFFLE2_H : Pulp_ALU_rr_wb<0b1100100, 0b000, OPC_OP_V, "pv.shuffle2.h", GPRAV2>;
def PV_SHUFFLE2_B : Pulp_ALU_rr_wb<0b1100100, 0b001, OPC_OP_V, "pv.shuffle2.b", GPRAV4>;
def PV_PACK_H : Pulp_ALU_rr<0b1101000, 0b000, OPC_OP_V, "pv.pack.h", GPR, GPR, GPRAV2>;
def PV_PACKHI_B : Pulp_ALU_rr_wb<0b1101100, 0b001, OPC_OP_V, "pv.packhi.b", GPR, GPR, GPRAV4>;
def PV_PACKLO_B : Pulp_ALU_rr_wb<0b1110000, 0b001, OPC_OP_V, "pv.packlo.b", GPR, GPR, GPRAV4>;

let isCodeGenOnly = 1 in
def PV_PACKHI_B_nowb : Pulp_ALU_rr<0b1101100, 0b001, OPC_OP_V, "pv.packhi.b", GPR, GPR, GPRAV4>;

// Vectorial comparison operations
defm PV_CMPEQ  : SC_SCI_H_B<0b00000, 1, simm6, "cmpeq">;
defm PV_CMPNE  : SC_SCI_H_B<0b00001, 1, simm6, "cmpne">;
defm PV_CMPGT  : SC_SCI_H_B<0b00010, 1, simm6, "cmpgt">;
defm PV_CMPGE  : SC_SCI_H_B<0b00011, 1, simm6, "cmpge">;
defm PV_CMPLT  : SC_SCI_H_B<0b00100, 1, simm6, "cmplt">;
defm PV_CMPLE  : SC_SCI_H_B<0b00101, 1, simm6, "cmple">;
defm PV_CMPGTU : SC_SCI_H_B<0b00110, 1, uimm6, "cmpgtu">;
defm PV_CMPGEU : SC_SCI_H_B<0b00111, 1, uimm6, "cmpgeu">;
defm PV_CMPLTU : SC_SCI_H_B<0b01000, 1, uimm6, "cmpltu">;
defm PV_CMPLEU : SC_SCI_H_B<0b01001, 1, uimm6, "cmpleu">;

defm P_LB  : Pulp_Load<0b0000000, 0b000, "p.lb">,  Sched<[WriteLDB, ReadMemBase]>;
defm P_LBU : Pulp_Load<0b0100000, 0b100, "p.lbu">, Sched<[WriteLDB, ReadMemBase]>;
defm P_LH  : Pulp_Load<0b0001000, 0b001, "p.lh">,  Sched<[WriteLDH, ReadMemBase]>;
defm P_LHU : Pulp_Load<0b0101000, 0b101, "p.lhu">, Sched<[WriteLDH, ReadMemBase]>;
defm P_LW  : Pulp_Load<0b0010000, 0b010, "p.lw">,  Sched<[WriteLDW, ReadMemBase]>;

defm P_SB : Pulp_Store<0b00, "p.sb">, Sched<[WriteSTB, ReadStoreData, ReadMemBase]>;
defm P_SH : Pulp_Store<0b01, "p.sh">, Sched<[WriteSTH, ReadStoreData, ReadMemBase]>;
defm P_SW : Pulp_Store<0b10, "p.sw">, Sched<[WriteSTW, ReadStoreData, ReadMemBase]>;

let isCodeGenOnly = 1 in { // Helper for Patterns
  def P_INSERTR_v2 : Pulp_ALU_rr_wb<0b1000000, 0b010, OPC_OP, "p.insertr", GPR, GPR, GPRAV2>;
  def P_INSERTR_v4 : Pulp_ALU_rr_wb<0b1000000, 0b010, OPC_OP, "p.insertr", GPR, GPR, GPRAV4>;
  def PV_SHUFFLE_H_GPR : Pulp_ALU_rr<0b1100000, 0b000, OPC_OP_V, "pv.shuffle.h", GPRAV2, GPR, GPR>;
  def PV_SHUFFLE_B_GPR : Pulp_ALU_rr<0b1100000, 0b001, OPC_OP_V, "pv.shuffle.b", GPRAV4, GPR, GPR>;
}

// Pseudos used to lower vector splat operations on packed SIMD data types
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {
  def PseudoPV_ADD_SC_H_VL  : Pseudo<(outs GPRAV2:$dst), (ins GPR:$src1, GPR:$src2, AVL:$vl),[]>;
  def PseudoPV_ADD_SC_B_VL  : Pseudo<(outs GPRAV4:$dst), (ins GPR:$src1, GPR:$src2, AVL:$vl),[]>;
  def PseudoPV_ADD_SCI_H_VL : Pseudo<(outs GPRAV2:$dst), (ins GPR:$src1, simm6:$imm, AVL:$vl),[]>;
  def PseudoPV_ADD_SCI_B_VL : Pseudo<(outs GPRAV4:$dst), (ins GPR:$src1, simm6:$imm, AVL:$vl),[]>;
}

} // Predicates = [IsRV32, HasPULPExtV2], DecoderNamespace = "RV32Xpulp"

// Assembler-only aliases that the PULP/GAP9 GNU assembler accepts (binutils
// opcodes/riscv-opc.c, "Xpulpv2" entries with the base MATCH_* encodings):
// the p. spelling of the base loads and stores with an immediate offset and no
// post-increment ('!'), and p.mul. They assemble to the plain RV32I/M
// instruction, exactly as GNU as does; EmitPriority = 0 keeps the printer and
// the disassembler on the base spelling. Same shape as the upstream
// "lw $rd, (${rs1})" aliases in RISCVInstrInfo.td and the CORE-V cv.muls
// aliases in RISCVInstrInfoXCV.td. GNU as gates p.mul on Xpulpv2 alone (PULP
// cores always have the multiplier), so no M/Zmmul predicate is added.
let Predicates = [IsRV32, HasPULPExtV2], EmitPriority = 0 in {
  def : InstAlias<"p.lb $rd, ${imm12}(${rs1})",
                  (LB  GPR:$rd, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.lbu $rd, ${imm12}(${rs1})",
                  (LBU GPR:$rd, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.lh $rd, ${imm12}(${rs1})",
                  (LH  GPR:$rd, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.lhu $rd, ${imm12}(${rs1})",
                  (LHU GPR:$rd, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.lw $rd, ${imm12}(${rs1})",
                  (LW  GPR:$rd, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.sb $rs2, ${imm12}(${rs1})",
                  (SB  GPR:$rs2, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.sh $rs2, ${imm12}(${rs1})",
                  (SH  GPR:$rs2, GPR:$rs1, simm12_lo:$imm12)>;
  def : InstAlias<"p.sw $rs2, ${imm12}(${rs1})",
                  (SW  GPR:$rs2, GPR:$rs1, simm12_lo:$imm12)>;

  def : InstAlias<"p.lb $rd, (${rs1})",  (LB  GPR:$rd, GPR:$rs1, 0)>;
  def : InstAlias<"p.lbu $rd, (${rs1})", (LBU GPR:$rd, GPR:$rs1, 0)>;
  def : InstAlias<"p.lh $rd, (${rs1})",  (LH  GPR:$rd, GPR:$rs1, 0)>;
  def : InstAlias<"p.lhu $rd, (${rs1})", (LHU GPR:$rd, GPR:$rs1, 0)>;
  def : InstAlias<"p.lw $rd, (${rs1})",  (LW  GPR:$rd, GPR:$rs1, 0)>;
  def : InstAlias<"p.sb $rs2, (${rs1})", (SB  GPR:$rs2, GPR:$rs1, 0)>;
  def : InstAlias<"p.sh $rs2, (${rs1})", (SH  GPR:$rs2, GPR:$rs1, 0)>;
  def : InstAlias<"p.sw $rs2, (${rs1})", (SW  GPR:$rs2, GPR:$rs1, 0)>;

  def : InstAlias<"p.mul $rd, $rs1, $rs2",
                  (MUL GPR:$rd, GPR:$rs1, GPR:$rs2)>;
} // Predicates = [IsRV32, HasPULPExtV2], EmitPriority = 0

//===----------------------------------------------------------------------===//
// Codegen pattern templates
//===----------------------------------------------------------------------===//
def between
    : PatFrags<(ops node:$lowerBound, node:$upperBound, node:$value),
               [(smin (smax node:$value, node:$lowerBound), node:$upperBound),
                (smax (smin node:$value, node:$upperBound), node:$lowerBound)]>;


// p.clipu clamps to [0, hi] with signed compares (GVSoC lib_CLIPU: a > hi -> hi,
// a <= 0 -> 0), so the idiom is a signed clamp. umin(smax(x, 0), hi) is the same
// value because smax(x, 0) is never negative.
def clipu_idiom
    : PatFrags<(ops node:$upperBound, node:$value),
               [(smin (smax node:$value, 0), node:$upperBound),
                (smax (smin node:$value, node:$upperBound), 0),
                (umin (smax node:$value, 0), node:$upperBound)]>;

// p.clipr rD, rs1, rs2 clamps to [~rs2, rs2] (GVSoC p_clip_exec: low = -rs2 - 1,
// high = rs2, then lib_CLIP: a < low -> low, a > high -> high). That equals
// smin(smax(x, ~b), b) and smax(smin(x, b), ~b) only when b >= 0: for b < 0 the
// idioms give b (resp. ~b) for every x, while p.clipr returns ~b for x < ~b and
// b otherwise. So the idiom is matched only when the bound's sign bit is known
// to be zero; otherwise p.max/p.min are selected, as GAP9 GCC does.
def clipr_idiom
    : PatFrag<(ops node:$bound, node:$value),
              (between (not node:$bound), node:$bound, node:$value), [{
  return CurDAG->SignBitIsZero(Operands[0]);
}]> {
  let PredicateCodeUsesOperands = 1;
}

// p.clipur rD, rs1, rs2 clamps to [0, rs2] with signed compares (GVSoC
// p_clipu_exec / lib_CLIPU: a > rs2 -> rs2, a <= 0 -> 0). That equals the signed
// clamp clipu_idiom only when rs2 >= 0 (for rs2 < 0 the idiom gives rs2 for every
// x, p.clipur gives 0 for x <= rs2). Constant bounds are left to the p.clipu
// immediate pattern and to p.max/p.min, as before.
def clipur_idiom
    : PatFrag<(ops node:$bound, node:$value),
              (clipu_idiom node:$bound, node:$value), [{
  return !isa<ConstantSDNode>(Operands[0]) &&
         CurDAG->SignBitIsZero(Operands[0]);
}]> {
  let PredicateCodeUsesOperands = 1;
}

// The bounds must be sign-compared: getZExtValue() of an i32 constant has the
// upper 32 bits clear, so ~ of it never equals the other bound.
def clip : PatFrag<(ops node:$lowerBound, node:$upperBound, node:$value),
                   (between node:$lowerBound, node:$upperBound, node:$value), [{

  if (auto bound1 = dyn_cast<ConstantSDNode>(N->getOperand(0)->getOperand(1)))
    if (auto bound2 = dyn_cast<ConstantSDNode>(N->getOperand(1)))
      return (bound1->getSExtValue() == ~bound2->getSExtValue());
  return false;
}]>;

def shiftRound : PatFrag<(ops node:$value, node:$shiftAmount),
                         (sra (add node:$value, powerOf2),
                              node:$shiftAmount), [{
  if (auto powerOf2 = dyn_cast<ConstantSDNode>(N->getOperand(0)->getOperand(1)))
    return (powerOf2->getZExtValue() << 1)
           == (1U << N->getConstantOperandVal(1));
  return false;
}]>;

def ushiftRound : PatFrag<(ops node:$value, node:$shiftAmount),
                          (srl (add node:$value, powerOf2),
                               node:$shiftAmount), [{
  if (auto powerOf2 = dyn_cast<ConstantSDNode>(N->getOperand(0)->getOperand(1)))
    return (powerOf2->getZExtValue() << 1)
           == (1U << N->getConstantOperandVal(1));
  return false;
}]>;

def roundBit : PatFrag<(ops node:$shiftAmount),
                       (srl (shl 1, node:$shiftAmount), (i32 1))>;

def extract : PatFrag<(ops node:$value, node:$leftShift, node:$rightShift),
                      (sra (shl node:$value, node:$leftShift),
                           node:$rightShift), [{
  return N->getOperand(0)->getConstantOperandVal(1)
         <= N->getConstantOperandVal(1);
}]>;

def insert : PatFrag<(ops node:$dest, node:$value, node:$mask, node:$shift),
                     (or (and node:$dest, shiftedFlippedMask),
                         (and (shl node:$value, node:$shift), node:$mask)), [{
  SDValue maskedDest = N->getOperand(0);
  SDValue maskedVal = N->getOperand(1);

  if(maskedDest->getOperand(0)->getOpcode() == ISD::SHL){
    maskedDest = N->getOperand(1);
    maskedVal = N->getOperand(0);
  }

  auto destMask = static_cast<uint32_t>(maskedDest->getConstantOperandVal(1));
  auto mask     = static_cast<uint32_t>(maskedVal->getConstantOperandVal(1));
  auto shift    = static_cast<uint32_t>(maskedVal->getOperand(0)->getConstantOperandVal(1));
  auto ldzero   = static_cast<uint32_t>(countr_zero(mask));
  return (mask == ~destMask) && (ldzero == shift);
}]>;

def maskFromRegs : PatFrag<(ops node:$widthMinus1, node:$shift),
                           (shl (add (shl 2, node:$widthMinus1), -1),
                                node:$shift)>;

def shiftedFlippedMask_shiftImmediate : PatFrag<(ops node:$widthMinus1, node:$mask),
                                  (or (shl flippedMask, node:$widthMinus1),
                                           node:$mask), [{
  uint32_t flippedMask = (uint32_t) N->getOperand(0)->getConstantOperandVal(0);
  uint32_t mask = (uint32_t) N->getConstantOperandVal(1);
  return countr_zero<uint32_t>(flippedMask) == (countr_one<uint32_t>(mask) + 1);
}]>;

def shiftedMask_shiftImmediate : PatFrag<(ops node:$widthMinus1, node:$flippedMask),
                                         (add (shl imm, node:$widthMinus1),
                                              node:$flippedMask), [{
  uint32_t shiftedBit = (uint32_t) N->getOperand(0)->getConstantOperandVal(0);
  uint32_t flippedMask = (uint32_t) N->getConstantOperandVal(1);
  return (2U << countr_zero<uint32_t>(flippedMask)) == shiftedBit;
}]>;

// Pattern templates for multiply operations
def muls : PatFrag<(ops node:$rs1, node:$rs2),
                   (mul (sext_inreg node:$rs1, i16),
                        (sext_inreg node:$rs2, i16))>;
def mulhhs : PatFrag<(ops node:$rs1, node:$rs2),
                     (mul (sra node:$rs1, (i32 16)),
                          (sra node:$rs2, (i32 16)))>;
def mulu : PatFrag<(ops node:$rs1, node:$rs2),
                   (mul (and node:$rs1, 65535),
                        (and node:$rs2, 65535))>;
def mulhhu : PatFrag<(ops node:$rs1, node:$rs2),
                     (mul (srl node:$rs1, (i32 16)),
                          (srl node:$rs2, (i32 16)))>;

def macs : PatFrag<(ops node:$rd, node:$rs1, node:$rs2),
                   (add node:$rd, (muls node:$rs1, node:$rs2))>;
def machhs : PatFrag<(ops node:$rd, node:$rs1, node:$rs2),
                     (add node:$rd, (mulhhs node:$rs1, node:$rs2))>;
def macu : PatFrag<(ops node:$rd, node:$rs1, node:$rs2),
                   (add node:$rd, (mulu node:$rs1, node:$rs2))>;
def machhu : PatFrag<(ops node:$rd, node:$rs1, node:$rs2),
                     (add node:$rd, (mulhhu node:$rs1, node:$rs2))>;

class vec_avg<ValueType vectype, SDNode shiftOp>
    : PatFrag<(ops node:$rs1, node:$rs2),
              (shiftOp (add node:$rs1, node:$rs2),
                       (vectype (splat_vector (i32 1))))>;


def sbextract : PatFrag<(ops node:$vector, node:$index),
                        (i32 (sext_inreg (vector_extract (v4i8 node:$vector), node:$index), i8))>;
def ubextract : PatFrag<(ops node:$vector, node:$index),
                        (and (vector_extract (v4i8 node:$vector), node:$index), (i32 255))>;
def shextract : PatFrag<(ops node:$vector, node:$index),
                        (i32 (sext_inreg (vector_extract (v2i16 node:$vector), node:$index), i16))>;
def uhextract : PatFrag<(ops node:$vector, node:$index),
                        (and (vector_extract (v2i16 node:$vector), node:$index), (i32 65535))>;

class dotp_h<PatFrag extractOp1, PatFrag extractOp2>
    : PatFrag<(ops node:$rs1, node:$rs2),
              (add (mul (extractOp1 node:$rs1, (i32 0)), (extractOp2 node:$rs2, (i32 0))),
                   (mul (extractOp1 node:$rs1, (i32 1)), (extractOp2 node:$rs2, (i32 1))))>;

def dotup_h  : dotp_h<uhextract, uhextract>;
def dotusp_h : dotp_h<uhextract, shextract>;
def dotsp_h  : dotp_h<shextract, shextract>;

class dotp_sc_h<PatFrag extractOp>
    : PatFrag<(ops node:$rs1, node:$sc),
              (mul (add (extractOp node:$rs1, (i32 0)), (extractOp node:$rs1, (i32 1))), node:$sc)>;

def dotup_sc_h : dotp_sc_h<uhextract>;
def dotsp_sc_h : dotp_sc_h<shextract>;

// Tablegen only permutes 3 operands, so we have to permute the 4th operand manually
def sum4 : PatFrags<(ops node:$a, node:$b, node:$c, node:$d),
                    [(add (add (add node:$a, node:$b), node:$c), node:$d),
                     (add (add (add node:$a, node:$b), node:$d), node:$c),
                     (add (add (add node:$a, node:$d), node:$c), node:$b),
                     (add (add (add node:$d, node:$b), node:$c), node:$a),
                     (add (add node:$a, node:$b), (add node:$c, node:$d))]>;

class dotp_b<PatFrag extractOp1, PatFrag extractOp2>
    : PatFrag<(ops node:$rs1, node:$rs2),
              (sum4 (mul (extractOp1 node:$rs1, (i32 0)), (extractOp2 node:$rs2, (i32 0))),
                    (mul (extractOp1 node:$rs1, (i32 1)), (extractOp2 node:$rs2, (i32 1))),
                    (mul (extractOp1 node:$rs1, (i32 2)), (extractOp2 node:$rs2, (i32 2))),
                    (mul (extractOp1 node:$rs1, (i32 3)), (extractOp2 node:$rs2, (i32 3))))>;

def dotup_b  : dotp_b<ubextract, ubextract>;
def dotusp_b : dotp_b<ubextract, sbextract>;
def dotsp_b  : dotp_b<sbextract, sbextract>;

class dotp_sc_b<PatFrag extractOp>
    : PatFrag<(ops node:$rs1, node:$sc),
              (mul (sum4 (extractOp node:$rs1, (i32 0)),
                         (extractOp node:$rs1, (i32 1)),
                         (extractOp node:$rs1, (i32 2)),
                         (extractOp node:$rs1, (i32 3))), node:$sc)>;

def dotup_sc_b : dotp_sc_b<ubextract>;
def dotsp_sc_b : dotp_sc_b<sbextract>;

//===----------------------------------------------------------------------===//
// Pseudo-instructions and codegen patterns
//===----------------------------------------------------------------------===//

let Predicates = [IsRV32, HasPULPExtV2] in {

multiclass int_mul_mac_N_RN<string intrin, string instr> {
  // mul<op>N: mul op with normalization factor as immediate
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_mul" # intrin # "N")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift),
            (!cast<RVInst>("P_MUL" # instr # "N")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
  // mul<op>RN: mul op with normalization and rounding factors as immediates
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_mul" # intrin # "RN")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift, timm),
            (!cast<RVInst>("P_MUL" # instr # "RN")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
  // mac<op>N: mac op with normalization factor as immediate
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_mac" # intrin # "N")
              (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd), tuimm5:$shift),
            (!cast<RVInst>("P_MAC" # instr # "N")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
  // mac<op>RN: mac op with normalization and rounding factors as immediates
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_mac" # intrin # "RN")
              (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd), tuimm5:$shift, timm),
            (!cast<RVInst>("P_MAC" # instr # "RN")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
}

// Patterns for bit manipulation operations

// extract
// widthMinus1 and shift immediates
def : Pat<(extract:$extract (i32 GPR:$rs1), uimm5, uimm5:$shiftRight),
          (P_EXTRACT (i32 GPR:$rs1), (31minus imm:$shiftRight), (extractOffset $extract))>;

// shift = 0
def : Pat<(sra (shl (i32 GPR:$rs1), (sub 31, (i32 GPR:$widthMinus1))),
               (sub 31, (i32 GPR:$widthMinus1))),
          (P_EXTRACTR (i32 GPR:$rs1), (SLLI (i32 GPR:$widthMinus1), 5))>;

// shift immediate
def : Pat<(sra (shl (i32 GPR:$rs1), (sub uimm5:$_31MinusShift, (i32 GPR:$widthMinus1))),
               (sub 31, (i32 GPR:$widthMinus1))),
          (P_EXTRACTR (i32 GPR:$rs1), (P_INSERT (ADDI (XLenVT X0), (31minus uimm5:$_31MinusShift)), (i32 GPR:$widthMinus1), 4, 5))>;

// widthMinus1 immediate
def : Pat<(sra (shl (i32 GPR:$rs1), (sub uimm5:$_32MinusWidth, (i32 GPR:$shift))),
               uimm5:$_32MinusWidth),
          (P_EXTRACTR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (ADDI (XLenVT X0), (31minus uimm5:$_32MinusWidth)), 4, 5))>;

// widthMinus1 = 0
def : Pat<(sra (shl (i32 GPR:$rs1), (sub 31, (i32 GPR:$shift))), (i32 31)),
          (P_EXTRACTR (i32 GPR:$rs1), (ANDI (i32 GPR:$shift), 31))>;

// no immediates
def : Pat<(sra (shl (i32 GPR:$rs1), (sub (sub 31, (i32 GPR:$widthMinus1)), (i32 GPR:$shift))),
               (sub 31, (i32 GPR:$widthMinus1))),
          (P_EXTRACTR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (i32 GPR:$widthMinus1), 4, 5))>;

// extractu
// widthMinus1 and shift immediates
def : Pat<(and (srl (i32 GPR:$rs1), uimm5:$shift), mask:$mask),
          (P_EXTRACTU (i32 GPR:$rs1), (maskWidthMinus1 mask:$mask), uimm5:$shift)>;

// shift = 0
def : Pat<(and (i32 GPR:$rs1), (add (shl 2, (i32 GPR:$widthMinus1)), -1)),
          (P_EXTRACTUR (i32 GPR:$rs1), (SLLI (i32 GPR:$widthMinus1), 5))>;

// no immediates
def : Pat<(and (srl (i32 GPR:$rs1), (i32 GPR:$shift)), (add (shl 2, (i32 GPR:$widthMinus1)), -1)),
          (P_EXTRACTUR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (i32 GPR:$widthMinus1), 4, 5))>;

// insert
// widthMinus1 and shift immediates
def : Pat<(insert (i32 GPR:$rd), (i32 GPR:$rs1), shiftedMask:$mask, uimm5:$shift),
          (P_INSERT (i32 GPR:$rd), (i32 GPR:$rs1), (maskWidthMinus1 imm:$mask), uimm5:$shift)>;

// widthMinus1 immediate
def : Pat<(or (and (i32 GPR:$rd), (not (shl mask:$mask, (i32 GPR:$shift)))),
              (shl (and (i32 GPR:$rs1), mask:$mask), (i32 GPR:$shift))),
          (P_INSERTR (i32 GPR:$rd), (i32 GPR:$rs1),
                     (P_INSERT (i32 GPR:$shift),
                               (ADDI (XLenVT X0), (maskWidthMinus1 mask:$mask)), 4, 5))>;

// widthMinus1 = 0
def : Pat<(or (and (i32 GPR:$rd), (not (shl 1, (i32 GPR:$shift)))),
              (shl (and (i32 GPR:$rs1), 1), (i32 GPR:$shift))),
          (P_INSERTR (i32 GPR:$rd), (i32 GPR:$rs1), (ANDI (i32 GPR:$shift), 31))>;

// shift = 0
def : Pat<(or (and (i32 GPR:$rs1), (add (shl 2, (i32 GPR:$widthMinus1)), -1)),
              (and (i32 GPR:$rd), (sub 0, (shl 2, (i32 GPR:$widthMinus1))))),
          (P_INSERTR (i32 GPR:$rd), (i32 GPR:$rs1), (SLLI (i32 GPR:$widthMinus1), 5))>;

// no immediates
def : Pat<(or (and (i32 GPR:$dest), (not (maskFromRegs (i32 GPR:$widthMinus1), (i32 GPR:$shift)))),
              (shl (and (add (shl 2, (i32 GPR:$widthMinus1)), -1), (i32 GPR:$rs1)), (i32 GPR:$shift))),
          (P_INSERTR (i32 GPR:$dest), (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (i32 GPR:$widthMinus1), 4, 5))>;

// bclr
// widthMinus1 and shift immediates
def : Pat<(and (i32 GPR:$rs1), shiftedFlippedMask_imm:$mask),
          (P_BCLR (i32 GPR:$rs1), (flippedMaskWidthMinus1 imm:$mask), (trailing1s imm:$mask))>;

// widthMinus1 immediate
def : Pat<(and (i32 GPR:$rs1), (not (shl mask:$mask, (i32 GPR:$shift)))),
          (P_BCLRR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (ADDI (XLenVT X0), (maskWidthMinus1 mask:$mask)), 4, 5))>;

// widthMinus1 = 0
def : Pat<(and (i32 GPR:$rs1), (not (shl 1, (i32 GPR:$shift)))),
          (P_BCLRR (i32 GPR:$rs1), (ANDI (i32 GPR:$shift), 31))>;

// shift immediate
def : Pat<(and (i32 GPR:$rs1), (shiftedFlippedMask_shiftImmediate (i32 GPR:$widthMinus1), mask:$mask)),
          (P_BCLRR (i32 GPR:$rs1), (P_INSERT (ADDI (XLenVT X0), (trailing1s mask:$mask)),
                                       (i32 GPR:$widthMinus1), 4, 5))>;

// shift = 0
def : Pat<(and (i32 GPR:$rs1), (shl -2, (i32 GPR:$widthMinus1))),
          (P_BCLRR (i32 GPR:$rs1), (SLLI (i32 GPR:$widthMinus1), 5))>;

// no immediates
def : Pat<(and (not (maskFromRegs (i32 GPR:$widthMinus1), (i32 GPR:$shift))), (i32 GPR:$rs1)),
          (P_BCLRR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (i32 GPR:$widthMinus1), 4, 5))>;

// bset
// widthMinus1 and shift immediates
def : Pat<(or (i32 GPR:$rs1), shiftedMask_imm:$mask),
          (P_BSET (i32 GPR:$rs1), (maskWidthMinus1 imm:$mask), (trailing0s imm:$mask))>;

// widthMinus1 immediate
def : Pat<(or (i32 GPR:$rs1), (shl mask:$mask, (i32 GPR:$shift))),
          (P_BSETR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (ADDI (XLenVT X0), (maskWidthMinus1 mask:$mask)), 4, 5))>;

// widthMinus1 = 0
def : Pat<(or (i32 GPR:$rs1), (shl 1, (i32 GPR:$shift))),
          (P_BSETR (i32 GPR:$rs1), (ANDI (i32 GPR:$shift), 31))>;

// shift immediate
def : Pat<(or (i32 GPR:$rs1), (shiftedMask_shiftImmediate (i32 GPR:$widthMinus1), flippedMask:$flippedMask)),
          (P_BSETR (i32 GPR:$rs1), (P_INSERT (ADDI (XLenVT X0), (trailing0s flippedMask:$flippedMask)),
                                       (i32 GPR:$widthMinus1), 4, 5))>;

// shift = 0
def : Pat<(or (i32 GPR:$rs1), (add (shl 2, (i32 GPR:$widthMinus1)), -1)),
          (P_BSETR (i32 GPR:$rs1), (SLLI (i32 GPR:$widthMinus1), 5))>;

// no immediates
def : Pat<(or (maskFromRegs (i32 GPR:$widthMinus1), (i32 GPR:$shift)), (i32 GPR:$rs1)),
          (P_BSETR (i32 GPR:$rs1), (P_INSERT (i32 GPR:$shift), (i32 GPR:$widthMinus1), 4, 5))>;

// count the number of trailing 0's
def : Pat<(i32 (cttz (i32 GPR:$rs1))), (P_FF1 (i32 GPR:$rs1))>;

//  count the number of leading 0's
def : Pat<(i32 (ctlz_zero_poison (i32 GPR:$rs1))), (XORI (P_FL1 (i32 GPR:$rs1)), 31)>;

// count the number of leading 1's
def : Pat<(xor (i32 (ctlz_zero_poison (i32 GPR:$rs1))), 31), (P_FL1 (i32 GPR:$rs1))>;

// count the number of leading bits (0's or 1's)
def : Pat<(i32 (ctlz_zero_poison (xor (i32 GPR:$rs1), (sra (i32 GPR:$rs1), (i32 31))))), (P_CLB (i32 GPR:$rs1))>;

// count the number of 1's
def : Pat<(i32 (ctpop (i32 GPR:$rs1))), (P_CNT (i32 GPR:$rs1))>;

// rotate right
def : PatGprGpr<rotr, P_ROR>;

// Patterns for general ALU operations

def : Pat<(abs (i32 GPR:$rs1)), (P_ABS (i32 GPR:$rs1))>;
def : PatGprGpr<setle, P_SLET>;
def : PatGprGpr<setule, P_SLETU>;
def : PatGprGpr<smin, P_MIN>;
def : PatGprGpr<umin, P_MINU>;
def : PatGprGpr<smax, P_MAX>;
def : PatGprGpr<umax, P_MAXU>;

def : Pat<(sext_inreg (i32 GPR:$rs1), i16), (P_EXTHS (i32 GPR:$rs1))>;
def : Pat<(sext_inreg (i32 GPR:$rs1), i8 ), (P_EXTBS (i32 GPR:$rs1))>;
def : Pat<(and (i32 GPR:$rs1), 0xffff), (P_EXTHZ (i32 GPR:$rs1))>;
def : Pat<(and (i32 GPR:$rs1), 0xff  ), (P_EXTBZ (i32 GPR:$rs1))>;

def : Pat<(clip negativePowerOf2_imm, powerOf2Minus1_imm_pulp:$upperBound, (i32 GPR:$rs1)),
          (P_CLIP (i32 GPR:$rs1), (trailing1sPlus1_pulp imm:$upperBound))>;
def : Pat<(clipr_idiom (i32 GPR:$rs2), (i32 GPR:$rs1)),
          (P_CLIPR (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(clipu_idiom powerOf2Minus1_imm_pulp:$upperBound, (i32 GPR:$rs1)),
          (P_CLIPU (i32 GPR:$rs1), (trailing1sPlus1_pulp imm:$upperBound))>;
def : Pat<(clipur_idiom (i32 GPR:$rs2), (i32 GPR:$rs1)),
          (P_CLIPUR (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(sra (add (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_ADDN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(srl (add (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_ADDUN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (add (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_ADDRN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (add (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_ADDURN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

def : Pat<(sra (sub (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_SUBN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(srl (sub (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_SUBUN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (sub (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_SUBRN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (sub (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_SUBURN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

def : Pat<(sra (add (i32 GPR:$rd), (i32 GPR:$rs1)), (i32 GPR:$rs2)),
          (P_ADDNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (add (i32 GPR:$rd), (i32 GPR:$rs1)), (i32 GPR:$rs2)),
          (P_ADDUNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(sra (add (add (i32 GPR:$rd), (i32 GPR:$rs1)), (roundBit (i32 GPR:$rs2))), (i32 GPR:$rs2)),
          (P_ADDRNR  (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (add (add (i32 GPR:$rd), (i32 GPR:$rs1)), (roundBit (i32 GPR:$rs2))), (i32 GPR:$rs2)),
          (P_ADDURNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(sra (sub (i32 GPR:$rd), (i32 GPR:$rs1)), (i32 GPR:$rs2)),
          (P_SUBNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (sub (i32 GPR:$rd), (i32 GPR:$rs1)), (i32 GPR:$rs2)),
          (P_SUBUNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(sra (add (sub (i32 GPR:$rd), (i32 GPR:$rs1)), (roundBit (i32 GPR:$rs2))), (i32 GPR:$rs2)),
          (P_SUBRNR  (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (add (sub (i32 GPR:$rd), (i32 GPR:$rs1)), (roundBit (i32 GPR:$rs2))), (i32 GPR:$rs2)),
          (P_SUBURNR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

// Patterns for immediate branching Operations
// RISC-V lowers brcond to riscv_brcc before selection, so match that node (as
// CORE-V does for cv.beqimm/cv.bneimm in RISCVInstrInfoXCV.td). No
// AddedComplexity: comparisons with 0 keep BccPat's beqz/bnez (compressible
// c.beqz/c.bnez), like GAP9 GCC.
def : Pat<(riscv_brcc (i32 GPR:$rs1), simm5:$imm5, SETEQ, bb:$imm12),
          (P_BEQIMM (i32 GPR:$rs1), simm5:$imm5, bare_simm13_lsb0_bb:$imm12)>;
def : Pat<(riscv_brcc (i32 GPR:$rs1), simm5:$imm5, SETNE, bb:$imm12),
          (P_BNEIMM (i32 GPR:$rs1), simm5:$imm5, bare_simm13_lsb0_bb:$imm12)>;

def : Pat<(add (i32 GPR:$rd), (mul (i32 GPR:$rs1), (i32 GPR:$rs2))),
          (P_MAC (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(sub (i32 GPR:$rd), (mul (i32 GPR:$rs1), (i32 GPR:$rs2))),
          (P_MSU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(muls (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MULS (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(mulhhs (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MULHHS (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(sra (muls (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULSN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(sra (mulhhs (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULHHSN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (muls (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULSRN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (mulhhs (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULHHSRN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

def : Pat<(mulu (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MULU (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(mulhhu (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MULHHU (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (mulu (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULUN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(srl (mulhhu (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULHHUN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (mulu (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULURN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (mulhhu (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MULHHURN (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

def : Pat<(macs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MACS (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(machhs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MACHHS (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(sra (macs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACSN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(sra (machhs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACHHSN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (macs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACSRN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(shiftRound (machhs (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACHHSRN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

def : Pat<(macu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MACU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(machhu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_MACHHU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(srl (macu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACUN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(srl (machhu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACHHUN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (macu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACURN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;
def : Pat<(ushiftRound (machhu (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)), uimm5:$Is3),
          (P_MACHHURN (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2), uimm5:$Is3)>;

// Patterns for vectorial ALU operations
class PatV2V2<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV2:$rs1, GPRAV2:$rs2), (Inst GPRAV2:$rs1, GPRAV2:$rs2)>;

class PatV4V4<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV4:$rs1, GPRAV4:$rs2), (Inst GPRAV4:$rs1, GPRAV4:$rs2)>;

class PatV2GPR<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV2:$rs1, (v2i16 (splat_vector (i32 GPR:$rs2)))), (Inst GPRAV2:$rs1, (i32 GPR:$rs2))>;

class PatV4GPR<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV4:$rs1, (v4i8 (splat_vector (i32 GPR:$rs2)))), (Inst GPRAV4:$rs1, (i32 GPR:$rs2))>;

class PatV2Simm6<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV2:$rs1, (v2i16 (splat_vector simm6:$imm))), (Inst GPRAV2:$rs1, simm6:$imm)>;

class PatV4Simm6<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV4:$rs1, (v4i8 (splat_vector simm6:$imm))), (Inst GPRAV4:$rs1, simm6:$imm)>;

class PatV2Uimm6<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV2:$rs1, (v2i16 (splat_vector uimm6:$imm))), (Inst GPRAV2:$rs1, uimm6:$imm)>;

class PatV4Uimm6<SDPatternOperator OpNode, RVInst Inst>
    : Pat<(OpNode GPRAV4:$rs1, (v4i8 (splat_vector uimm6:$imm))), (Inst GPRAV4:$rs1, uimm6:$imm)>;

multiclass GeneralSVectorPattern<SDPatternOperator OpNode, string Inst> {
  def : PatV2V2   <OpNode, !cast<RVInst>("PV_" # Inst # "_H")>;
  def : PatV2GPR  <OpNode, !cast<RVInst>("PV_" # Inst # "_SC_H")>;
  def : PatV2Simm6<OpNode, !cast<RVInst>("PV_" # Inst # "_SCI_H")>;
  def : PatV4V4   <OpNode, !cast<RVInst>("PV_" # Inst # "_B")>;
  def : PatV4GPR  <OpNode, !cast<RVInst>("PV_" # Inst # "_SC_B")>;
  def : PatV4Simm6<OpNode, !cast<RVInst>("PV_" # Inst # "_SCI_B")>;
}

multiclass GeneralUVectorPattern<SDPatternOperator OpNode, string Inst> {
  def : PatV2V2   <OpNode, !cast<RVInst>("PV_" # Inst # "_H")>;
  def : PatV2GPR  <OpNode, !cast<RVInst>("PV_" # Inst # "_SC_H")>;
  def : PatV2Uimm6<OpNode, !cast<RVInst>("PV_" # Inst # "_SCI_H")>;
  def : PatV4V4   <OpNode, !cast<RVInst>("PV_" # Inst # "_B")>;
  def : PatV4GPR  <OpNode, !cast<RVInst>("PV_" # Inst # "_SC_B")>;
  def : PatV4Uimm6<OpNode, !cast<RVInst>("PV_" # Inst # "_SCI_B")>;
}

defm : GeneralSVectorPattern<add, "ADD">;
defm : GeneralSVectorPattern<sub, "SUB">;
defm : GeneralSVectorPattern<smin, "MIN">;
defm : GeneralUVectorPattern<umin, "MINU">;
defm : GeneralSVectorPattern<smax, "MAX">;
defm : GeneralUVectorPattern<umax, "MAXU">;
defm : GeneralUVectorPattern<srl, "SRL">;
defm : GeneralUVectorPattern<sra, "SRA">;
defm : GeneralUVectorPattern<shl, "SLL">;
defm : GeneralSVectorPattern<or, "OR">;
defm : GeneralSVectorPattern<xor, "XOR">;
defm : GeneralSVectorPattern<and, "AND">;

def : PatV2V2<vec_avg<v2i16, sra>, PV_AVG_H>;
def : PatV2GPR<vec_avg<v2i16, sra>, PV_AVG_SC_H>;
def : PatV2Simm6<vec_avg<v2i16, sra>, PV_AVG_SCI_H>;
def : PatV4V4<vec_avg<v4i8, sra>, PV_AVG_B>;
def : PatV4GPR<vec_avg<v4i8, sra>, PV_AVG_SC_B>;
def : PatV4Simm6<vec_avg<v4i8, sra>, PV_AVG_SCI_B>;

def : PatV2V2<vec_avg<v2i16, srl>, PV_AVGU_H>;
def : PatV2GPR<vec_avg<v2i16, srl>, PV_AVGU_SC_H>;
def : PatV2Simm6<vec_avg<v2i16, srl>, PV_AVGU_SCI_H>;
def : PatV4V4<vec_avg<v4i8, srl>, PV_AVGU_B>;
def : PatV4GPR<vec_avg<v4i8, srl>, PV_AVGU_SC_B>;
def : PatV4Simm6<vec_avg<v4i8, srl>, PV_AVGU_SCI_B>;

def : Pat<(abs GPRAV2:$rs1), (PV_ABS_H GPRAV2:$rs1)>;
def : Pat<(abs GPRAV4:$rs1), (PV_ABS_B GPRAV4:$rs1)>;

def : Pat<(i32 (vector_extract (v2i16 GPRAV2:$rs1), uimm6:$index)),
          (PV_EXTRACT_H GPRAV2:$rs1, uimm6:$index)>;
def : Pat<(i32 (vector_extract (v4i8 GPRAV4:$rs1), uimm6:$index)),
          (PV_EXTRACT_B GPRAV4:$rs1, uimm6:$index)>;
def : Pat<(i32 (sext_inreg (vector_extract GPRAV2:$rs1, uimm6:$index), i16)),
          (PV_EXTRACT_H GPRAV2:$rs1, uimm6:$index)>;
def : Pat<(i32 (sext_inreg (vector_extract GPRAV4:$rs1, uimm6:$index), i8)),
          (PV_EXTRACT_B GPRAV4:$rs1, uimm6:$index)>;
// A lane masked with 0xffff/0xff is a zero-extended lane: pv.extractu, not the
// sign-extending pv.extract (backlog B112).
def : Pat<(i32 (and (vector_extract (v2i16 GPRAV2:$rs1), uimm6:$index), 65535)),
          (PV_EXTRACTU_H GPRAV2:$rs1, uimm6:$index)>;
def : Pat<(i32 (and (vector_extract (v4i8 GPRAV4:$rs1), uimm6:$index), 255)),
          (PV_EXTRACTU_B GPRAV4:$rs1, uimm6:$index)>;
def : Pat<(vector_insert GPRAV2:$rd, (i32 GPR:$rs1), uimm6:$index),
          (PV_INSERT_H GPRAV2:$rd, (i32 GPR:$rs1), uimm6:$index)>;
def : Pat<(vector_insert GPRAV4:$rd, (i32 GPR:$rs1), uimm6:$index),
          (PV_INSERT_B GPRAV4:$rd, (i32 GPR:$rs1), uimm6:$index)>;

// insert/extract without immediate index
def : Pat<(vector_insert GPRAV2:$rd, (i32 GPR:$rs1), (i32 GPR:$index)),
          (P_INSERTR_v2 GPRAV2:$rd, (i32 GPR:$rs1),
                     (P_INSERT (ADDI (XLenVT X0), 0b111100000), (i32 GPR:$index), 0, 4))>;
def : Pat<(vector_insert GPRAV4:$rd, (i32 GPR:$rs1), (i32 GPR:$index)),
          (P_INSERTR_v4 GPRAV4:$rd, (i32 GPR:$rs1),
                     (P_INSERT (ADDI (XLenVT X0), 0b11100000), (i32 GPR:$index), 1, 3))>;

def : Pat<(i32 (vector_extract GPRAV2:$rs1, (i32 GPR:$rs2))),
          (PV_SHUFFLE_H_GPR GPRAV2:$rs1, (i32 GPR:$rs2))>;
def : Pat<(i32 (vector_extract GPRAV4:$rs1, (i32 GPR:$rs2))),
          (PV_SHUFFLE_B_GPR GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : PatV2V2<dotup_h, PV_DOTUP_H>;

def : Pat<(dotup_sc_h GPRAV2:$rs1, (and (i32 GPR:$rs2), 65535)),
          (PV_DOTUP_SC_H GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotup_sc_h GPRAV2:$rs1, uimm6:$sci),
          (PV_DOTUP_SCI_H GPRAV2:$rs1, uimm6:$sci)>;

def : PatV4V4<dotup_b, PV_DOTUP_B>;

def : Pat<(dotup_sc_b GPRAV4:$rs1, (and (i32 GPR:$rs2), 255)),
          (PV_DOTUP_SC_B GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotup_sc_b GPRAV4:$rs1, uimm6:$sci),
          (PV_DOTUP_SCI_B GPRAV4:$rs1, uimm6:$sci)>;


def : PatV2V2<dotusp_h , PV_DOTUSP_H>;

def : Pat<(dotup_sc_h GPRAV2:$rs1, (sext_inreg (i32 GPR:$rs2), i16)),
          (PV_DOTUSP_SC_H GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotup_sc_h GPRAV2:$rs1, simm6:$sci),
          (PV_DOTUSP_SCI_H GPRAV2:$rs1, simm6:$sci)>;

def : PatV4V4<dotusp_b, PV_DOTUSP_B>;

def : Pat<(dotup_sc_b GPRAV4:$rs1, (sext_inreg (i32 GPR:$rs2), i8)),
          (PV_DOTUSP_SC_B GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotup_sc_b GPRAV4:$rs1, simm6:$sci),
          (PV_DOTUSP_SCI_B GPRAV4:$rs1, simm6:$sci)>;


def : PatV2V2<dotsp_h , PV_DOTSP_H>;

// The dot products formed by combineGPRSIMDDotp (riscv_dotsp...),
// accumulated when added to an i32
multiclass PatPulpDotp<SDPatternOperator Op, string inst> {
  def : PatV2V2<Op, !cast<RVInst>("PV_" # inst # "_H")>;
  def : PatV4V4<Op, !cast<RVInst>("PV_" # inst # "_B")>;
  def : Pat<(add (i32 GPR:$rd), (Op GPRAV2:$rs1, GPRAV2:$rs2)),
            (!cast<RVInst>("PV_S" # inst # "_H") (i32 GPR:$rd), GPRAV2:$rs1,
                                                 GPRAV2:$rs2)>;
  def : Pat<(add (i32 GPR:$rd), (Op GPRAV4:$rs1, GPRAV4:$rs2)),
            (!cast<RVInst>("PV_S" # inst # "_B") (i32 GPR:$rd), GPRAV4:$rs1,
                                                 GPRAV4:$rs2)>;
}
defm : PatPulpDotp<riscv_dotsp,  "DOTSP">;
defm : PatPulpDotp<riscv_dotup,  "DOTUP">;
defm : PatPulpDotp<riscv_dotusp, "DOTUSP">;

def : Pat<(dotsp_sc_h GPRAV2:$rs1, (sext_inreg (i32 GPR:$rs2), i16)),
          (PV_DOTSP_SC_H GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotsp_sc_h GPRAV2:$rs1, simm6:$sci),
          (PV_DOTSP_SCI_H GPRAV2:$rs1, simm6:$sci)>;

def : PatV4V4<dotsp_b, PV_DOTSP_B>;

def : Pat<(dotsp_sc_b GPRAV4:$rs1, (sext_inreg (i32 GPR:$rs2), i8)),
          (PV_DOTSP_SC_B GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(dotsp_sc_b GPRAV4:$rs1, simm6:$sci),
          (PV_DOTSP_SCI_B GPRAV4:$rs1, simm6:$sci)>;

// vector.reduce.add on a packed register (VECREDUCE_ADD is Legal for v2i16 and
// v4i8 in RISCVISelLowering.cpp). A dot product with a splat of 1 sums the
// sign-extended lanes in 32 bits; its low 16 (8) bits are the wrapped lane
// sum, and VECREDUCE_ADD leaves the bits above the element width unspecified
// (20/F054, B157 C1).
def : Pat<(i32 (vecreduce_add (v2i16 GPRAV2:$rs1))),
          (PV_DOTSP_SCI_H GPRAV2:$rs1, 1)>;
def : Pat<(i32 (vecreduce_add (v4i8 GPRAV4:$rs1))),
          (PV_DOTSP_SCI_B GPRAV4:$rs1, 1)>;

def : Pat<(add (i32 GPR:$rd), (dotup_h GPRAV2:$rs1, GPRAV2:$rs2)),
          (PV_SDOTUP_H (i32 GPR:$rd), GPRAV2:$rs1, GPRAV2:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_h GPRAV2:$rs1, (and (i32 GPR:$rs2), 65535))),
          (PV_SDOTUP_SC_H (i32 GPR:$rd), GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_h GPRAV2:$rs1, uimm6:$sci)),
          (PV_SDOTUP_SCI_H (i32 GPR:$rd), GPRAV2:$rs1, uimm6:$sci)>;

def : Pat<(add (i32 GPR:$rd), (dotup_b GPRAV4:$rs1, GPRAV4:$rs2)),
          (PV_SDOTUP_B (i32 GPR:$rd), GPRAV4:$rs1, GPRAV4:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_b GPRAV4:$rs1, (and (i32 GPR:$rs2), 255))),
          (PV_SDOTUP_SC_B (i32 GPR:$rd), GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_b GPRAV4:$rs1, uimm6:$sci)),
          (PV_SDOTUP_SCI_B (i32 GPR:$rd), GPRAV4:$rs1, uimm6:$sci)>;

def : Pat<(add (i32 GPR:$rd), (dotusp_h GPRAV2:$rs1, GPRAV2:$rs2)),
          (PV_SDOTUSP_H (i32 GPR:$rd), GPRAV2:$rs1, GPRAV2:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_h GPRAV2:$rs1, (sext_inreg (i32 GPR:$rs2), i16))),
          (PV_SDOTUSP_SC_H (i32 GPR:$rd), GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_h GPRAV2:$rs1, simm6:$sci)),
          (PV_SDOTUSP_SCI_H (i32 GPR:$rd), GPRAV2:$rs1, simm6:$sci)>;

def : Pat<(add (i32 GPR:$rd), (dotusp_b GPRAV4:$rs1, GPRAV4:$rs2)),
          (PV_SDOTUSP_B (i32 GPR:$rd), GPRAV4:$rs1, GPRAV4:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_b GPRAV4:$rs1, (sext_inreg (i32 GPR:$rs2), i8))),
          (PV_SDOTUSP_SC_B (i32 GPR:$rd), GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotup_sc_b GPRAV4:$rs1, simm6:$sci)),
          (PV_SDOTUSP_SCI_B (i32 GPR:$rd), GPRAV4:$rs1, simm6:$sci)>;

def : Pat<(add (i32 GPR:$rd), (dotsp_h GPRAV2:$rs1, GPRAV2:$rs2)),
          (PV_SDOTSP_H (i32 GPR:$rd), GPRAV2:$rs1, GPRAV2:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotsp_sc_h GPRAV2:$rs1, (sext_inreg (i32 GPR:$rs2), i16))),
          (PV_SDOTSP_SC_H (i32 GPR:$rd), GPRAV2:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotsp_sc_h GPRAV2:$rs1, simm6:$sci)),
          (PV_SDOTSP_SCI_H (i32 GPR:$rd), GPRAV2:$rs1, simm6:$sci)>;

def : Pat<(add (i32 GPR:$rd), (dotsp_b GPRAV4:$rs1, GPRAV4:$rs2)),
          (PV_SDOTSP_B (i32 GPR:$rd), GPRAV4:$rs1, GPRAV4:$rs2)>;

def : Pat<(add (i32 GPR:$rd), (dotsp_sc_b GPRAV4:$rs1, (sext_inreg (i32 GPR:$rs2), i8))),
          (PV_SDOTSP_SC_B (i32 GPR:$rd), GPRAV4:$rs1, (i32 GPR:$rs2))>;

def : Pat<(add (i32 GPR:$rd), (dotsp_sc_b GPRAV4:$rs1, simm6:$sci)),
          (PV_SDOTSP_SCI_B (i32 GPR:$rd), GPRAV4:$rs1, simm6:$sci)>;

def : Pat<(v2i16 (build_vector (i32 (vector_extract GPRAV2:$rs1, (i32 GPR:$index0))),
                               (i32 (vector_extract GPRAV2:$rs1, (i32 GPR:$index1))))),
          (PV_SHUFFLE_H GPRAV2:$rs1, (PV_PACK_H (i32 GPR:$index1), (i32 GPR:$index0)))>;

def : Pat<(v4i8 (build_vector (i32 (vector_extract GPRAV4:$rs1, (i32 GPR:$index0))),
                              (i32 (vector_extract GPRAV4:$rs1, (i32 GPR:$index1))),
                              (i32 (vector_extract GPRAV4:$rs1, (i32 GPR:$index2))),
                              (i32 (vector_extract GPRAV4:$rs1, (i32 GPR:$index3))))),
          (PV_SHUFFLE_B GPRAV4:$rs1, (PV_PACKLO_B (PV_PACKHI_B_nowb (i32 GPR:$index3),
                                     (i32 GPR:$index2)), (i32 GPR:$index1), (i32 GPR:$index0)))>;


def : Pat<(v2i16 (build_vector (i32 GPR:$rs1), (i32 GPR:$rs2))),
          (PV_PACK_H (i32 GPR:$rs2), (i32 GPR:$rs1))>;
def : Pat<(v4i8 (build_vector (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rs3), (i32 GPR:$rs4))),
          (PV_PACKLO_B (PV_PACKHI_B_nowb (i32 GPR:$rs4), (i32 GPR:$rs3)), (i32 GPR:$rs2), (i32 GPR:$rs1))>;

def : Pat<(v2i16 (splat_vector (i32 GPR:$rs1))), (PV_PACK_H (i32 GPR:$rs1), (i32 GPR:$rs1))>;
def : Pat<(v4i8 (splat_vector (i32 GPR:$rs1))), (PV_ADD_SC_B X0, (i32 GPR:$rs1))>;


// Pattern to map vector splat operations on pseudos
def : Pat<(v2i16 (riscv_vmv_v_x_vl (v2i16 undef), (i32 GPR:$imm), VLOpFrag)),
          (PseudoPV_ADD_SC_H_VL (XLenVT X0), (i32 GPR:$imm), $vl)>;
def : Pat<(v2i16 (riscv_vmv_v_x_vl (v2i16 undef), simm6:$imm, VLOpFrag)),
          (PseudoPV_ADD_SCI_H_VL (XLenVT X0), simm6:$imm, $vl)>;
def : Pat<(v4i8 (riscv_vmv_v_x_vl (v4i8 undef), (i32 GPR:$imm), VLOpFrag)),
          (PseudoPV_ADD_SC_B_VL (XLenVT X0), (i32 GPR:$imm), $vl)>;
def : Pat<(v4i8 (riscv_vmv_v_x_vl (v4i8 undef), simm6:$imm, VLOpFrag)),
          (PseudoPV_ADD_SCI_B_VL (XLenVT X0), simm6:$imm, $vl)>;


defm : GeneralSVectorPattern<seteq, "CMPEQ">;
defm : GeneralSVectorPattern<setne, "CMPNE">;
defm : GeneralSVectorPattern<setgt, "CMPGT">;
defm : GeneralSVectorPattern<setge, "CMPGE">;
defm : GeneralSVectorPattern<setlt, "CMPLT">;
defm : GeneralSVectorPattern<setle, "CMPLE">;
defm : GeneralUVectorPattern<setugt, "CMPGTU">;
defm : GeneralUVectorPattern<setuge, "CMPGEU">;
defm : GeneralUVectorPattern<setult, "CMPLTU">;
defm : GeneralUVectorPattern<setule, "CMPLEU">;

def : Pat<(v2i16 (bitconvert (i32 GPR:$rs1))), (v2i16 GPRAV2:$rs1)>;
def : Pat<(v4i8 (bitconvert (i32 GPR:$rs1))), (v4i8 GPRAV4:$rs1)>;
def : Pat<(i32 (bitconvert GPRAV2:$rs1)), (i32 (i32 GPR:$rs1))>;
def : Pat<(i32 (bitconvert GPRAV4:$rs1)), (i32 (i32 GPR:$rs1))>;

// Bitcasts between f32 and the GPR-held packed vectors (v2i16, v4i8, and
// v2f16 / v2bf16 with Xpulpfvec). They mirror the upstream f32 <-> i32 bitcast
// patterns in RISCVInstrInfoF.td: with F the float sits in an F register and
// needs fmv.x.w / fmv.w.x, with Zfinx it already sits in the GPR (sub_32 of
// the X register) and the bitcast is only a register class change.
foreach VTRC = [[v2i16, GPRAV2], [v4i8, GPRAV4], [v2f16, GPRAV2F16],
                 [v2bf16, GPRAV2BF16]] in {
  defvar VT = !cast<ValueType>(VTRC[0]);
  defvar RC = !cast<RegisterClass>(VTRC[1]);
  let Predicates = [HasPULPExtV2, HasStdExtF, IsRV32] in {
    def : Pat<(VT (bitconvert (f32 FPR32:$rs1))),
              (COPY_TO_REGCLASS (i32 (FMV_X_W FPR32:$rs1)), RC)>;
    def : Pat<(f32 (bitconvert (VT RC:$rs1))),
              (FMV_W_X (i32 (COPY_TO_REGCLASS RC:$rs1, GPR)))>;
  }
  let Predicates = [HasPULPExtV2, HasStdExtZfinx, IsRV32] in {
    def : Pat<(VT (bitconvert (f32 FPR32INX:$rs1))),
              (INSERT_SUBREG (VT (IMPLICIT_DEF)), FPR32INX:$rs1, sub_32)>;
    def : Pat<(f32 (bitconvert (VT RC:$rs1))),
              (EXTRACT_SUBREG RC:$rs1, sub_32)>;
  }
}

// Patterns for load/store instructions

// post increment loads need custom selection, because tablegen can't deal with
// multiple result values

def : Pat<(i32 (sextloadi8 (add (i32 GPR:$base), (i32 GPR:$offset)))),
    (P_LB_rr (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(i32 (zextloadi8 (add (i32 GPR:$base), (i32 GPR:$offset)))),
    (P_LBU_rr (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(i32 (sextloadi16 (add (i32 GPR:$base), (i32 GPR:$offset)))),
    (P_LH_rr (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(i32 (zextloadi16 (add (i32 GPR:$base), (i32 GPR:$offset)))),
    (P_LHU_rr (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(i32 (load (add (i32 GPR:$base), (i32 GPR:$offset)))),
    (P_LW_rr (i32 GPR:$base), (i32 GPR:$offset))>;

def : Pat<(post_truncsti8 (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset),
    (P_SB_ri_PostIncrement (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset)>;
def : Pat<(post_truncsti16 (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset),
    (P_SH_ri_PostIncrement (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset)>;
def : Pat<(post_store (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset),
    (P_SW_ri_PostIncrement (i32 GPR:$val), (i32 GPR:$base), simm12_lo:$offset)>;

def : Pat<(post_truncsti8 (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset)),
    (P_SB_rr_PostIncrement (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(post_truncsti16 (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset)),
    (P_SH_rr_PostIncrement (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(post_store (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset)),
    (P_SW_rr_PostIncrement (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;

def : Pat<(truncstorei8 (i32 GPR:$val), (add (i32 GPR:$base), (i32 GPR:$offset))),
    (P_SB_rr (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(truncstorei16 (i32 GPR:$val), (add (i32 GPR:$base), (i32 GPR:$offset))),
    (P_SH_rr (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;
def : Pat<(store (i32 GPR:$val), (add (i32 GPR:$base), (i32 GPR:$offset))),
    (P_SW_rr (i32 GPR:$val), (i32 GPR:$base), (i32 GPR:$offset))>;

//===----------------------------------------------------------------------===//
// Pseudo-instructions and codegen patterns
//===----------------------------------------------------------------------===//

def : Pat<(int_riscv_pulp_event_unit_read (i32 GPR:$rs), simm12_lo:$simm12_lo),
          (PULP_ELW (i32 GPR:$rs), simm12_lo:$simm12_lo)>;
def : Pat<(int_riscv_pulp_event_unit_read (i32 GPR:$rs), (i32 GPR:$off)),
          (PULP_ELW (ADD (i32 GPR:$rs), (i32 GPR:$off)), 0)>;
// GAP9 PMSIS builtins (task 20/F016), same addressing GAP9 GCC emits:
// immediate offset -> p.elw / sw rs2, imm(rs1); register offset -> add + p.elw
// / p.sw rs2, rs3(rs1).
def : Pat<(int_riscv_pulp_event_unit_read_fenced (i32 GPR:$rs), simm12_lo:$simm12_lo),
          (PULP_ELW (i32 GPR:$rs), simm12_lo:$simm12_lo)>;
def : Pat<(int_riscv_pulp_event_unit_read_fenced (i32 GPR:$rs), (i32 GPR:$off)),
          (PULP_ELW (ADD (i32 GPR:$rs), (i32 GPR:$off)), 0)>;
def : Pat<(int_riscv_pulp_OffsetedWritePtr (i32 GPR:$rs2), (i32 GPR:$rs1), simm12_lo:$imm12),
          (SW (i32 GPR:$rs2), (i32 GPR:$rs1), simm12_lo:$imm12)>;
def : Pat<(int_riscv_pulp_OffsetedWritePtr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)),
          (P_SW_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;
def : Pat<(int_riscv_pulp_bitinsert (i32 GPR:$rd), (i32 GPR:$rs1), uimm5:$ls2, uimm5:$ls3),
          (P_INSERT (i32 GPR:$rd), (i32 GPR:$rs1), uimm5:$ls2, uimm5:$ls3)>;

class UnaryBuiltin<Intrinsic intrinsic, Instruction instruction>
      : Pat<(intrinsic (i32 GPR:$rs1)), (instruction (i32 GPR:$rs1))>;

def : UnaryBuiltin<int_riscv_pulp_fl1, P_FL1>;
def : UnaryBuiltin<int_riscv_pulp_ff1, P_FF1>;
def : UnaryBuiltin<int_riscv_pulp_clb, P_CLB>;
def : UnaryBuiltin<int_riscv_pulp_cnt, P_CNT>;
def : Pat<(int_riscv_pulp_parity (i32 GPR:$rs1)), (P_BCLR (P_CNT (i32 GPR:$rs1)), 30, 1)>;
def : UnaryBuiltin<int_riscv_pulp_abs, P_ABS>;

def : Pat<(int_riscv_pulp_mac (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MAC (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_msu (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MSU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(int_riscv_pulp_macs (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACS (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_macu (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(int_riscv_pulp_machhs (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACHHS (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_machhu (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACHHU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : PatGprGpr<int_riscv_pulp_rotr, P_ROR>;

def : PatGprGpr<int_riscv_pulp_maxsi, P_MAX>;
def : PatGprGpr<int_riscv_pulp_minsi, P_MIN>;
def : PatGprGpr<int_riscv_pulp_maxusi, P_MAXU>;
def : PatGprGpr<int_riscv_pulp_minusi, P_MINU>;

multiclass BinaryVectorBuiltin<string intrin, string instr> {
  def : PatV2V2<!cast<Intrinsic>("int_riscv_pulp_" # intrin # "2"),
                !cast<RVInst>("PV_" # instr # "_H")>;

  def : PatV4V4<!cast<Intrinsic>("int_riscv_pulp_" # intrin # "4"),
                !cast<RVInst>("PV_" # instr # "_B")>;
}

defm : BinaryVectorBuiltin<"add",  "ADD">;
defm : BinaryVectorBuiltin<"sub",  "SUB">;
defm : BinaryVectorBuiltin<"avg",  "AVG">;
defm : BinaryVectorBuiltin<"avgu", "AVGU">;
defm : BinaryVectorBuiltin<"min",  "MIN">;
defm : BinaryVectorBuiltin<"minu", "MINU">;
defm : BinaryVectorBuiltin<"max",  "MAX">;
defm : BinaryVectorBuiltin<"maxu", "MAXU">;
defm : BinaryVectorBuiltin<"and",  "AND">;
defm : BinaryVectorBuiltin<"or",   "OR">;
defm : BinaryVectorBuiltin<"exor", "XOR">;
defm : BinaryVectorBuiltin<"srl",  "SRL">;
defm : BinaryVectorBuiltin<"sra",  "SRA">;
defm : BinaryVectorBuiltin<"sll",  "SLL">;
def : Pat<(int_riscv_pulp_abs2 GPRAV2:$rs1), (PV_ABS_H GPRAV2:$rs1)>;
def : Pat<(int_riscv_pulp_abs4 GPRAV4:$rs1), (PV_ABS_B GPRAV4:$rs1)>;
def : Pat<(int_riscv_pulp_neg2 GPRAV2:$rs1), (PV_SUB_H X0, GPRAV2:$rs1)>;
def : Pat<(int_riscv_pulp_neg4 GPRAV4:$rs1), (PV_SUB_B X0, GPRAV4:$rs1)>;

class PatV2V2GPR<SDPatternOperator op, Instruction instr>
    : Pat<(op GPRAV2:$rs1, GPRAV2:$rs2, (i32 GPR:$rd)),
          (instr (i32 GPR:$rd), GPRAV2:$rs1, GPRAV2:$rs2)>;

class PatV2GPRGPR<SDPatternOperator op, Instruction instr>
    : Pat<(op GPRAV2:$rs1, (i32 GPR:$rs2), (i32 GPR:$rd)),
          (instr (i32 GPR:$rd), GPRAV2:$rs1, (i32 GPR:$rs2))>;

class PatV4V4GPR<SDPatternOperator op, Instruction instr>
    : Pat<(op GPRAV4:$rs1, GPRAV4:$rs2, (i32 GPR:$rd)),
          (instr (i32 GPR:$rd), GPRAV4:$rs1, GPRAV4:$rs2)>;

class PatV4GPRGPR<SDPatternOperator op, Instruction instr>
    : Pat<(op GPRAV4:$rs1, (i32 GPR:$rs2), (i32 GPR:$rd)),
          (instr (i32 GPR:$rd), GPRAV4:$rs1, (i32 GPR:$rs2))>;

multiclass DotproductBuiltin<string intrin, string instr> {
  def : PatV2V2<!cast<Intrinsic>("int_riscv_pulp_dot" # intrin # "p2"),
                !cast<RVInst>("PV_DOT" # instr # "P_H")>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_dot" # intrin # "psc2") GPRAV2:$rs1, (i32 GPR:$rs2)),
            (!cast<RVInst>("PV_DOT" # instr # "P_SC_H") GPRAV2:$rs1, (i32 GPR:$rs2))>;

  def : PatV4V4<!cast<Intrinsic>("int_riscv_pulp_dot" # intrin # "p4"),
                !cast<RVInst>("PV_DOT" # instr # "P_B")>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_dot" # intrin # "psc4") GPRAV4:$rs1, (i32 GPR:$rs2)),
            (!cast<RVInst>("PV_DOT" # instr # "P_SC_B") GPRAV4:$rs1, (i32 GPR:$rs2))>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_sdot" # intrin # "p2") GPRAV2:$rs1, GPRAV2:$rs2, (i32 GPR:$rd)),
            (!cast<RVInst>("PV_SDOT" # instr # "P_H") (i32 GPR:$rd), GPRAV2:$rs1, GPRAV2:$rs2)>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_sdot" # intrin # "psc2") GPRAV2:$rs1, (i32 GPR:$rs2), (i32 GPR:$rd)),
            (!cast<RVInst>("PV_SDOT" # instr # "P_SC_H") (i32 GPR:$rd), GPRAV2:$rs1, (i32 GPR:$rs2))>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_sdot" # intrin # "p4") GPRAV4:$rs1, GPRAV4:$rs2, (i32 GPR:$rd)),
            (!cast<RVInst>("PV_SDOT" # instr # "P_B") (i32 GPR:$rd), GPRAV4:$rs1, GPRAV4:$rs2)>;

  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_sdot" # intrin # "psc4") GPRAV4:$rs1, (i32 GPR:$rs2), (i32 GPR:$rd)),
            (!cast<RVInst>("PV_SDOT" # instr # "P_SC_B") (i32 GPR:$rd), GPRAV4:$rs1, (i32 GPR:$rs2))>;

}

defm : DotproductBuiltin<"s",  "S">;
defm : DotproductBuiltin<"u",  "U">;
defm : DotproductBuiltin<"us", "US">;

def : PatGprGpr<int_riscv_pulp_muls, P_MULS>;
def : PatGprGpr<int_riscv_pulp_mulu, P_MULU>;
def : PatGprGpr<int_riscv_pulp_mulhhs, P_MULHHS>;
def : PatGprGpr<int_riscv_pulp_mulhhu, P_MULHHU>;

defm : int_mul_mac_N_RN<"s",   "S">;
defm : int_mul_mac_N_RN<"u",   "U">;
defm : int_mul_mac_N_RN<"hhs", "HHS">;
defm : int_mul_mac_N_RN<"hhu", "HHU">;

// GAP9 fractional-multiply aliases (task 20/F037): GAP9 GCC emits for
// mulf*/macf* exactly the instruction of mul*/mac* (p.muls ... p.macuRN), so
// they reuse the same instructions and pattern multiclass.
def : PatGprGpr<int_riscv_pulp_mulfs, P_MULS>;
def : PatGprGpr<int_riscv_pulp_mulfu, P_MULU>;
def : Pat<(int_riscv_pulp_macfs (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACS (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_macfu (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rd)), (P_MACU (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
defm : int_mul_mac_N_RN<"fs", "S">;
defm : int_mul_mac_N_RN<"fu", "U">;
// High word of the 64-bit product: standard M mulh/mulhu/mulhsu (GAP9 GCC
// prints them as p.mulh*, same encodings). mul64hus(x, y) has x unsigned and
// y signed; mulhsu takes the signed operand in rs1, so the operands swap.
let Predicates = [IsRV32, HasPULPExtV2, HasStdExtM] in {
def : PatGprGpr<int_riscv_pulp_mul64hs, MULH>;
def : PatGprGpr<int_riscv_pulp_mul64hu, MULHU>;
def : Pat<(int_riscv_pulp_mul64hus (i32 GPR:$x), (i32 GPR:$y)), (MULHSU (i32 GPR:$y), (i32 GPR:$x))>;
}

multiclass int_N_RN_r<string intrin, string instr> {
  // <op>N: op with normalization factor as immediate
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_" # intrin # "N")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift),
            (!cast<RVInst>("P_" # instr # "N")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
  // <op>N_r: op with normalization factor
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_" # intrin # "N_r")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
            (!cast<RVInst>("P_" # instr # "NR")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
  // <op>RN: op with normalization and rounding factors as immediates
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_" # intrin # "RN")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift, timm),
            (!cast<RVInst>("P_" # instr # "RN")
              (i32 GPR:$rs1), (i32 GPR:$rs2), tuimm5:$shift)>;
  // <op>RN_r: op with normalization and rounding factors
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_" # intrin # "RN_r")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
            (!cast<RVInst>("P_" # instr # "RNR")
              (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;
}

defm : int_N_RN_r<"add",  "ADD">;
defm : int_N_RN_r<"addu", "ADDU">;
defm : int_N_RN_r<"sub",  "SUB">;
defm : int_N_RN_r<"subu", "SUBU">;

def : Pat<(int_riscv_pulp_pack2 (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (PV_PACK_H (i32 GPR:$rs2), (i32 GPR:$rs1))>;
def : Pat<(int_riscv_pulp_pack4 (i32 GPR:$rs1), (i32 GPR:$rs2), (i32 GPR:$rs3), (i32 GPR:$rs4)),
          (PV_PACKLO_B (PV_PACKHI_B_nowb (i32 GPR:$rs4), (i32 GPR:$rs3)), (i32 GPR:$rs2), (i32 GPR:$rs1))>;
def : PatV2V2<int_riscv_pulp_shuffleh, PV_SHUFFLE_H>;
def : PatV4V4<int_riscv_pulp_shuffleb, PV_SHUFFLE_B>;
def : Pat<(int_riscv_pulp_pack4_lo (i32 GPR:$rs2), (i32 GPR:$rs1), GPRAV4:$rd),
          (PV_PACKLO_B GPRAV4:$rd, (i32 GPR:$rs2), (i32 GPR:$rs1))>;
def : Pat<(int_riscv_pulp_pack4_hi (i32 GPR:$rs2), (i32 GPR:$rs1), GPRAV4:$rd),
          (PV_PACKHI_B GPRAV4:$rd, (i32 GPR:$rs2), (i32 GPR:$rs1))>;
def : Pat<(int_riscv_pulp_shuffle2h GPRAV2:$rd, GPRAV2:$rs1, GPRAV2:$rs2),
          (PV_SHUFFLE2_H GPRAV2:$rd, GPRAV2:$rs1, GPRAV2:$rs2)>;
def : Pat<(int_riscv_pulp_shuffle4b GPRAV4:$rd, GPRAV4:$rs1, GPRAV4:$rs2),
          (PV_SHUFFLE2_B GPRAV4:$rd, GPRAV4:$rs1, GPRAV4:$rs2)>;

def : Pat<(int_riscv_pulp_bclr (i32 GPR:$rs1), shiftedFlippedMask:$mask),
          (P_BCLR (i32 GPR:$rs1), (flippedMaskWidthMinus1 imm:$mask), (trailing1s imm:$mask))>;
def : PatGprGpr<int_riscv_pulp_bclr_r, P_BCLRR>;

def : Pat<(int_riscv_pulp_bset (i32 GPR:$rs1), shiftedMask:$mask),
          (P_BSET (i32 GPR:$rs1), (maskWidthMinus1 imm:$mask), (trailing0s imm:$mask))>;
def : PatGprGpr<int_riscv_pulp_bset_r, P_BSETR>;

def : Pat<(int_riscv_pulp_bextract (i32 GPR:$rs1), bitFieldWidth:$size, tuimm5:$shift),
          (P_EXTRACT (i32 GPR:$rs1), (minus1 imm:$size), tuimm5:$shift)>;
def : PatGprGpr<int_riscv_pulp_bextract_r, P_EXTRACTR>;

def : Pat<(int_riscv_pulp_bextractu (i32 GPR:$rs1), bitFieldWidth:$size, tuimm5:$shift),
          (P_EXTRACTU (i32 GPR:$rs1), (minus1 imm:$size), tuimm5:$shift)>;
def : PatGprGpr<int_riscv_pulp_bextractu_r, P_EXTRACTUR>;

// p.extract[u]r with a constant mask (e.g. ExtInsMaskFast(size, off) with
// constants, or an offset made constant by loop unrolling) is the immediate
// form: the instruction reads width-1 from rs2[9:5] and the offset from
// rs2[4:0] and ignores the other bits, so the fields of the constant are the
// immediates, without the li of the mask.
def : Pat<(int_riscv_pulp_bextract_r (i32 GPR:$rs1), (i32 imm:$mask)),
          (P_EXTRACT (i32 GPR:$rs1), (extInsMaskWidthMinus1 imm:$mask),
                     (extInsMaskOffset imm:$mask))>;
def : Pat<(int_riscv_pulp_bextractu_r (i32 GPR:$rs1), (i32 imm:$mask)),
          (P_EXTRACTU (i32 GPR:$rs1), (extInsMaskWidthMinus1 imm:$mask),
                      (extInsMaskOffset imm:$mask))>;

def : Pat<(int_riscv_pulp_binsert (i32 GPR:$rd), shiftedFlippedMask,
                                  (i32 GPR:$rs1), shiftedMask:$srcMask, tuimm5:$shift),
          (P_INSERT (i32 GPR:$rd), (i32 GPR:$rs1), (maskWidthMinus1 imm:$srcMask), tuimm5:$shift)>;
def : Pat<(int_riscv_pulp_binsert_r (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2)),
          (P_INSERTR (i32 GPR:$rd), (i32 GPR:$rs1), (i32 GPR:$rs2))>;

// p.clip rD, rs1, Is2 clamps to [-2^(Is2-1), 2^(Is2-1)-1], so [-2^N, 2^N-1] is Is2 = N+1.
def : Pat<(int_riscv_pulp_clip (i32 GPR:$rs1), negativePowerOf2,
                               powerOf2Minus1_pulp:$upperBound),
          (P_CLIP (i32 GPR:$rs1), (trailing1sPlus1_pulp imm:$upperBound))>;
def : PatGprGpr<int_riscv_pulp_clip_r, P_CLIPR>;

def : Pat<(int_riscv_pulp_clipu (i32 GPR:$rs1), 0, powerOf2Minus1_pulp:$upperBound),
          (P_CLIPU (i32 GPR:$rs1), (trailing1sPlus1_pulp imm:$upperBound))>;
def : PatGprGpr<int_riscv_pulp_clipu_r, P_CLIPUR>;

def : Pat<(int_riscv_pulp_OffsetedRead (i32 GPR:$rs1), (i32 GPR:$rs2)), (P_LW_rr (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_OffsetedReadHalf (i32 GPR:$rs1), (i32 GPR:$rs2)), (P_LH_rr (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_OffsetedReadByte (i32 GPR:$rs1), (i32 GPR:$rs2)), (P_LB_rr (i32 GPR:$rs1), (i32 GPR:$rs2))>;

def : Pat<(int_riscv_pulp_OffsetedWrite (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)), (P_SW_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;
def : Pat<(int_riscv_pulp_OffsetedWriteHalf (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)), (P_SH_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;
def : Pat<(int_riscv_pulp_OffsetedWriteByte (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)), (P_SB_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;

def : Pat<(int_riscv_pulp_read_base_off (i32 GPR:$rs1), (i32 GPR:$rs2)), (P_LW_rr (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_write_base_off (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)), (P_SW_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;

def : Pat<(int_riscv_pulp_spr_read tuimm12:$csr),
          (CSRRS csr_sysreg:$csr, (XLenVT X0))>;
def : Pat<(int_riscv_pulp_spr_read_vol tuimm12:$csr),
          (CSRRS csr_sysreg:$csr, (XLenVT X0))>;
def : Pat<(int_riscv_pulp_spr_write tuimm12:$csr, (i32 GPR:$rd)),
          (CSRRW csr_sysreg:$csr, (i32 GPR:$rd))>;
def : Pat<(int_riscv_pulp_read_then_spr_write tuimm12:$csr, (i32 GPR:$rs1)),
          (CSRRW csr_sysreg:$csr, (i32 GPR:$rs1))>;
def : Pat<(int_riscv_pulp_spr_bit_set tuimm12:$csr, tuimm5:$offset),
          (CSRRSI csr_sysreg:$csr, tuimm5:$offset)>;
def : Pat<(int_riscv_pulp_spr_bit_clr tuimm12:$csr, tuimm5:$offset),
          (CSRRCI csr_sysreg:$csr, tuimm5:$offset)>;
def : Pat<(int_riscv_pulp_read_then_spr_bit_set tuimm12:$csr, tuimm5:$offset),
          (CSRRSI csr_sysreg:$csr, tuimm5:$offset)>;
def : Pat<(int_riscv_pulp_read_then_spr_bit_clr tuimm12:$csr, tuimm5:$offset),
          (CSRRCI csr_sysreg:$csr, tuimm5:$offset)>;

// TODO the *_v versions should have side effects
def : Pat<(int_riscv_pulp_read_base_off_v (i32 GPR:$rs1), (i32 GPR:$rs2)), (P_LW_rr (i32 GPR:$rs1), (i32 GPR:$rs2))>;
def : Pat<(int_riscv_pulp_write_base_off_v (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3)), (P_SW_rr (i32 GPR:$rs2), (i32 GPR:$rs1), (i32 GPR:$rs3))>;

def : Pat<(int_riscv_pulp_CoreId), (ANDI (CSRRS MHARTID.Encoding, (XLenVT X0)), 0b1111)>;
// Same as GCC (GAP9 GCC 7.1.1 without -mPE=): load the word at 0x1A103000 + 18.
// 18 (0x12) is the load offset, not an AND mask.
def : Pat<(int_riscv_pulp_CoreCount), (LW (LUI 0x1A103), 18)>;
def : Pat<(int_riscv_pulp_CoreCount_m1), (ADDI (LW (LUI 0x1A103), 18), -1)>;
def : Pat<(int_riscv_pulp_ClusterId), (SRLI (ANDI (CSRRS MHARTID.Encoding, (XLenVT X0)), 0b11111100000), 5)>;
def : Pat<(int_riscv_pulp_IsFc), (SRLI (ANDI (CSRRS MHARTID.Encoding, (XLenVT X0)), 0b10000000000), 10)>;
// Symbols below must be provided by the platform, no CSR involved
// Note: GCC lowers HasFc to zero immediate
def : Pat<(int_riscv_pulp_HasFc), (ANDI (XLenVT X0), 0)>;

} // Predicates = [IsRV32, HasPULPExtV2]

//===----------------------------------------------------------------------===//
// GAP9 complex / divide-by-N packed-SIMD instructions (task 20/F038)
//===----------------------------------------------------------------------===//
// GAP9 additions on top of PULPv2 (GVSoC gap9_isa.py, "Gap9" ISA subset), so
// they are gated on the GAP9 extension (xgap9, FeatureVendorXgap9), not on
// xpulpv: RI5CY/PULPv2 cores lack them. OP-V R-type, GPR operands; encodings
// from GAP9 GNU as. Own decoder table (RV32Xgap9), tried before RV32Xpulp.
// Reference: the CORE-V equivalents cv.cplxmul.r/i, cv.cplxconj, cv.subrotmj,
// cv.add/sub.divN (RISCVInstrInfoXCV.td:467-491 at llvmorg-20.1.8), where the
// .r/.i complex multiplies are tied-rd (CVSIMDRRWb): they write one half of
// rd and keep the other, so rd is also an input. Pulp_ALU_rr_wb is the fork's
// equivalent class.
let Predicates = [IsRV32, HasVendorXgap9], DecoderNamespace = "RV32Xgap9" in {
def PV_ADD_H_DIV2 : Pulp_ALU_rr<0b0111010, 0b010, OPC_OP_V, "pv.add.h.div2", GPRAV2>;
def PV_ADD_H_DIV4 : Pulp_ALU_rr<0b0111010, 0b100, OPC_OP_V, "pv.add.h.div4", GPRAV2>;
def PV_ADD_H_DIV8 : Pulp_ALU_rr<0b0111010, 0b110, OPC_OP_V, "pv.add.h.div8", GPRAV2>;

def PV_SUB_H_DIV2 : Pulp_ALU_rr<0b0110010, 0b010, OPC_OP_V, "pv.sub.h.div2", GPRAV2>;
def PV_SUB_H_DIV4 : Pulp_ALU_rr<0b0110010, 0b100, OPC_OP_V, "pv.sub.h.div4", GPRAV2>;
def PV_SUB_H_DIV8 : Pulp_ALU_rr<0b0110010, 0b110, OPC_OP_V, "pv.sub.h.div8", GPRAV2>;

def PV_SUBROTMJ_H      : Pulp_ALU_rr<0b0110110, 0b000, OPC_OP_V, "pv.subrotmj.h", GPRAV2>;
def PV_SUBROTMJ_H_DIV2 : Pulp_ALU_rr<0b0110110, 0b010, OPC_OP_V, "pv.subrotmj.h.div2", GPRAV2>;
def PV_SUBROTMJ_H_DIV4 : Pulp_ALU_rr<0b0110110, 0b100, OPC_OP_V, "pv.subrotmj.h.div4", GPRAV2>;
def PV_SUBROTMJ_H_DIV8 : Pulp_ALU_rr<0b0110110, 0b110, OPC_OP_V, "pv.subrotmj.h.div8", GPRAV2>;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0, rs2 = 0 in
def PV_CPLXCONJ_H : RVInstR<0b0101110, 0b000, OPC_OP_V,
                            (outs GPRAV2:$rd), (ins GPRAV2:$rs1),
                            "pv.cplxconj.h", "$rd, $rs1">,
                    Sched<[WriteIALU, ReadIALU]>;

def PV_CPLXMUL_H_R      : Pulp_ALU_rr_wb<0b0101010, 0b000, OPC_OP_V, "pv.cplxmul.h.r", GPRAV2>;
def PV_CPLXMUL_H_R_DIV2 : Pulp_ALU_rr_wb<0b0101010, 0b010, OPC_OP_V, "pv.cplxmul.h.r.div2", GPRAV2>;
def PV_CPLXMUL_H_R_DIV4 : Pulp_ALU_rr_wb<0b0101010, 0b100, OPC_OP_V, "pv.cplxmul.h.r.div4", GPRAV2>;
def PV_CPLXMUL_H_R_DIV8 : Pulp_ALU_rr_wb<0b0101010, 0b110, OPC_OP_V, "pv.cplxmul.h.r.div8", GPRAV2>;
def PV_CPLXMUL_H_I      : Pulp_ALU_rr_wb<0b0101011, 0b000, OPC_OP_V, "pv.cplxmul.h.i", GPRAV2>;
def PV_CPLXMUL_H_I_DIV2 : Pulp_ALU_rr_wb<0b0101011, 0b010, OPC_OP_V, "pv.cplxmul.h.i.div2", GPRAV2>;
def PV_CPLXMUL_H_I_DIV4 : Pulp_ALU_rr_wb<0b0101011, 0b100, OPC_OP_V, "pv.cplxmul.h.i.div4", GPRAV2>;
def PV_CPLXMUL_H_I_DIV8 : Pulp_ALU_rr_wb<0b0101011, 0b110, OPC_OP_V, "pv.cplxmul.h.i.div8", GPRAV2>;

// pv.pack.h.h rd, rs1, rs2: rd = {rs1[31:16], rs2[31:16]} (the high-half
// counterpart of pv.pack.h, which packs the low halves). GVSoC
// gap9_VEC_PACK_SC_H_16 / lib_VEC_PACK_SC_H_16; encoding from GAP9 GNU as.
// Used to select the two-input v2i16/v2f16 shuffle <1,3>.
def PV_PACK_H_H : Pulp_ALU_rr<0b1101001, 0b000, OPC_OP_V, "pv.pack.h.h", GPR, GPR, GPRAV2>;
} // Predicates = [IsRV32, HasVendorXgap9], DecoderNamespace = "RV32Xgap9"

// Builtins (element 0 = bits 15:0 = real part, element 1 = imaginary part).
let Predicates = [IsRV32, HasVendorXgap9] in {
def : PatV2V2<int_riscv_pulp_add2div2, PV_ADD_H_DIV2>;
def : PatV2V2<int_riscv_pulp_add2div4, PV_ADD_H_DIV4>;
def : PatV2V2<int_riscv_pulp_sub2div2, PV_SUB_H_DIV2>;
def : PatV2V2<int_riscv_pulp_sub2div4, PV_SUB_H_DIV4>;
def : PatV2V2<int_riscv_pulp_sub2rotmj, PV_SUBROTMJ_H>;
def : Pat<(int_riscv_pulp_cplx_conj GPRAV2:$rs1), (PV_CPLXCONJ_H GPRAV2:$rs1)>;

// A full complex product is GCC's pair: .r writes the real half of rd, then
// .i writes the imaginary half of the same rd. The first rd input is
// undefined because .r overwrites the half .i does not.
multiclass CplxMulBuiltin<string intrin, string suffix> {
  def : Pat<(!cast<Intrinsic>("int_riscv_pulp_" # intrin) GPRAV2:$rs1, GPRAV2:$rs2),
            (!cast<RVInst>("PV_CPLXMUL_H_I" # suffix)
               (!cast<RVInst>("PV_CPLXMUL_H_R" # suffix)
                  (v2i16 (IMPLICIT_DEF)), GPRAV2:$rs1, GPRAV2:$rs2),
               GPRAV2:$rs1, GPRAV2:$rs2)>;
}
defm : CplxMulBuiltin<"cplxmuls2", "">;
defm : CplxMulBuiltin<"cplxmuls2div2", "_DIV2">;
defm : CplxMulBuiltin<"cplxmuls2div4", "_DIV4">;
defm : CplxMulBuiltin<"cplxmuls2div8", "_DIV8">;
} // Predicates = [IsRV32, HasVendorXgap9]
