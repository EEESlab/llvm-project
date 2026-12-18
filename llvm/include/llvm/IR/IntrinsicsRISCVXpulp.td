//===- IntrinsicsRISCVXpulp.td - PULP intrinsics -----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines all of the PULP vendor intrinsics for RISC-V.
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "riscv" in {

  multiclass PulpIntrinsic<list<LLVMType> ret_types,
                           list<LLVMType> param_types,
                           list<IntrinsicProperty> intr_properties> {

    def int_riscv_pulp_ #NAME
        : ClangBuiltin<"__builtin_pulp_" #NAME>,
          Intrinsic<ret_types, param_types, intr_properties>;
  }

  multiclass PulpUnary32
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem]>;
  multiclass PulpBinary32
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem]>;
  multiclass PulpTernary32
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem]>;

  defm fl1 : PulpUnary32;
  defm ff1 : PulpUnary32;
  defm clb : PulpUnary32;
  defm cnt : PulpUnary32;
  defm parity : PulpUnary32;
  defm abs : PulpUnary32;

  defm mac : PulpTernary32;
  defm msu : PulpTernary32;

  defm macs : PulpTernary32;
  defm macu : PulpTernary32;

  defm machhs : PulpTernary32;
  defm machhu : PulpTernary32;

  defm rotr : PulpBinary32;

  defm maxsi : PulpBinary32;
  defm minsi : PulpBinary32;
  defm maxusi : PulpBinary32;
  defm minusi : PulpBinary32;

  multiclass PulpBinaryV2
      : PulpIntrinsic<[llvm_v2i16_ty], [llvm_v2i16_ty, llvm_v2i16_ty],
                      [IntrNoMem]>;
  multiclass PulpBinaryV4
      : PulpIntrinsic<[llvm_v4i8_ty], [llvm_v4i8_ty, llvm_v4i8_ty],
                      [IntrNoMem]>;

  multiclass PulpBinaryV {
    defm "2" : PulpBinaryV2;
    defm "4" : PulpBinaryV4;
  }

  multiclass PulpUnaryV2
      : PulpIntrinsic<[llvm_v2i16_ty], [llvm_v2i16_ty], [IntrNoMem]>;
  multiclass PulpUnaryV4
      : PulpIntrinsic<[llvm_v4i8_ty], [llvm_v4i8_ty], [IntrNoMem]>;

  multiclass PulpUnaryV {
    defm "2" : PulpUnaryV2;
    defm "4" : PulpUnaryV4;
  }

  defm add : PulpBinaryV;
  defm sub : PulpBinaryV;
  defm avg : PulpBinaryV;
  defm avgu : PulpBinaryV;
  defm min : PulpBinaryV;
  defm minu : PulpBinaryV;
  defm max : PulpBinaryV;
  defm maxu : PulpBinaryV;
  defm and : PulpBinaryV;
  defm or : PulpBinaryV;
  defm exor : PulpBinaryV;
  defm srl : PulpBinaryV;
  defm sra : PulpBinaryV;
  defm sll : PulpBinaryV;
  defm abs : PulpUnaryV;
  defm neg : PulpUnaryV;

  multiclass PulpDotp {
    defm p2 : PulpIntrinsic<[llvm_i32_ty], [llvm_v2i16_ty, llvm_v2i16_ty],
                            [IntrNoMem]>;
    defm psc2 : PulpIntrinsic<[llvm_i32_ty], [llvm_v2i16_ty, llvm_i32_ty],
                              [IntrNoMem]>;
    defm p4 : PulpIntrinsic<[llvm_i32_ty], [llvm_v4i8_ty, llvm_v4i8_ty],
                            [IntrNoMem]>;
    defm psc4 : PulpIntrinsic<[llvm_i32_ty], [llvm_v4i8_ty, llvm_i32_ty],
                              [IntrNoMem]>;
    defm s #NAME #p2
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_v2i16_ty, llvm_v2i16_ty, llvm_i32_ty],
                        [IntrNoMem]>;
    defm s #NAME #psc2
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_v2i16_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem]>;
    defm s #NAME #p4
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_v4i8_ty, llvm_v4i8_ty, llvm_i32_ty], [IntrNoMem]>;
    defm s #NAME #psc4
        : PulpIntrinsic<[llvm_i32_ty], [llvm_v4i8_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem]>;
  }

  defm dots : PulpDotp;
  defm dotu : PulpDotp;
  defm dotus : PulpDotp;

  defm muls : PulpBinary32;
  defm mulu : PulpBinary32;
  defm mulhhs : PulpBinary32;
  defm mulhhu : PulpBinary32;

  multiclass mul_mac_N_RN {
    defm mul #NAME #N
        : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem, ImmArg<ArgIndex<2>>]>;
    defm mul #NAME #RN
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem, ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>]>;
    defm mac #NAME #N
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem, ImmArg<ArgIndex<3>>]>;
    defm mac #NAME #RN
        : PulpIntrinsic<
              [llvm_i32_ty],
              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
              [IntrNoMem, ImmArg<ArgIndex<3>>, ImmArg<ArgIndex<4>>]>;
  }

  defm s : mul_mac_N_RN;
  defm u : mul_mac_N_RN;
  defm hhs : mul_mac_N_RN;
  defm hhu : mul_mac_N_RN;

  multiclass N_RN_r {
    // <op>N: op with normalization factor as immediate
    defm N
        : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem, ImmArg<ArgIndex<2>>]>;
    // <op>N_r: op with normalization factor
    defm N_r
        : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem]>;
    // <op>RN: op with normalization and round factors as immediates
    defm RN
        : PulpIntrinsic<[llvm_i32_ty],
                        [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem, ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>]>;
    // <op>RN: op with normalization and round factors as immediates
    defm RN_r
        : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                        [IntrNoMem]>;
  }

  defm add : N_RN_r;
  defm addu : N_RN_r;
  defm sub : N_RN_r;
  defm subu : N_RN_r;

  defm pack2 : PulpIntrinsic<[llvm_v2i16_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem]>;
  defm pack4 : PulpIntrinsic<[llvm_v4i8_ty],
                             [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                             [IntrNoMem]>;
  defm shuffleh : PulpBinaryV2;
  defm shuffleb : PulpBinaryV4;
  defm pack4_lo : PulpIntrinsic<[llvm_v4i8_ty], [llvm_i32_ty, llvm_i32_ty, llvm_v4i8_ty],
                      [IntrNoMem]>;
  defm pack4_hi : PulpIntrinsic<[llvm_v4i8_ty], [llvm_i32_ty, llvm_i32_ty, llvm_v4i8_ty],
                      [IntrNoMem]>;
  defm shuffle4b
      : PulpIntrinsic<[llvm_v4i8_ty],
                      [llvm_v4i8_ty, llvm_v4i8_ty, llvm_v4i8_ty], [IntrNoMem]>;
  defm shuffle2h : PulpIntrinsic<[llvm_v2i16_ty],
                                 [llvm_v2i16_ty, llvm_v2i16_ty, llvm_v2i16_ty],
                                 [IntrNoMem]>;

  defm bclr : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                            [IntrNoMem, ImmArg<ArgIndex<1>>]>;
  defm bclr_r : PulpBinary32;
  defm bset : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                            [IntrNoMem, ImmArg<ArgIndex<1>>]>;
  defm bset_r : PulpBinary32;
  defm bextract : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                                [IntrNoMem, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;
  defm bextract_r : PulpBinary32;
  defm bextractu : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                                 [IntrNoMem, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;
  defm bextractu_r : PulpBinary32;
  defm binsert : PulpIntrinsic<[llvm_i32_ty],
                               [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                               [IntrNoMem, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<3>>, ImmArg<ArgIndex<4>>]>;
  defm binsert_r : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                                 [IntrNoMem]>;
  defm clip : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                            [IntrNoMem, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;
  defm clip_r : PulpBinary32;
  defm clipu : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                             [IntrNoMem, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;
  defm clipu_r : PulpBinary32;

  // Task 20/F043: GAP9 GCC accepts an immediate of the mul/mac N/RN,
  // clip/clipu and bextract/bextractu builtins that becomes constant only
  // after optimisation (a local variable, a parameter of an inlined function,
  // an induction variable of an unrolled loop). Clang emits these
  // variants, with the same operands but no ImmArg, when such an argument is
  // not an integer constant expression. Instruction selection
  // (RISCVISelLowering) turns them into the intrinsics above once the operand
  // is a valid constant, and reports an error otherwise, as GCC does. They
  // have no ClangBuiltin: clang/lib/CodeGen/CGBuiltin.cpp picks them.
  multiclass PulpDeferredImm<list<LLVMType> param_types> {
    def int_riscv_pulp_ #NAME #_deferred
        : Intrinsic<[llvm_i32_ty], param_types, [IntrNoMem]>;
  }
  foreach op = ["s", "u", "hhs", "hhu"] in {
    defm mul #op #N : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty]>;
    defm mul #op #RN : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                                        llvm_i32_ty]>;
    defm mac #op #N : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                                       llvm_i32_ty]>;
    defm mac #op #RN : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                                        llvm_i32_ty, llvm_i32_ty]>;
  }
  defm clip : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty]>;
  defm clipu : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty]>;
  defm bextract : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty]>;
  defm bextractu : PulpDeferredImm<[llvm_i32_ty, llvm_i32_ty, llvm_i32_ty]>;

  // PULP Memory Intrinsics

  multiclass PulpReadMemIntrinsic
      : PulpIntrinsic<[llvm_i32_ty],
                      [llvm_ptr_ty, llvm_i32_ty],
                      [IntrReadMem, ReadOnly<ArgIndex<0>>,
                      NoCapture<ArgIndex<0>>]>;

  defm read_base_off : PulpReadMemIntrinsic;

  // No ClangBuiltin: clang emits __builtin_pulp_OffsetedRead{,Half,Byte} and
  // read_base_off_v as volatile loads (see EmitRISCVBuiltinExpr), as GAP9 GCC
  // does (read_base_off is not volatile in GCC either and keeps its mapping).
  // They are PMSIS GAP_READ/PMU_READ, the accessors of memory-mapped
  // peripheral registers, polled in busy-wait loops (e.g. the PICL access of
  // pi_pmu_voltage_set). These intrinsics only read memory, so LICM hoists
  // them out of a loop that writes nothing and the poll never ends on
  // silicon.
  multiclass PulpVolatileReadMemIntrinsic {
    def int_riscv_pulp_ #NAME
        : Intrinsic<[llvm_i32_ty], [llvm_ptr_ty, llvm_i32_ty],
                    [IntrReadMem, ReadOnly<ArgIndex<0>>,
                     NoCapture<ArgIndex<0>>]>;
  }

  defm OffsetedRead : PulpVolatileReadMemIntrinsic;
  defm OffsetedReadHalf : PulpVolatileReadMemIntrinsic;
  defm OffsetedReadByte : PulpVolatileReadMemIntrinsic;
  defm read_base_off_v : PulpVolatileReadMemIntrinsic;

  // No ClangBuiltin: clang emits __builtin_pulp_OffsetedWrite{,Half,Byte},
  // write_base_off{,_v} and OffsetedWritePtr as volatile stores (see
  // EmitRISCVBuiltinExpr). They are PMSIS GAP_WRITE/GAP_WRITE_VOL/
  // GAP_WRITE_PTR, the accessors of memory-mapped peripheral registers: the
  // cluster DMA command FIFO takes the same word twice for a 2D copy with
  // stride == length. These intrinsics only write memory, so EarlyCSE merges
  // two identical calls with nothing in between (upstream #145474, LLVM 21)
  // and the FIFO loses a word. They cannot be IntrHasSideEffects either: the
  // P_S*_rr stores they select have hasSideEffects = 0.
  multiclass PulpWriteMemIntrinsic {
    def int_riscv_pulp_ #NAME
        : Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i32_ty],
                    [IntrWriteMem, WriteOnly<ArgIndex<1>>,
                     NoCapture<ArgIndex<1>>]>;
  }

  defm OffsetedWrite : PulpWriteMemIntrinsic;
  defm OffsetedWriteHalf : PulpWriteMemIntrinsic;
  defm OffsetedWriteByte : PulpWriteMemIntrinsic;
  defm write_base_off : PulpWriteMemIntrinsic;
  defm write_base_off_v : PulpWriteMemIntrinsic;

  // PULP SPR Intrinsics

  defm spr_read
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem,
                                                    ImmArg<ArgIndex<0>>]>;
  defm spr_read_vol : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty],
                                    [IntrNoMem, IntrHasSideEffects,
                                    ImmArg<ArgIndex<0>>]>;
  defm spr_write : PulpIntrinsic<[], [llvm_i32_ty, llvm_i32_ty],
                                 [IntrNoMem, IntrHasSideEffects,
                                 ImmArg<ArgIndex<0>>]>;
  defm spr_bit_set
      : PulpIntrinsic<[], [llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                      ImmArg<ArgIndex<1>>]>;
  defm spr_bit_clr
      : PulpIntrinsic<[], [llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                      ImmArg<ArgIndex<1>>]>;
  defm read_then_spr_write
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;
  defm read_then_spr_bit_set
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                      ImmArg<ArgIndex<1>>]>;
  defm read_then_spr_bit_clr
      : PulpIntrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                      [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                      ImmArg<ArgIndex<1>>]>;

  defm CoreId : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;
  defm CoreCount : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;
  defm CoreCount_m1 : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;
  defm ClusterId : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;
  defm IsFc : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;
  defm HasFc : PulpIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  // FIXME: should probably need a llvm_anyptr_ty here, but that does not work
  def int_riscv_pulp_event_unit_read
    : ClangBuiltin<"__builtin_pulp_event_unit_read">,
      Intrinsic<[llvm_i32_ty],
                [llvm_ptr_ty, llvm_i32_ty],
                [IntrHasSideEffects]>;

  // GAP9 PMSIS builtins (task 20/F016).
  // p.elw that GAP9 GCC treats as a full memory barrier: no memory attribute,
  // so it may read and write any memory, plus side effects, so it is never
  // removed, merged, hoisted or reordered across other memory operations.
  def int_riscv_pulp_event_unit_read_fenced
    : ClangBuiltin<"__builtin_pulp_event_unit_read_fenced">,
      Intrinsic<[llvm_i32_ty],
                [llvm_ptr_ty, llvm_i32_ty],
                [IntrHasSideEffects]>;
  // Store of a pointer value (operand 0) at base (operand 1) + offset
  // (operand 2), modelled like OffsetedWrite (PulpWriteMemIntrinsic above).
  // The stored pointer escapes, so operand 0 is not NoCapture. The call may
  // write any memory and is not willreturn, so IR passes never delete it as a
  // dead store, and the selected store has no memory operand, so machine
  // passes keep it and keep it ordered with every other memory access.
  // Not mapped to the builtin either (volatile store, as above).
  def int_riscv_pulp_OffsetedWritePtr
    : Intrinsic<[],
                [llvm_ptr_ty, llvm_ptr_ty, llvm_i32_ty],
                [IntrWriteMem, WriteOnly<ArgIndex<1>>, NoCapture<ArgIndex<1>>]>;

  // GAP9 fractional-multiply aliases, 64-bit high multiplies and truncations
  // (task 20/F037). mulf*/macf* are the mul*/mac* operations under GAP9 GCC's
  // second name and select the same instructions (RISCVInstrInfoXpulp.td).
  defm mulfs : PulpBinary32;
  defm mulfu : PulpBinary32;
  defm macfs : PulpTernary32;
  defm macfu : PulpTernary32;
  defm fs : mul_mac_N_RN; // mulfsN, mulfsRN, macfsN, macfsRN
  defm fu : mul_mac_N_RN; // mulfuN, mulfuRN, macfuN, macfuRN
  defm mul64hs : PulpBinary32;
  defm mul64hu : PulpBinary32;
  defm mul64hus : PulpBinary32;
  // (short)x and (char)x: the result types match the builtins' C return types
  // (clang only bitcasts), and the RISC-V lowering turns them into a plain
  // truncate during type legalization.
  defm trunch : PulpIntrinsic<[llvm_i16_ty], [llvm_i32_ty], [IntrNoMem]>;
  defm truncb : PulpIntrinsic<[llvm_i8_ty], [llvm_i32_ty], [IntrNoMem]>;

  def int_riscv_pulp_bitinsert
    : ClangBuiltin<"__builtin_bitinsert">, // NOTE: GCC has no pulp here
      Intrinsic<[llvm_i32_ty],
                [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem]>;

  // GAP9 complex / divide-by-N builtins (task 20/F038). Selected only with
  // the GAP9 extension (xgap9), see RISCVInstrInfoXpulp.td.
  defm add2div2 : PulpBinaryV2;
  defm add2div4 : PulpBinaryV2;
  defm sub2div2 : PulpBinaryV2;
  defm sub2div4 : PulpBinaryV2;
  defm sub2rotmj : PulpBinaryV2;
  defm cplx_conj : PulpUnaryV2;
  defm cplxmuls2 : PulpBinaryV2;
  defm cplxmuls2div2 : PulpBinaryV2;
  defm cplxmuls2div4 : PulpBinaryV2;
  defm cplxmuls2div8 : PulpBinaryV2;

  // GAP9 f32 scalar builtins (task 20/F036). Lowered in
  // RISCVTargetLowering::LowerINTRINSIC_WO_CHAIN to the generic nodes for
  // fmax.s/fmin.s/fabs.s/fsqrt.s and to RISCVISD::FCVT_X (saturating
  // fcvt.w.s) with a fixed rounding mode.
  defm f32max : PulpIntrinsic<[llvm_float_ty], [llvm_float_ty, llvm_float_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  defm f32min : PulpIntrinsic<[llvm_float_ty], [llvm_float_ty, llvm_float_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  defm f32abs : PulpIntrinsic<[llvm_float_ty], [llvm_float_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  defm f32sqrt : PulpIntrinsic<[llvm_float_ty], [llvm_float_ty],
                               [IntrNoMem, IntrSpeculatable]>;
  defm rintsf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_float_ty],
                               [IntrNoMem, IntrSpeculatable]>;
  defm rdownsf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_float_ty],
                                [IntrNoMem, IntrSpeculatable]>;
  defm rupsf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_float_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  // GAP9 half-precision builtins (task 20/F042). float16 scalars are half.
  // bfloat16 scalars (float16alt) are passed as their 16 bits (i16) and the
  // packed pairs (v2h, v2ah) as their 32 bits (i32, lane 0 in bits 15:0);
  // clang's builtin call bitcasts the C types. Until the backend has
  // bfloat16 and packed half-precision instructions, a bfloat or vector
  // value in the IR can be kept as f32 between blocks and rounded back
  // through the libcall __truncsfbf2 (missing from GAP9's libgcc) or fail to
  // select; integer types keep the builtins free of both. Lowered in
  // RISCVISelLowering.cpp (lowerPULPFP16Intrinsic).
  defm f16max : PulpIntrinsic<[llvm_half_ty], [llvm_half_ty, llvm_half_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  defm f16min : PulpIntrinsic<[llvm_half_ty], [llvm_half_ty, llvm_half_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  defm f16sqrt : PulpIntrinsic<[llvm_half_ty], [llvm_half_ty],
                               [IntrNoMem, IntrSpeculatable]>;
  defm f16altmax : PulpIntrinsic<[llvm_i16_ty], [llvm_i16_ty, llvm_i16_ty],
                                 [IntrNoMem, IntrSpeculatable]>;
  defm f16altmin : PulpIntrinsic<[llvm_i16_ty], [llvm_i16_ty, llvm_i16_ty],
                                 [IntrNoMem, IntrSpeculatable]>;
  defm f16altsqrt : PulpIntrinsic<[llvm_i16_ty], [llvm_i16_ty],
                                  [IntrNoMem, IntrSpeculatable]>;
  defm f16max2 : PulpBinary32;
  defm f16min2 : PulpBinary32;
  defm f16altmax2 : PulpBinary32;
  defm f16altmin2 : PulpBinary32;
  defm v2hftov2ohf : PulpUnary32;
  defm v2ohftov2hf : PulpUnary32;
  // Scalar half to int32 with a fixed rounding mode (rmm, rdn, rup),
  // saturating like fcvt.w.h; lowered like rintsf2. The bfloat16 forms
  // (rintohf2, ...) are fpext to float and rintsf2, in clang, as GAP9 GCC
  // (the .ah conversions have no rounding-mode field).
  defm rinthf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_half_ty],
                               [IntrNoMem, IntrSpeculatable]>;
  defm rdownhf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_half_ty],
                                [IntrNoMem, IntrSpeculatable]>;
  defm ruphf2 : PulpIntrinsic<[llvm_i32_ty], [llvm_half_ty],
                              [IntrNoMem, IntrSpeculatable]>;
  // Packed half / bfloat16 <-> packed short, one vfcvt each (the pairs are
  // their 32 bits). The to-int forms round with frm and saturate, which no
  // generic operation does; selected in RISCVInstrInfoXpulpfloat.td.
  defm v2hftov2hi : PulpUnary32;
  defm v2hftov2hi_u : PulpUnary32;
  defm v2hitov2hf : PulpUnary32;
  defm v2hitov2hf_u : PulpUnary32;
  defm v2ohftov2hi : PulpUnary32;
  defm v2ohftov2hi_u : PulpUnary32;
  defm v2hitov2ohf : PulpUnary32;
  defm v2hitov2ohf_u : PulpUnary32;
}
