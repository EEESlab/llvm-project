//===-------- RISCV.cpp - Emit LLVM Code for builtins ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit Builtin calls as LLVM code.
//
//===----------------------------------------------------------------------===//

#include "CGBuiltin.h"
#include "CodeGenFunction.h"
#include "clang/Basic/TargetBuiltins.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/TargetParser/RISCVISAInfo.h"
#include "llvm/TargetParser/RISCVTargetParser.h"

using namespace clang;
using namespace CodeGen;
using namespace llvm;

// The 0th bit simulates the `vta` of RVV
// The 1st bit simulates the `vma` of RVV
static constexpr unsigned RVV_VTA = 0x1;
static constexpr unsigned RVV_VMA = 0x2;

// RISC-V Vector builtin helper functions are marked NOINLINE to prevent
// excessive inlining in CodeGenFunction::EmitRISCVBuiltinExpr's large switch
// statement, which would significantly increase compilation time.
static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVVLEFFBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                    ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                    Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                    int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    // Move mask to right before vl.
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    IntrinsicTypes = {ResultType, Ops[4]->getType(), Ops[2]->getType()};
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
    IntrinsicTypes = {ResultType, Ops[3]->getType(), Ops[1]->getType()};
  }
  Value *NewVL = Ops[2];
  Ops.erase(Ops.begin() + 2);
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  llvm::Value *LoadValue = Builder.CreateCall(F, Ops, "");
  llvm::Value *V = Builder.CreateExtractValue(LoadValue, {0});
  // Store new_vl.
  clang::CharUnits Align;
  if (IsMasked)
    Align = CGM.getNaturalPointeeTypeAlignment(
        E->getArg(E->getNumArgs() - 2)->getType());
  else
    Align = CGM.getNaturalPointeeTypeAlignment(E->getArg(1)->getType());
  llvm::Value *Val = Builder.CreateExtractValue(LoadValue, {1});
  Builder.CreateStore(Val, Address(NewVL, Val->getType(), Align));
  return V;
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVVSSEBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                   ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                   Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                   int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    // Builtin: (mask, ptr, stride, value, vl). Intrinsic: (value, ptr, stride,
    // mask, vl)
    std::swap(Ops[0], Ops[3]);
  } else {
    // Builtin: (ptr, stride, value, vl). Intrinsic: (value, ptr, stride, vl)
    std::rotate(Ops.begin(), Ops.begin() + 2, Ops.begin() + 3);
  }
  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[4]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[3]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVIndexedStoreBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                           ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                           Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                           int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  if (IsMasked) {
    // Builtin: (mask, ptr, index, value, vl).
    // Intrinsic: (value, ptr, index, mask, vl)
    std::swap(Ops[0], Ops[3]);
  } else {
    // Builtin: (ptr, index, value, vl).
    // Intrinsic: (value, ptr, index, vl)
    std::rotate(Ops.begin(), Ops.begin() + 2, Ops.begin() + 3);
  }
  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType(),
                      Ops[4]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoUnaryBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                          ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                          Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                          int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  }
  auto ElemTy = cast<llvm::VectorType>(ResultType)->getElementType();
  Ops.insert(Ops.begin() + 2, llvm::Constant::getNullValue(ElemTy));
  if (IsMasked) {
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    // maskedoff, op1, op2, mask, vl, policy
    IntrinsicTypes = {ResultType, ElemTy, Ops[4]->getType()};
  } else {
    // passthru, op1, op2, vl
    IntrinsicTypes = {ResultType, ElemTy, Ops[3]->getType()};
  }
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoVNotBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                         ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                         Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                         int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  }
  auto ElemTy = cast<llvm::VectorType>(ResultType)->getElementType();
  Ops.insert(Ops.begin() + 2, llvm::Constant::getAllOnesValue(ElemTy));
  if (IsMasked) {
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    // maskedoff, op1, po2, mask, vl, policy
    IntrinsicTypes = {ResultType, ElemTy, Ops[4]->getType()};
  } else {
    // passthru, op1, op2, vl
    IntrinsicTypes = {ResultType, ElemTy, Ops[3]->getType()};
  }
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoMaskBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                         ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                         Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                         int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  // op1, vl
  IntrinsicTypes = {ResultType, Ops[1]->getType()};
  Ops.insert(Ops.begin() + 1, Ops[0]);
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoVFUnaryBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                            ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                            Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                            int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
    Ops.insert(Ops.begin() + 2, Ops[1]);
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    // maskedoff, op1, op2, mask, vl
    IntrinsicTypes = {ResultType, Ops[2]->getType(), Ops.back()->getType()};
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
    // op1, po2, vl
    IntrinsicTypes = {ResultType, Ops[1]->getType(), Ops[2]->getType()};
    Ops.insert(Ops.begin() + 2, Ops[1]);
  }
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoVWCVTBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                          ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                          Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                          int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  if (IsMasked) {
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  }
  auto ElemTy = cast<llvm::VectorType>(Ops[1]->getType())->getElementType();
  Ops.insert(Ops.begin() + 2, llvm::Constant::getNullValue(ElemTy));
  if (IsMasked) {
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    // maskedoff, op1, op2, mask, vl, policy
    IntrinsicTypes = {ResultType, Ops[1]->getType(), ElemTy, Ops[4]->getType()};
  } else {
    // passtru, op1, op2, vl
    IntrinsicTypes = {ResultType, Ops[1]->getType(), ElemTy, Ops[3]->getType()};
  }
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVPseudoVNCVTBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                          ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                          Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                          int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  if (IsMasked) {
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
    if ((PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA))
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  } else {
    if (PolicyAttrs & RVV_VTA)
      Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  }
  Ops.insert(Ops.begin() + 2,
             llvm::Constant::getNullValue(Ops.back()->getType()));
  if (IsMasked) {
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
    // maskedoff, op1, xlen, mask, vl
    IntrinsicTypes = {ResultType, Ops[1]->getType(), Ops[4]->getType(),
                      Ops[4]->getType()};
  } else {
    // passthru, op1, xlen, vl
    IntrinsicTypes = {ResultType, Ops[1]->getType(), Ops[3]->getType(),
                      Ops[3]->getType()};
  }
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVVlenbBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                    ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                    Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                    int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  LLVMContext &Context = CGM.getLLVMContext();
  llvm::MDBuilder MDHelper(Context);
  llvm::Metadata *OpsMD[] = {llvm::MDString::get(Context, "vlenb")};
  llvm::MDNode *RegName = llvm::MDNode::get(Context, OpsMD);
  llvm::Value *Metadata = llvm::MetadataAsValue::get(Context, RegName);
  llvm::Function *F =
      CGM.getIntrinsic(llvm::Intrinsic::read_register, {CGF->SizeTy});
  return Builder.CreateCall(F, Metadata);
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVVsetvliBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                      ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                      Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                      int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::Function *F = CGM.getIntrinsic(ID, {ResultType});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVVSEMaskBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                      ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                      Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                      int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  if (IsMasked) {
    // Builtin: (mask, ptr, value, vl).
    // Intrinsic: (value, ptr, mask, vl)
    std::swap(Ops[0], Ops[2]);
  } else {
    // Builtin: (ptr, value, vl).
    // Intrinsic: (value, ptr, vl)
    std::swap(Ops[0], Ops[1]);
  }
  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[3]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVUnitStridedSegLoadTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  bool NoPassthru =
      (IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) |
      (!IsMasked && (PolicyAttrs & RVV_VTA));
  unsigned Offset = IsMasked ? NoPassthru ? 1 : 2 : NoPassthru ? 0 : 1;
  if (IsMasked)
    IntrinsicTypes = {ResultType, Ops[Offset]->getType(), Ops[0]->getType(),
                      Ops.back()->getType()};
  else
    IntrinsicTypes = {ResultType, Ops[Offset]->getType(),
                      Ops.back()->getType()};
  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
  if (NoPassthru)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  llvm::Value *LoadValue = Builder.CreateCall(F, Ops, "");
  if (ReturnValue.isNull())
    return LoadValue;
  return Builder.CreateStore(LoadValue, ReturnValue.getValue());
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVUnitStridedSegStoreTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  // Masked
  // Builtin: (mask, ptr, v_tuple, vl)
  // Intrinsic: (tuple, ptr, mask, vl, SegInstSEW)
  // Unmasked
  // Builtin: (ptr, v_tuple, vl)
  // Intrinsic: (tuple, ptr, vl, SegInstSEW)
  if (IsMasked)
    std::swap(Ops[0], Ops[2]);
  else
    std::swap(Ops[0], Ops[1]);
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));
  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVUnitStridedSegLoadFFTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  bool NoPassthru =
      (IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) |
      (!IsMasked && (PolicyAttrs & RVV_VTA));
  unsigned Offset = IsMasked ? NoPassthru ? 1 : 2 : NoPassthru ? 0 : 1;
  if (IsMasked)
    IntrinsicTypes = {ResultType, Ops.back()->getType(), Ops[Offset]->getType(),
                      Ops[0]->getType()};
  else
    IntrinsicTypes = {ResultType, Ops.back()->getType(),
                      Ops[Offset]->getType()};
  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
  if (NoPassthru)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));
  Value *NewVL = Ops[2];
  Ops.erase(Ops.begin() + 2);
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  llvm::Value *LoadValue = Builder.CreateCall(F, Ops, "");
  // Get alignment from the new vl operand
  clang::CharUnits Align =
      CGM.getNaturalPointeeTypeAlignment(E->getArg(Offset + 1)->getType());
  llvm::Value *ReturnTuple = Builder.CreateExtractValue(LoadValue, 0);
  // Store new_vl
  llvm::Value *V = Builder.CreateExtractValue(LoadValue, 1);
  Builder.CreateStore(V, Address(NewVL, V->getType(), Align));
  if (ReturnValue.isNull())
    return ReturnTuple;
  return Builder.CreateStore(ReturnTuple, ReturnValue.getValue());
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVStridedSegLoadTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  bool NoPassthru =
      (IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) |
      (!IsMasked && (PolicyAttrs & RVV_VTA));
  unsigned Offset = IsMasked ? NoPassthru ? 1 : 2 : NoPassthru ? 0 : 1;
  if (IsMasked)
    IntrinsicTypes = {ResultType, Ops[Offset]->getType(), Ops.back()->getType(),
                      Ops[0]->getType()};
  else
    IntrinsicTypes = {ResultType, Ops[Offset]->getType(),
                      Ops.back()->getType()};
  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
  if (NoPassthru)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));
  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  llvm::Value *LoadValue = Builder.CreateCall(F, Ops, "");
  if (ReturnValue.isNull())
    return LoadValue;
  return Builder.CreateStore(LoadValue, ReturnValue.getValue());
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVStridedSegStoreTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 4> IntrinsicTypes;
  // Masked
  // Builtin: (mask, ptr, stride, v_tuple, vl)
  // Intrinsic: (tuple, ptr, stride, mask, vl, SegInstSEW)
  // Unmasked
  // Builtin: (ptr, stride, v_tuple, vl)
  // Intrinsic: (tuple, ptr, stride, vl, SegInstSEW)
  if (IsMasked)
    std::swap(Ops[0], Ops[3]);
  else
    std::rotate(Ops.begin(), Ops.begin() + 2, Ops.begin() + 3);
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));
  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[4]->getType(),
                      Ops[3]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[3]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVAveragingBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                        ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                        Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                        int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, op1, round_mode, vl)
  // Masked:   (passthru, vector_in, vector_in/scalar_in, mask, vxrm, vl,
  // policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F = CGM.getIntrinsic(
      ID, {ResultType, Ops[2]->getType(), Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVNarrowingClipBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                            ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                            Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                            int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, op1, round_mode, vl)
  // Masked:   (passthru, vector_in, vector_in/scalar_in, mask, vxrm, vl,
  // policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F =
      CGM.getIntrinsic(ID, {ResultType, Ops[1]->getType(), Ops[2]->getType(),
                            Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVFloatingPointBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                            ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                            Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                            int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, op1, round_mode, vl)
  // Masked:   (passthru, vector_in, vector_in/scalar_in, mask, frm, vl, policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));
  bool HasRoundModeOp =
      IsMasked ? (HasMaskedOff ? Ops.size() == 6 : Ops.size() == 5)
               : (HasMaskedOff ? Ops.size() == 5 : Ops.size() == 4);

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F = CGM.getIntrinsic(
      ID, {ResultType, Ops[2]->getType(), Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVWideningFloatingPointBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, op1, round_mode, vl)
  // Masked:   (passthru, vector_in, vector_in/scalar_in, mask, frm, vl, policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));
  bool HasRoundModeOp =
      IsMasked ? (HasMaskedOff ? Ops.size() == 6 : Ops.size() == 5)
               : (HasMaskedOff ? Ops.size() == 5 : Ops.size() == 4);

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F =
      CGM.getIntrinsic(ID, {ResultType, Ops[1]->getType(), Ops[2]->getType(),
                            Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVIndexedSegLoadTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 5> IntrinsicTypes;

  bool NoPassthru =
      (IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) |
      (!IsMasked && (PolicyAttrs & RVV_VTA));

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 1);
  if (NoPassthru)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));
  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));

  if (IsMasked)
    IntrinsicTypes = {ResultType, Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType(), Ops[4]->getType()};
  else
    IntrinsicTypes = {ResultType, Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  llvm::Value *LoadValue = Builder.CreateCall(F, Ops, "");

  if (ReturnValue.isNull())
    return LoadValue;
  return Builder.CreateStore(LoadValue, ReturnValue.getValue());
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVIndexedSegStoreTupleBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked, unsigned SegInstSEW) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 5> IntrinsicTypes;
  // Masked
  // Builtin: (mask, ptr, index, v_tuple, vl)
  // Intrinsic: (tuple, ptr, index, mask, vl, SegInstSEW)
  // Unmasked
  // Builtin: (ptr, index, v_tuple, vl)
  // Intrinsic: (tuple, ptr, index, vl, SegInstSEW)

  if (IsMasked)
    std::swap(Ops[0], Ops[3]);
  else
    std::rotate(Ops.begin(), Ops.begin() + 2, Ops.begin() + 3);

  Ops.push_back(ConstantInt::get(Ops.back()->getType(), SegInstSEW));

  if (IsMasked)
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType(), Ops[4]->getType()};
  else
    IntrinsicTypes = {Ops[0]->getType(), Ops[1]->getType(), Ops[2]->getType(),
                      Ops[3]->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVFMABuiltin(CodeGenFunction *CGF, const CallExpr *E,
                  ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                  Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                  int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (vector_in, vector_in/scalar_in, vector_in, round_mode,
  //            vl, policy)
  // Masked:   (vector_in, vector_in/scalar_in, vector_in, mask, frm,
  //            vl, policy)

  bool HasRoundModeOp = IsMasked ? Ops.size() == 6 : Ops.size() == 5;

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F = CGM.getIntrinsic(
      ID, {ResultType, Ops[1]->getType(), Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVWideningFMABuiltin(CodeGenFunction *CGF, const CallExpr *E,
                          ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                          Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                          int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (vector_in, vector_in/scalar_in, vector_in, round_mode, vl,
  // policy) Masked:   (vector_in, vector_in/scalar_in, vector_in, mask, frm,
  // vl, policy)

  bool HasRoundModeOp = IsMasked ? Ops.size() == 6 : Ops.size() == 5;

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.begin() + 4);

  Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F =
      CGM.getIntrinsic(ID, {ResultType, Ops[1]->getType(), Ops[2]->getType(),
                            Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVFloatingUnaryBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                            ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                            Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                            int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  llvm::SmallVector<llvm::Type *, 3> IntrinsicTypes;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, round_mode, vl)
  // Masked:   (passthru, op0, mask, frm, vl, policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));
  bool HasRoundModeOp =
      IsMasked ? (HasMaskedOff ? Ops.size() == 5 : Ops.size() == 4)
               : (HasMaskedOff ? Ops.size() == 4 : Ops.size() == 3);

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  IntrinsicTypes = {ResultType, Ops.back()->getType()};
  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVFloatingConvBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                           ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                           Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                           int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, frm, vl)
  // Masked:   (passthru, op0, mask, frm, vl, policy)
  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));
  bool HasRoundModeOp =
      IsMasked ? (HasMaskedOff ? Ops.size() == 5 : Ops.size() == 4)
               : (HasMaskedOff ? Ops.size() == 4 : Ops.size() == 3);

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  if (IsMasked)
    Ops.push_back(ConstantInt::get(Ops.back()->getType(), PolicyAttrs));

  llvm::Function *F = CGM.getIntrinsic(
      ID, {ResultType, Ops[1]->getType(), Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *emitRVVFloatingReductionBuiltin(
    CodeGenFunction *CGF, const CallExpr *E, ReturnValueSlot ReturnValue,
    llvm::Type *ResultType, Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
    int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;
  // LLVM intrinsic
  // Unmasked: (passthru, op0, op1, round_mode, vl)
  // Masked:   (passthru, vector_in, vector_in/scalar_in, mask, frm, vl, policy)

  bool HasMaskedOff =
      !((IsMasked && (PolicyAttrs & RVV_VTA) && (PolicyAttrs & RVV_VMA)) ||
        (!IsMasked && PolicyAttrs & RVV_VTA));
  bool HasRoundModeOp =
      IsMasked ? (HasMaskedOff ? Ops.size() == 6 : Ops.size() == 5)
               : (HasMaskedOff ? Ops.size() == 5 : Ops.size() == 4);

  if (!HasRoundModeOp)
    Ops.insert(Ops.end() - 1,
               ConstantInt::get(Ops.back()->getType(), 7)); // frm

  if (IsMasked)
    std::rotate(Ops.begin(), Ops.begin() + 1, Ops.end() - 2);

  if (!HasMaskedOff)
    Ops.insert(Ops.begin(), llvm::PoisonValue::get(ResultType));

  llvm::Function *F = CGM.getIntrinsic(
      ID, {ResultType, Ops[1]->getType(), Ops.back()->getType()});
  return Builder.CreateCall(F, Ops, "");
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVReinterpretBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                          ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                          Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                          int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto &CGM = CGF->CGM;

  if (ResultType->isIntOrIntVectorTy(1) ||
      Ops[0]->getType()->isIntOrIntVectorTy(1)) {
    assert(isa<ScalableVectorType>(ResultType) &&
           isa<ScalableVectorType>(Ops[0]->getType()));

    LLVMContext &Context = CGM.getLLVMContext();
    ScalableVectorType *Boolean64Ty =
        ScalableVectorType::get(llvm::Type::getInt1Ty(Context), 64);

    if (ResultType->isIntOrIntVectorTy(1)) {
      // Casting from m1 vector integer -> vector boolean
      // Ex: <vscale x 8 x i8>
      //     --(bitcast)--------> <vscale x 64 x i1>
      //     --(vector_extract)-> <vscale x  8 x i1>
      llvm::Value *BitCast = Builder.CreateBitCast(Ops[0], Boolean64Ty);
      return Builder.CreateExtractVector(ResultType, BitCast,
                                         ConstantInt::get(CGF->Int64Ty, 0));
    } else {
      // Casting from vector boolean -> m1 vector integer
      // Ex: <vscale x  1 x i1>
      //       --(vector_insert)-> <vscale x 64 x i1>
      //       --(bitcast)-------> <vscale x  8 x i8>
      llvm::Value *Boolean64Val = Builder.CreateInsertVector(
          Boolean64Ty, llvm::PoisonValue::get(Boolean64Ty), Ops[0],
          ConstantInt::get(CGF->Int64Ty, 0));
      return Builder.CreateBitCast(Boolean64Val, ResultType);
    }
  }
  return Builder.CreateBitCast(Ops[0], ResultType);
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVGetBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                  ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                  Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                  int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  auto *VecTy = cast<ScalableVectorType>(ResultType);
  if (auto *OpVecTy = dyn_cast<ScalableVectorType>(Ops[0]->getType())) {
    unsigned MaxIndex =
        OpVecTy->getMinNumElements() / VecTy->getMinNumElements();
    assert(isPowerOf2_32(MaxIndex));
    // Mask to only valid indices.
    Ops[1] = Builder.CreateZExt(Ops[1], Builder.getInt64Ty());
    Ops[1] = Builder.CreateAnd(Ops[1], MaxIndex - 1);
    Ops[1] =
        Builder.CreateMul(Ops[1], ConstantInt::get(Ops[1]->getType(),
                                                   VecTy->getMinNumElements()));
    return Builder.CreateExtractVector(ResultType, Ops[0], Ops[1]);
  }

  return Builder.CreateIntrinsic(
      Intrinsic::riscv_tuple_extract, {ResultType, Ops[0]->getType()},
      {Ops[0], Builder.CreateTrunc(Ops[1], Builder.getInt32Ty())});
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVSetBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                  ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                  Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                  int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  if (auto *ResVecTy = dyn_cast<ScalableVectorType>(ResultType)) {
    auto *VecTy = cast<ScalableVectorType>(Ops[2]->getType());
    unsigned MaxIndex =
        ResVecTy->getMinNumElements() / VecTy->getMinNumElements();
    assert(isPowerOf2_32(MaxIndex));
    // Mask to only valid indices.
    Ops[1] = Builder.CreateZExt(Ops[1], Builder.getInt64Ty());
    Ops[1] = Builder.CreateAnd(Ops[1], MaxIndex - 1);
    Ops[1] =
        Builder.CreateMul(Ops[1], ConstantInt::get(Ops[1]->getType(),
                                                   VecTy->getMinNumElements()));
    return Builder.CreateInsertVector(ResultType, Ops[0], Ops[2], Ops[1]);
  }

  return Builder.CreateIntrinsic(
      Intrinsic::riscv_tuple_insert, {ResultType, Ops[2]->getType()},
      {Ops[0], Ops[2], Builder.CreateTrunc(Ops[1], Builder.getInt32Ty())});
}

static LLVM_ATTRIBUTE_NOINLINE Value *
emitRVVCreateBuiltin(CodeGenFunction *CGF, const CallExpr *E,
                     ReturnValueSlot ReturnValue, llvm::Type *ResultType,
                     Intrinsic::ID ID, SmallVectorImpl<Value *> &Ops,
                     int PolicyAttrs, bool IsMasked) {
  auto &Builder = CGF->Builder;
  llvm::Value *ReturnVector = llvm::PoisonValue::get(ResultType);
  auto *VecTy = cast<ScalableVectorType>(Ops[0]->getType());
  for (unsigned I = 0, N = Ops.size(); I < N; ++I) {
    if (isa<ScalableVectorType>(ResultType)) {
      llvm::Value *Idx = ConstantInt::get(Builder.getInt64Ty(),
                                          VecTy->getMinNumElements() * I);
      ReturnVector =
          Builder.CreateInsertVector(ResultType, ReturnVector, Ops[I], Idx);
    } else {
      llvm::Value *Idx = ConstantInt::get(Builder.getInt32Ty(), I);
      ReturnVector = Builder.CreateIntrinsic(Intrinsic::riscv_tuple_insert,
                                             {ResultType, Ops[I]->getType()},
                                             {ReturnVector, Ops[I], Idx});
    }
  }
  return ReturnVector;
}

Value *CodeGenFunction::EmitRISCVCpuInit() {
  llvm::FunctionType *FTy = llvm::FunctionType::get(VoidTy, {VoidPtrTy}, false);
  llvm::FunctionCallee Func =
      CGM.CreateRuntimeFunction(FTy, "__init_riscv_feature_bits");
  auto *CalleeGV = cast<llvm::GlobalValue>(Func.getCallee());
  CalleeGV->setDSOLocal(true);
  CalleeGV->setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
  return Builder.CreateCall(Func, {llvm::ConstantPointerNull::get(VoidPtrTy)});
}

Value *CodeGenFunction::EmitRISCVCpuSupports(const CallExpr *E) {

  const Expr *FeatureExpr = E->getArg(0)->IgnoreParenCasts();
  StringRef FeatureStr = cast<StringLiteral>(FeatureExpr)->getString();
  if (!getContext().getTargetInfo().validateCpuSupports(FeatureStr))
    return Builder.getFalse();

  return EmitRISCVCpuSupports(ArrayRef<StringRef>(FeatureStr));
}

static Value *loadRISCVFeatureBits(unsigned Index, CGBuilderTy &Builder,
                                   CodeGenModule &CGM) {
  llvm::Type *Int32Ty = Builder.getInt32Ty();
  llvm::Type *Int64Ty = Builder.getInt64Ty();
  llvm::ArrayType *ArrayOfInt64Ty =
      llvm::ArrayType::get(Int64Ty, llvm::RISCVISAInfo::FeatureBitSize);
  llvm::Type *StructTy = llvm::StructType::get(Int32Ty, ArrayOfInt64Ty);
  llvm::Constant *RISCVFeaturesBits =
      CGM.CreateRuntimeVariable(StructTy, "__riscv_feature_bits");
  cast<llvm::GlobalValue>(RISCVFeaturesBits)->setDSOLocal(true);
  Value *IndexVal = llvm::ConstantInt::get(Int32Ty, Index);
  llvm::Value *GEPIndices[] = {Builder.getInt32(0), Builder.getInt32(1),
                               IndexVal};
  Value *Ptr =
      Builder.CreateInBoundsGEP(StructTy, RISCVFeaturesBits, GEPIndices);
  Value *FeaturesBit =
      Builder.CreateAlignedLoad(Int64Ty, Ptr, CharUnits::fromQuantity(8));
  return FeaturesBit;
}

Value *CodeGenFunction::EmitRISCVCpuSupports(ArrayRef<StringRef> FeaturesStrs) {
  const unsigned RISCVFeatureLength = llvm::RISCVISAInfo::FeatureBitSize;
  uint64_t RequireBitMasks[RISCVFeatureLength] = {0};

  for (auto Feat : FeaturesStrs) {
    auto [GroupID, BitPos] = RISCVISAInfo::getRISCVFeaturesBitsInfo(Feat);

    // If there isn't BitPos for this feature, skip this version.
    // It also report the warning to user during compilation.
    if (BitPos == -1)
      return Builder.getFalse();

    RequireBitMasks[GroupID] |= (1ULL << BitPos);
  }

  Value *Result = nullptr;
  for (unsigned Idx = 0; Idx < RISCVFeatureLength; Idx++) {
    if (RequireBitMasks[Idx] == 0)
      continue;

    Value *Mask = Builder.getInt64(RequireBitMasks[Idx]);
    Value *Bitset =
        Builder.CreateAnd(loadRISCVFeatureBits(Idx, Builder, CGM), Mask);
    Value *CmpV = Builder.CreateICmpEQ(Bitset, Mask);
    Result = (!Result) ? CmpV : Builder.CreateAnd(Result, CmpV);
  }

  assert(Result && "Should have value here.");

  return Result;
}

Value *CodeGenFunction::EmitRISCVCpuIs(const CallExpr *E) {
  const Expr *CPUExpr = E->getArg(0)->IgnoreParenCasts();
  StringRef CPUStr = cast<clang::StringLiteral>(CPUExpr)->getString();
  return EmitRISCVCpuIs(CPUStr);
}

Value *CodeGenFunction::EmitRISCVCpuIs(StringRef CPUStr) {
  llvm::Type *Int32Ty = Builder.getInt32Ty();
  llvm::Type *Int64Ty = Builder.getInt64Ty();
  llvm::StructType *StructTy = llvm::StructType::get(Int32Ty, Int64Ty, Int64Ty);
  llvm::Constant *RISCVCPUModel =
      CGM.CreateRuntimeVariable(StructTy, "__riscv_cpu_model");
  cast<llvm::GlobalValue>(RISCVCPUModel)->setDSOLocal(true);

  auto loadRISCVCPUID = [&](unsigned Index) {
    Value *Ptr = Builder.CreateStructGEP(StructTy, RISCVCPUModel, Index);
    Value *CPUID = Builder.CreateAlignedLoad(StructTy->getTypeAtIndex(Index),
                                             Ptr, llvm::MaybeAlign());
    return CPUID;
  };

  const llvm::RISCV::CPUModel Model = llvm::RISCV::getCPUModel(CPUStr);

  // Compare mvendorid.
  Value *VendorID = loadRISCVCPUID(0);
  Value *Result =
      Builder.CreateICmpEQ(VendorID, Builder.getInt32(Model.MVendorID));

  // Compare marchid.
  Value *ArchID = loadRISCVCPUID(1);
  Result = Builder.CreateAnd(
      Result, Builder.CreateICmpEQ(ArchID, Builder.getInt64(Model.MArchID)));

  // Compare mimpid.
  Value *ImpID = loadRISCVCPUID(2);
  Result = Builder.CreateAnd(
      Result, Builder.CreateICmpEQ(ImpID, Builder.getInt64(Model.MImpID)));

  return Result;
}

// PULP (20/F043): the mul/mac N/RN and clip/clipu builtins, whose immediates
// GAP9 GCC checks only after optimisation (see SemaRISCV.cpp,
// getPulpDeferredImmArgStart, which must list the same builtins). Returns the
// intrinsic with immediate (ImmArg) operands, the llvm.riscv.pulp.*.deferred
// intrinsic without them, and the index of the first immediate argument; all
// arguments from that index on are immediates.
static bool getPulpDeferredImmIntrinsic(unsigned BuiltinID,
                                        Intrinsic::ID &ImmID,
                                        Intrinsic::ID &DeferredID,
                                        unsigned &FirstImm) {
  switch (BuiltinID) {
  default:
    return false;
#define PULP_DEFERRED(NAME, FIRST)                                             \
  case clang::RISCV::BI__builtin_pulp_##NAME:                                  \
    ImmID = Intrinsic::riscv_pulp_##NAME;                                      \
    DeferredID = Intrinsic::riscv_pulp_##NAME##_deferred;                      \
    FirstImm = FIRST;                                                          \
    return true;
    PULP_DEFERRED(clip, 1)
    PULP_DEFERRED(clipu, 1)
    PULP_DEFERRED(mulsN, 2)
    PULP_DEFERRED(muluN, 2)
    PULP_DEFERRED(mulhhsN, 2)
    PULP_DEFERRED(mulhhuN, 2)
    PULP_DEFERRED(mulsRN, 2)
    PULP_DEFERRED(muluRN, 2)
    PULP_DEFERRED(mulhhsRN, 2)
    PULP_DEFERRED(mulhhuRN, 2)
    PULP_DEFERRED(macsN, 3)
    PULP_DEFERRED(macuN, 3)
    PULP_DEFERRED(machhsN, 3)
    PULP_DEFERRED(machhuN, 3)
    PULP_DEFERRED(macsRN, 3)
    PULP_DEFERRED(macuRN, 3)
    PULP_DEFERRED(machhsRN, 3)
    PULP_DEFERRED(machhuRN, 3)
#undef PULP_DEFERRED
  }
}

// If every immediate argument is an integer constant expression, emit the
// ImmArg intrinsic with those constants (what the generic ClangBuiltin path
// emitted while the prototype marked them _Constant). Otherwise emit the
// deferred intrinsic with the argument values as they are; the back end
// checks them after optimisation.
Value *EmitPULPDeferredImmBuiltin(CodeGenFunction &CGF, unsigned BuiltinID,
                                  const CallExpr *E) {
  Intrinsic::ID ImmID, DeferredID;
  unsigned FirstImm;
  if (!CGF.getTarget().getTriple().isRISCV() ||
      CGF.getContext().BuiltinInfo.isAuxBuiltinID(BuiltinID) ||
      !getPulpDeferredImmIntrinsic(BuiltinID, ImmID, DeferredID, FirstImm))
    return nullptr;
  ASTContext &Ctx = CGF.getContext();
  bool AllConstant = true;
  for (unsigned I = FirstImm, N = E->getNumArgs(); I != N; ++I)
    AllConstant &= E->getArg(I)->isIntegerConstantExpr(Ctx);
  SmallVector<Value *, 5> Args;
  for (unsigned I = 0, N = E->getNumArgs(); I != N; ++I) {
    if (AllConstant && I >= FirstImm)
      Args.push_back(llvm::ConstantInt::get(
          CGF.getLLVMContext(), *E->getArg(I)->getIntegerConstantExpr(Ctx)));
    else
      Args.push_back(CGF.EmitScalarExpr(E->getArg(I)));
  }
  return CGF.Builder.CreateCall(
      CGF.CGM.getIntrinsic(AllConstant ? ImmID : DeferredID), Args);
}

// PULP: GCC's __builtin_shuffle(v, mask) / __builtin_shuffle(v1, v2, mask),
// checked in SemaRISCV.cpp. Result lane i is lane (mask[i] mod N) of v, or
// lane (mask[i] mod 2N) of the concatenation v1:v2 (N = number of lanes).
// A constant mask becomes a plain shufflevector. A run-time mask on a
// 4 x 8-bit or 2 x 16-bit vector with Xpulpv becomes pv.shuffle.{b,h} or
// pv.shuffle2.{b,h}, which read only the low 2/1 (3/2 with two vectors) bits
// of each mask lane, which is exactly GCC's modulo rule. Anything else becomes
// one extractelement/insertelement per lane.
static Value *EmitPULPBuiltinShuffle(CodeGenFunction &CGF, const CallExpr *E) {
  CGBuilderTy &Builder = CGF.Builder;
  unsigned NumArgs = E->getNumArgs();
  const Expr *MaskArg = E->getArg(NumArgs - 1);
  Value *V1 = CGF.EmitScalarExpr(E->getArg(0));
  Value *V2 = NumArgs == 3 ? CGF.EmitScalarExpr(E->getArg(1)) : nullptr;
  auto *VecTy = cast<llvm::FixedVectorType>(V1->getType());
  unsigned NumElts = VecTy->getNumElements();
  unsigned NumSrcElts = V2 ? 2 * NumElts : NumElts;

  Expr::EvalResult MaskVal;
  if (MaskArg->EvaluateAsRValue(MaskVal, CGF.getContext()) &&
      !MaskVal.HasSideEffects && MaskVal.Val.isVector()) {
    SmallVector<int, 16> Indices;
    for (unsigned I = 0; I != NumElts; ++I)
      Indices.push_back(
          MaskVal.Val.getVectorElt(I).getInt().urem(NumSrcElts));
    return Builder.CreateShuffleVector(
        V1, V2 ? V2 : llvm::PoisonValue::get(VecTy), Indices);
  }

  Value *Mask = CGF.EmitScalarExpr(MaskArg);
  unsigned EltBits = VecTy->getScalarSizeInBits();
  if (CGF.getContext().getTargetInfo().hasFeature("xpulpv") &&
      ((NumElts == 4 && EltBits == 8) || (NumElts == 2 && EltBits == 16))) {
    auto *PulpTy = llvm::FixedVectorType::get(Builder.getIntNTy(EltBits),
                                              NumElts);
    Intrinsic::ID ID;
    SmallVector<Value *, 3> Ops;
    Ops.push_back(Builder.CreateBitCast(V1, PulpTy));
    if (V2) {
      // pv.shuffle2 rD, rs1, rs2 takes lanes with the selector bit clear from
      // rD, so v1 goes in rD.
      ID = NumElts == 4 ? Intrinsic::riscv_pulp_shuffle4b
                        : Intrinsic::riscv_pulp_shuffle2h;
      Ops.push_back(Builder.CreateBitCast(V2, PulpTy));
    } else {
      ID = NumElts == 4 ? Intrinsic::riscv_pulp_shuffleb
                        : Intrinsic::riscv_pulp_shuffleh;
    }
    Ops.push_back(Builder.CreateBitCast(Mask, PulpTy));
    Value *Res = Builder.CreateCall(CGF.CGM.getIntrinsic(ID), Ops);
    return Builder.CreateBitCast(Res, VecTy);
  }

  Value *Src = V1;
  if (V2) {
    SmallVector<int, 32> Concat;
    for (unsigned I = 0; I != NumSrcElts; ++I)
      Concat.push_back(I);
    Src = Builder.CreateShuffleVector(V1, V2, Concat);
  }
  Value *Res = llvm::PoisonValue::get(VecTy);
  for (unsigned I = 0; I != NumElts; ++I) {
    // Reduce in the mask lane's own type (lanes may be wider than 32 bits),
    // then narrow to i32. If the lane cannot hold NumSrcElts, every lane value
    // is already below it (N is a power of two for GCC vectors).
    Value *Idx = Builder.CreateExtractElement(Mask, I);
    unsigned LaneBits = Idx->getType()->getIntegerBitWidth();
    if (LaneBits >= 64 || NumSrcElts < (uint64_t(1) << LaneBits))
      Idx = Builder.CreateURem(
          Idx, llvm::ConstantInt::get(Idx->getType(), NumSrcElts));
    Idx = Builder.CreateZExtOrTrunc(Idx, CGF.Int32Ty);
    Res = Builder.CreateInsertElement(Res, Builder.CreateExtractElement(Src, Idx),
                                      I);
  }
  return Res;
}

Value *CodeGenFunction::EmitRISCVBuiltinExpr(unsigned BuiltinID,
                                             const CallExpr *E,
                                             ReturnValueSlot ReturnValue) {
  if (BuiltinID == RISCV::BI__builtin_shuffle)
    return EmitPULPBuiltinShuffle(*this, E);

  // PULP/GAP9 offset stores (PMSIS GAP_WRITE, GAP_WRITE_VOL, GAP_WRITE_PTR):
  // value, base, byte offset. They write memory-mapped peripheral registers,
  // so like GAP9 GCC every call is one store that is never merged, removed or
  // reordered with other volatile accesses: a volatile store at base + offset
  // (sw/sh/sb, or p.sw/p.sh/p.sb rs2, rs3(rs1) for a register offset). The
  // llvm.riscv.pulp.* write intrinsics only write memory, and EarlyCSE merges
  // two identical ones (e.g. the DMA FIFO pushes of a 2D copy with
  // stride == length).
  {
    llvm::Type *StoreTy = nullptr;
    switch (BuiltinID) {
    case RISCV::BI__builtin_pulp_OffsetedWrite:
    case RISCV::BI__builtin_pulp_write_base_off:
    case RISCV::BI__builtin_pulp_write_base_off_v:
      StoreTy = Int32Ty;
      break;
    case RISCV::BI__builtin_pulp_OffsetedWriteHalf:
      StoreTy = Int16Ty;
      break;
    case RISCV::BI__builtin_pulp_OffsetedWriteByte:
      StoreTy = Int8Ty;
      break;
    case RISCV::BI__builtin_pulp_OffsetedWritePtr:
      StoreTy = Builder.getPtrTy();
      break;
    default:
      break;
    }
    if (StoreTy) {
      Value *Val = EmitScalarExpr(E->getArg(0));
      Value *Base = EmitScalarExpr(E->getArg(1));
      Value *Off = EmitScalarExpr(E->getArg(2));
      if (StoreTy->isIntegerTy())
        Val = Builder.CreateTrunc(Val, StoreTy);
      Value *Addr = Builder.CreateGEP(Int8Ty, Base, Off);
      // The void store is the result: a null Value means unsupported.
      return Builder.CreateAlignedStore(
          Val, Addr, CGM.getDataLayout().getABITypeAlign(StoreTy),
          /*isVolatile=*/true);
    }
  }

  // GAP9 half-precision absolute value (task 20/F041): clear the sign bit of
  // each 16-bit lane and nothing else (GCC: fabs.h, fabs.ah, vfabs.h,
  // vfabs.ah; no FP exception, NaN payloads kept).
  //  - f16abs: generic llvm.fabs.f16, selected as fabs.h (Zhinx).
  //  - f16abs2: the pair is one 32-bit register; AND it with 0x7fff7fff
  //    (bits 15 and 31 are the two sign bits). InstCombine may refold this
  //    into llvm.fabs.f16 on an extracted lane, which is fine (fabs.h).
  //  - f16altabs, f16altabs2: p.bclr of bit 15 (and of bit 31 for the pair)
  //    through the Xpulpv bclr intrinsic, which InstCombine cannot see
  //    through. Never llvm.fabs.bf16 nor a plain AND (InstCombine narrows an
  //    AND on an extracted lane to i16 and turns it into llvm.fabs.bf16):
  //    LLVM 20 legalizes a bfloat fabs through float and __truncsfbf2, which
  //    quiets signalling NaNs and is missing from GAP9's libgcc (fixed
  //    upstream after LLVM 20 by 11571a005a38).
  switch (BuiltinID) {
  case RISCV::BI__builtin_pulp_f16abs:
    return emitBuiltinWithOneOverloadedType<1>(*this, E, Intrinsic::fabs);
  case RISCV::BI__builtin_pulp_f16abs2: {
    Value *Pair = Builder.CreateBitCast(EmitScalarExpr(E->getArg(0)), Int32Ty);
    Value *Abs = Builder.CreateAnd(Pair, Builder.getInt32(0x7fff7fff));
    return Builder.CreateBitCast(Abs, ConvertType(E->getType()));
  }
  case RISCV::BI__builtin_pulp_f16altabs2: {
    Function *BClr = CGM.getIntrinsic(Intrinsic::riscv_pulp_bclr);
    Value *Pair = Builder.CreateBitCast(EmitScalarExpr(E->getArg(0)), Int32Ty);
    Value *Lo = Builder.CreateCall(BClr, {Pair, Builder.getInt32(0xffff7fff)});
    Value *Abs = Builder.CreateCall(BClr, {Lo, Builder.getInt32(0x7fffffff)});
    return Builder.CreateBitCast(Abs, ConvertType(E->getType()));
  }
  case RISCV::BI__builtin_pulp_f16altabs: {
    Value *Bits = Builder.CreateBitCast(EmitScalarExpr(E->getArg(0)), Int16Ty);
    Value *Abs = Builder.CreateCall(
        CGM.getIntrinsic(Intrinsic::riscv_pulp_bclr),
        {Builder.CreateZExt(Bits, Int32Ty), Builder.getInt32(0xffff7fff)});
    return Builder.CreateBitCast(Builder.CreateTrunc(Abs, Int16Ty),
                                 ConvertType(E->getType()));
  }
  // GAP9 packed half <-> packed short conversions (task 20/F049): GCC's
  // vfcvt.x.h, vfcvt.xu.h, vfcvt.h.x, vfcvt.h.xu, per lane, rounding with
  // frm. Generic IR, so they work before native vfcvt selection exists:
  //  - to int: llvm.rint (frm; the default environment is round to nearest
  //    even), then the saturating llvm.fpto[su]i.sat, whose NaN result (0) is
  //    replaced by the instruction's (32767 / 65535).
  //  - to half: sitofp / uitofp of the 16-bit lanes.
  case RISCV::BI__builtin_pulp_v2hftov2hi:
  case RISCV::BI__builtin_pulp_v2hftov2hi_u: {
    bool IsSigned = BuiltinID == RISCV::BI__builtin_pulp_v2hftov2hi;
    Value *X = EmitScalarExpr(E->getArg(0));
    llvm::Type *ResTy = ConvertType(E->getType());
    Value *R = Builder.CreateUnaryIntrinsic(Intrinsic::rint, X);
    Value *Sat = Builder.CreateIntrinsic(
        IsSigned ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat,
        {ResTy, X->getType()}, {R});
    Value *IsNaN = Builder.CreateFCmpUNO(X, X);
    Value *NaNRes = llvm::ConstantInt::get(
        ResTy, IsSigned ? APInt::getSignedMaxValue(16) : APInt::getMaxValue(16));
    return Builder.CreateSelect(IsNaN, NaNRes, Sat);
  }
  case RISCV::BI__builtin_pulp_v2hitov2hf:
    return Builder.CreateSIToFP(EmitScalarExpr(E->getArg(0)),
                                ConvertType(E->getType()));
  case RISCV::BI__builtin_pulp_v2hitov2hf_u:
    return Builder.CreateUIToFP(EmitScalarExpr(E->getArg(0)),
                                ConvertType(E->getType()));
  default:
    break;
  }

  if (BuiltinID == Builtin::BI__builtin_cpu_supports)
    return EmitRISCVCpuSupports(E);
  if (BuiltinID == Builtin::BI__builtin_cpu_init)
    return EmitRISCVCpuInit();
  if (BuiltinID == Builtin::BI__builtin_cpu_is)
    return EmitRISCVCpuIs(E);

  SmallVector<Value *, 4> Ops;
  llvm::Type *ResultType = ConvertType(E->getType());

  // Find out if any arguments are required to be integer constant expressions.
  unsigned ICEArguments = 0;
  ASTContext::GetBuiltinTypeError Error;
  getContext().GetBuiltinType(BuiltinID, Error, &ICEArguments);
  if (Error == ASTContext::GE_Missing_type) {
    // Vector intrinsics don't have a type string.
    assert(BuiltinID >= clang::RISCV::FirstRVVBuiltin &&
           BuiltinID <= clang::RISCV::LastRVVBuiltin);
    ICEArguments = 0;
    if (BuiltinID == RISCVVector::BI__builtin_rvv_vget_v ||
        BuiltinID == RISCVVector::BI__builtin_rvv_vset_v)
      ICEArguments = 1 << 1;
  } else {
    assert(Error == ASTContext::GE_None && "Unexpected error");
  }

  if (BuiltinID == RISCV::BI__builtin_riscv_ntl_load)
    ICEArguments |= (1 << 1);
  if (BuiltinID == RISCV::BI__builtin_riscv_ntl_store)
    ICEArguments |= (1 << 2);

  for (unsigned i = 0, e = E->getNumArgs(); i != e; i++) {
    // Handle aggregate argument, namely RVV tuple types in segment load/store
    if (hasAggregateEvaluationKind(E->getArg(i)->getType())) {
      LValue L = EmitAggExprToLValue(E->getArg(i));
      llvm::Value *AggValue = Builder.CreateLoad(L.getAddress());
      Ops.push_back(AggValue);
      continue;
    }
    Ops.push_back(EmitScalarOrConstFoldImmArg(ICEArguments, i, E));
  }

  Intrinsic::ID ID = Intrinsic::not_intrinsic;
  int PolicyAttrs = 0;
  bool IsMasked = false;
  // This is used by segment load/store to determine it's llvm type.
  unsigned SegInstSEW = 8;
  // This is used by XSfmm.
  unsigned TWiden = 0;

  // Required for overloaded intrinsics.
  llvm::SmallVector<llvm::Type *, 2> IntrinsicTypes;
  switch (BuiltinID) {
  default: llvm_unreachable("unexpected builtin ID");
  case RISCV::BI__builtin_riscv_orc_b_32:
  case RISCV::BI__builtin_riscv_orc_b_64:
  case RISCV::BI__builtin_riscv_clmul_32:
  case RISCV::BI__builtin_riscv_clmul_64:
  case RISCV::BI__builtin_riscv_clmulh_32:
  case RISCV::BI__builtin_riscv_clmulh_64:
  case RISCV::BI__builtin_riscv_clmulr_32:
  case RISCV::BI__builtin_riscv_clmulr_64:
  case RISCV::BI__builtin_riscv_xperm4_32:
  case RISCV::BI__builtin_riscv_xperm4_64:
  case RISCV::BI__builtin_riscv_xperm8_32:
  case RISCV::BI__builtin_riscv_xperm8_64:
  case RISCV::BI__builtin_riscv_brev8_32:
  case RISCV::BI__builtin_riscv_brev8_64:
  case RISCV::BI__builtin_riscv_zip_32:
  case RISCV::BI__builtin_riscv_unzip_32: {
    switch (BuiltinID) {
    default: llvm_unreachable("unexpected builtin ID");
    // Zbb
    case RISCV::BI__builtin_riscv_orc_b_32:
    case RISCV::BI__builtin_riscv_orc_b_64:
      ID = Intrinsic::riscv_orc_b;
      break;

    // Zbc
    case RISCV::BI__builtin_riscv_clmul_32:
    case RISCV::BI__builtin_riscv_clmul_64:
      ID = Intrinsic::clmul;
      break;
    case RISCV::BI__builtin_riscv_clmulh_32:
    case RISCV::BI__builtin_riscv_clmulh_64:
      ID = Intrinsic::riscv_clmulh;
      break;
    case RISCV::BI__builtin_riscv_clmulr_32:
    case RISCV::BI__builtin_riscv_clmulr_64:
      ID = Intrinsic::riscv_clmulr;
      break;

    // Zbkx
    case RISCV::BI__builtin_riscv_xperm8_32:
    case RISCV::BI__builtin_riscv_xperm8_64:
      ID = Intrinsic::riscv_xperm8;
      break;
    case RISCV::BI__builtin_riscv_xperm4_32:
    case RISCV::BI__builtin_riscv_xperm4_64:
      ID = Intrinsic::riscv_xperm4;
      break;

    // Zbkb
    case RISCV::BI__builtin_riscv_brev8_32:
    case RISCV::BI__builtin_riscv_brev8_64:
      ID = Intrinsic::riscv_brev8;
      break;
    case RISCV::BI__builtin_riscv_zip_32:
      ID = Intrinsic::riscv_zip;
      break;
    case RISCV::BI__builtin_riscv_unzip_32:
      ID = Intrinsic::riscv_unzip;
      break;
    }

    IntrinsicTypes = {ResultType};
    break;
  }

  // Packed Averaging Addition and Subtraction
  case RISCV::BI__builtin_riscv_paadd_i8x4:
  case RISCV::BI__builtin_riscv_paadd_i16x2:
  case RISCV::BI__builtin_riscv_paadd_i8x8:
  case RISCV::BI__builtin_riscv_paadd_i16x4:
  case RISCV::BI__builtin_riscv_paadd_i32x2:
  case RISCV::BI__builtin_riscv_paaddu_u8x4:
  case RISCV::BI__builtin_riscv_paaddu_u16x2:
  case RISCV::BI__builtin_riscv_paaddu_u8x8:
  case RISCV::BI__builtin_riscv_paaddu_u16x4:
  case RISCV::BI__builtin_riscv_paaddu_u32x2:
  case RISCV::BI__builtin_riscv_pasub_i8x4:
  case RISCV::BI__builtin_riscv_pasub_i16x2:
  case RISCV::BI__builtin_riscv_pasub_i8x8:
  case RISCV::BI__builtin_riscv_pasub_i16x4:
  case RISCV::BI__builtin_riscv_pasub_i32x2:
  case RISCV::BI__builtin_riscv_pasubu_u8x4:
  case RISCV::BI__builtin_riscv_pasubu_u16x2:
  case RISCV::BI__builtin_riscv_pasubu_u8x8:
  case RISCV::BI__builtin_riscv_pasubu_u16x4:
  case RISCV::BI__builtin_riscv_pasubu_u32x2:
  // Packed Absolute Value and Absolute Difference
  case RISCV::BI__builtin_riscv_pabd_i8x4:
  case RISCV::BI__builtin_riscv_pabd_i16x2:
  case RISCV::BI__builtin_riscv_pabd_i8x8:
  case RISCV::BI__builtin_riscv_pabd_i16x4:
  case RISCV::BI__builtin_riscv_pabdu_u8x4:
  case RISCV::BI__builtin_riscv_pabdu_u16x2:
  case RISCV::BI__builtin_riscv_pabdu_u8x8:
  case RISCV::BI__builtin_riscv_pabdu_u16x4: {
    switch (BuiltinID) {
    default:
      llvm_unreachable("unexpected builtin ID");
    case RISCV::BI__builtin_riscv_paadd_i8x4:
    case RISCV::BI__builtin_riscv_paadd_i16x2:
    case RISCV::BI__builtin_riscv_paadd_i8x8:
    case RISCV::BI__builtin_riscv_paadd_i16x4:
    case RISCV::BI__builtin_riscv_paadd_i32x2:
      ID = Intrinsic::riscv_paadd;
      break;
    case RISCV::BI__builtin_riscv_paaddu_u8x4:
    case RISCV::BI__builtin_riscv_paaddu_u16x2:
    case RISCV::BI__builtin_riscv_paaddu_u8x8:
    case RISCV::BI__builtin_riscv_paaddu_u16x4:
    case RISCV::BI__builtin_riscv_paaddu_u32x2:
      ID = Intrinsic::riscv_paaddu;
      break;
    case RISCV::BI__builtin_riscv_pasub_i8x4:
    case RISCV::BI__builtin_riscv_pasub_i16x2:
    case RISCV::BI__builtin_riscv_pasub_i8x8:
    case RISCV::BI__builtin_riscv_pasub_i16x4:
    case RISCV::BI__builtin_riscv_pasub_i32x2:
      ID = Intrinsic::riscv_pasub;
      break;
    case RISCV::BI__builtin_riscv_pasubu_u8x4:
    case RISCV::BI__builtin_riscv_pasubu_u16x2:
    case RISCV::BI__builtin_riscv_pasubu_u8x8:
    case RISCV::BI__builtin_riscv_pasubu_u16x4:
    case RISCV::BI__builtin_riscv_pasubu_u32x2:
      ID = Intrinsic::riscv_pasubu;
      break;
    case RISCV::BI__builtin_riscv_pabd_i8x4:
    case RISCV::BI__builtin_riscv_pabd_i16x2:
    case RISCV::BI__builtin_riscv_pabd_i8x8:
    case RISCV::BI__builtin_riscv_pabd_i16x4:
      ID = Intrinsic::riscv_pabd;
      break;
    case RISCV::BI__builtin_riscv_pabdu_u8x4:
    case RISCV::BI__builtin_riscv_pabdu_u16x2:
    case RISCV::BI__builtin_riscv_pabdu_u8x8:
    case RISCV::BI__builtin_riscv_pabdu_u16x4:
      ID = Intrinsic::riscv_pabdu;
      break;
    }

    IntrinsicTypes = {ResultType};
    break;
  }

  // Zk builtins

  // Zknh
  case RISCV::BI__builtin_riscv_sha256sig0:
    ID = Intrinsic::riscv_sha256sig0;
    break;
  case RISCV::BI__builtin_riscv_sha256sig1:
    ID = Intrinsic::riscv_sha256sig1;
    break;
  case RISCV::BI__builtin_riscv_sha256sum0:
    ID = Intrinsic::riscv_sha256sum0;
    break;
  case RISCV::BI__builtin_riscv_sha256sum1:
    ID = Intrinsic::riscv_sha256sum1;
    break;

  // Zksed
  case RISCV::BI__builtin_riscv_sm4ks:
    ID = Intrinsic::riscv_sm4ks;
    break;
  case RISCV::BI__builtin_riscv_sm4ed:
    ID = Intrinsic::riscv_sm4ed;
    break;

  // Zksh
  case RISCV::BI__builtin_riscv_sm3p0:
    ID = Intrinsic::riscv_sm3p0;
    break;
  case RISCV::BI__builtin_riscv_sm3p1:
    ID = Intrinsic::riscv_sm3p1;
    break;

  case RISCV::BI__builtin_riscv_clz_32:
  case RISCV::BI__builtin_riscv_clz_64: {
    Function *F = CGM.getIntrinsic(Intrinsic::ctlz, Ops[0]->getType());
    Value *Result = Builder.CreateCall(F, {Ops[0], Builder.getInt1(false)});
    if (Result->getType() != ResultType)
      Result =
          Builder.CreateIntCast(Result, ResultType, /*isSigned*/ false, "cast");
    return Result;
  }
  case RISCV::BI__builtin_riscv_ctz_32:
  case RISCV::BI__builtin_riscv_ctz_64: {
    Function *F = CGM.getIntrinsic(Intrinsic::cttz, Ops[0]->getType());
    Value *Result = Builder.CreateCall(F, {Ops[0], Builder.getInt1(false)});
    if (Result->getType() != ResultType)
      Result =
          Builder.CreateIntCast(Result, ResultType, /*isSigned*/ false, "cast");
    return Result;
  }

  // Zihintntl
  case RISCV::BI__builtin_riscv_ntl_load: {
    llvm::Type *ResTy = ConvertType(E->getType());
    unsigned DomainVal = 5; // Default __RISCV_NTLH_ALL
    if (Ops.size() == 2)
      DomainVal = cast<ConstantInt>(Ops[1])->getZExtValue();

    llvm::MDNode *RISCVDomainNode = llvm::MDNode::get(
        getLLVMContext(),
        llvm::ConstantAsMetadata::get(Builder.getInt32(DomainVal)));
    llvm::MDNode *NontemporalNode = llvm::MDNode::get(
        getLLVMContext(), llvm::ConstantAsMetadata::get(Builder.getInt32(1)));

    int Width;
    if(ResTy->isScalableTy()) {
      const ScalableVectorType *SVTy = cast<ScalableVectorType>(ResTy);
      llvm::Type *ScalarTy = ResTy->getScalarType();
      Width = ScalarTy->getPrimitiveSizeInBits() *
              SVTy->getElementCount().getKnownMinValue();
    } else
      Width = ResTy->getPrimitiveSizeInBits();
    LoadInst *Load = Builder.CreateLoad(
        Address(Ops[0], ResTy, CharUnits::fromQuantity(Width / 8)));

    Load->setMetadata(llvm::LLVMContext::MD_nontemporal, NontemporalNode);
    Load->setMetadata(CGM.getModule().getMDKindID("riscv-nontemporal-domain"),
                      RISCVDomainNode);

    return Load;
  }
  case RISCV::BI__builtin_riscv_ntl_store: {
    unsigned DomainVal = 5; // Default __RISCV_NTLH_ALL
    if (Ops.size() == 3)
      DomainVal = cast<ConstantInt>(Ops[2])->getZExtValue();

    llvm::MDNode *RISCVDomainNode = llvm::MDNode::get(
        getLLVMContext(),
        llvm::ConstantAsMetadata::get(Builder.getInt32(DomainVal)));
    llvm::MDNode *NontemporalNode = llvm::MDNode::get(
        getLLVMContext(), llvm::ConstantAsMetadata::get(Builder.getInt32(1)));

    StoreInst *Store = Builder.CreateDefaultAlignedStore(Ops[1], Ops[0]);
    Store->setMetadata(llvm::LLVMContext::MD_nontemporal, NontemporalNode);
    Store->setMetadata(CGM.getModule().getMDKindID("riscv-nontemporal-domain"),
                       RISCVDomainNode);

    return Store;
  }
  // Zihintpause
  case RISCV::BI__builtin_riscv_pause: {
    llvm::Function *Fn = CGM.getIntrinsic(llvm::Intrinsic::riscv_pause);
    return Builder.CreateCall(Fn, {});
  }

  // XCValu
  case RISCV::BI__builtin_riscv_cv_alu_addN:
    ID = Intrinsic::riscv_cv_alu_addN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_addRN:
    ID = Intrinsic::riscv_cv_alu_addRN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_adduN:
    ID = Intrinsic::riscv_cv_alu_adduN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_adduRN:
    ID = Intrinsic::riscv_cv_alu_adduRN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_clip:
    ID = Intrinsic::riscv_cv_alu_clip;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_clipu:
    ID = Intrinsic::riscv_cv_alu_clipu;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_extbs:
    return Builder.CreateSExt(Builder.CreateTrunc(Ops[0], Int8Ty), Int32Ty,
                              "extbs");
  case RISCV::BI__builtin_riscv_cv_alu_extbz:
    return Builder.CreateZExt(Builder.CreateTrunc(Ops[0], Int8Ty), Int32Ty,
                              "extbz");
  case RISCV::BI__builtin_riscv_cv_alu_exths:
    return Builder.CreateSExt(Builder.CreateTrunc(Ops[0], Int16Ty), Int32Ty,
                              "exths");
  case RISCV::BI__builtin_riscv_cv_alu_exthz:
    return Builder.CreateZExt(Builder.CreateTrunc(Ops[0], Int16Ty), Int32Ty,
                              "exthz");
  case RISCV::BI__builtin_riscv_cv_alu_sle:
    return Builder.CreateZExt(Builder.CreateICmpSLE(Ops[0], Ops[1]), Int32Ty,
                              "sle");
  case RISCV::BI__builtin_riscv_cv_alu_sleu:
    return Builder.CreateZExt(Builder.CreateICmpULE(Ops[0], Ops[1]), Int32Ty,
                              "sleu");
  case RISCV::BI__builtin_riscv_cv_alu_subN:
    ID = Intrinsic::riscv_cv_alu_subN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_subRN:
    ID = Intrinsic::riscv_cv_alu_subRN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_subuN:
    ID = Intrinsic::riscv_cv_alu_subuN;
    break;
  case RISCV::BI__builtin_riscv_cv_alu_subuRN:
    ID = Intrinsic::riscv_cv_alu_subuRN;
    break;

  // XCVbitmanip
  case RISCV::BI__builtin_riscv_cv_bitmanip_extract:
    ID = Intrinsic::riscv_cv_bitmanip_extract;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_extractu:
    ID = Intrinsic::riscv_cv_bitmanip_extractu;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_bclr:
    ID = Intrinsic::riscv_cv_bitmanip_bclr;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_bset:
    ID = Intrinsic::riscv_cv_bitmanip_bset;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_insert:
    ID = Intrinsic::riscv_cv_bitmanip_insert;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_clb:
    ID = Intrinsic::riscv_cv_bitmanip_clb;
    break;
  case RISCV::BI__builtin_riscv_cv_bitmanip_bitrev:
    ID = Intrinsic::riscv_cv_bitmanip_bitrev;
    break;

  // XCVelw
  case RISCV::BI__builtin_riscv_cv_elw_elw: {
    // cv.elw rd, imm(rs1) — load word with event wait
    // Emit as a volatile load from the memory-mapped address
    // The builtin takes a pointer; emit as intrinsic call
    ID = Intrinsic::riscv_cv_elw_elw;
    break;
  }

  // XCVmac
  case RISCV::BI__builtin_riscv_cv_mac_mac:
    ID = Intrinsic::riscv_cv_mac_mac;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_msu:
    ID = Intrinsic::riscv_cv_mac_msu;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_muluN:
    ID = Intrinsic::riscv_cv_mac_muluN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulhhuN:
    ID = Intrinsic::riscv_cv_mac_mulhhuN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulsN:
    ID = Intrinsic::riscv_cv_mac_mulsN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulhhsN:
    ID = Intrinsic::riscv_cv_mac_mulhhsN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_muluRN:
    ID = Intrinsic::riscv_cv_mac_muluRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulhhuRN:
    ID = Intrinsic::riscv_cv_mac_mulhhuRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulsRN:
    ID = Intrinsic::riscv_cv_mac_mulsRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_mulhhsRN:
    ID = Intrinsic::riscv_cv_mac_mulhhsRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_macuN:
    ID = Intrinsic::riscv_cv_mac_macuN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_machhuN:
    ID = Intrinsic::riscv_cv_mac_machhuN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_macsN:
    ID = Intrinsic::riscv_cv_mac_macsN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_machhsN:
    ID = Intrinsic::riscv_cv_mac_machhsN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_macuRN:
    ID = Intrinsic::riscv_cv_mac_macuRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_machhuRN:
    ID = Intrinsic::riscv_cv_mac_machhuRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_macsRN:
    ID = Intrinsic::riscv_cv_mac_macsRN;
    break;
  case RISCV::BI__builtin_riscv_cv_mac_machhsRN:
    ID = Intrinsic::riscv_cv_mac_machhsRN;
    break;

  // XCVsimd - ADD/SUB
  case RISCV::BI__builtin_riscv_cv_simd_add_h:
    ID = Intrinsic::riscv_cv_simd_add_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_add_b:
    ID = Intrinsic::riscv_cv_simd_add_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_add_sc_h:
    ID = Intrinsic::riscv_cv_simd_add_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_add_sc_b:
    ID = Intrinsic::riscv_cv_simd_add_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sub_h:
    ID = Intrinsic::riscv_cv_simd_sub_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sub_b:
    ID = Intrinsic::riscv_cv_simd_sub_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sub_sc_h:
    ID = Intrinsic::riscv_cv_simd_sub_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sub_sc_b:
    ID = Intrinsic::riscv_cv_simd_sub_sc_b;
    break;

  // XCVsimd - AVG (signed)
  case RISCV::BI__builtin_riscv_cv_simd_avg_h:
    ID = Intrinsic::riscv_cv_simd_avg_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avg_b:
    ID = Intrinsic::riscv_cv_simd_avg_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avg_sc_h:
    ID = Intrinsic::riscv_cv_simd_avg_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avg_sc_b:
    ID = Intrinsic::riscv_cv_simd_avg_sc_b;
    break;

  // XCVsimd - AVGU (unsigned)
  case RISCV::BI__builtin_riscv_cv_simd_avgu_h:
    ID = Intrinsic::riscv_cv_simd_avgu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avgu_b:
    ID = Intrinsic::riscv_cv_simd_avgu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avgu_sc_h:
    ID = Intrinsic::riscv_cv_simd_avgu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_avgu_sc_b:
    ID = Intrinsic::riscv_cv_simd_avgu_sc_b;
    break;

  // XCVsimd - MIN / MINU / MAX / MAXU
  case RISCV::BI__builtin_riscv_cv_simd_min_h:
    ID = Intrinsic::riscv_cv_simd_min_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_min_b:
    ID = Intrinsic::riscv_cv_simd_min_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_min_sc_h:
    ID = Intrinsic::riscv_cv_simd_min_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_min_sc_b:
    ID = Intrinsic::riscv_cv_simd_min_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_minu_h:
    ID = Intrinsic::riscv_cv_simd_minu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_minu_b:
    ID = Intrinsic::riscv_cv_simd_minu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_minu_sc_h:
    ID = Intrinsic::riscv_cv_simd_minu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_minu_sc_b:
    ID = Intrinsic::riscv_cv_simd_minu_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_max_h:
    ID = Intrinsic::riscv_cv_simd_max_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_max_b:
    ID = Intrinsic::riscv_cv_simd_max_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_max_sc_h:
    ID = Intrinsic::riscv_cv_simd_max_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_max_sc_b:
    ID = Intrinsic::riscv_cv_simd_max_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_maxu_h:
    ID = Intrinsic::riscv_cv_simd_maxu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_maxu_b:
    ID = Intrinsic::riscv_cv_simd_maxu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_maxu_sc_h:
    ID = Intrinsic::riscv_cv_simd_maxu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_maxu_sc_b:
    ID = Intrinsic::riscv_cv_simd_maxu_sc_b;
    break;

  // XCVsimd - SRL / SRA / SLL (shifts — immediate versions take uimm6)
  case RISCV::BI__builtin_riscv_cv_simd_srl_h:
    ID = Intrinsic::riscv_cv_simd_srl_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_srl_b:
    ID = Intrinsic::riscv_cv_simd_srl_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_srl_sc_h:
    ID = Intrinsic::riscv_cv_simd_srl_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_srl_sc_b:
    ID = Intrinsic::riscv_cv_simd_srl_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sra_h:
    ID = Intrinsic::riscv_cv_simd_sra_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sra_b:
    ID = Intrinsic::riscv_cv_simd_sra_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sra_sc_h:
    ID = Intrinsic::riscv_cv_simd_sra_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sra_sc_b:
    ID = Intrinsic::riscv_cv_simd_sra_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sll_h:
    ID = Intrinsic::riscv_cv_simd_sll_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sll_b:
    ID = Intrinsic::riscv_cv_simd_sll_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sll_sc_h:
    ID = Intrinsic::riscv_cv_simd_sll_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sll_sc_b:
    ID = Intrinsic::riscv_cv_simd_sll_sc_b;
    break;

  // XCVsimd - OR / XOR / AND
  case RISCV::BI__builtin_riscv_cv_simd_or_h:
    ID = Intrinsic::riscv_cv_simd_or_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_or_b:
    ID = Intrinsic::riscv_cv_simd_or_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_or_sc_h:
    ID = Intrinsic::riscv_cv_simd_or_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_or_sc_b:
    ID = Intrinsic::riscv_cv_simd_or_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_xor_h:
    ID = Intrinsic::riscv_cv_simd_xor_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_xor_b:
    ID = Intrinsic::riscv_cv_simd_xor_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_xor_sc_h:
    ID = Intrinsic::riscv_cv_simd_xor_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_xor_sc_b:
    ID = Intrinsic::riscv_cv_simd_xor_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_and_h:
    ID = Intrinsic::riscv_cv_simd_and_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_and_b:
    ID = Intrinsic::riscv_cv_simd_and_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_and_sc_h:
    ID = Intrinsic::riscv_cv_simd_and_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_and_sc_b:
    ID = Intrinsic::riscv_cv_simd_and_sc_b;
    break;

  // XCVsimd - ABS
  case RISCV::BI__builtin_riscv_cv_simd_abs_h:
    ID = Intrinsic::riscv_cv_simd_abs_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_abs_b:
    ID = Intrinsic::riscv_cv_simd_abs_b;
    break;

  // XCVsimd - DOT PRODUCTS
  case RISCV::BI__builtin_riscv_cv_simd_dotup_h:
    ID = Intrinsic::riscv_cv_simd_dotup_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotup_b:
    ID = Intrinsic::riscv_cv_simd_dotup_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotup_sc_h:
    ID = Intrinsic::riscv_cv_simd_dotup_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotup_sc_b:
    ID = Intrinsic::riscv_cv_simd_dotup_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotusp_h:
    ID = Intrinsic::riscv_cv_simd_dotusp_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotusp_b:
    ID = Intrinsic::riscv_cv_simd_dotusp_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotusp_sc_h:
    ID = Intrinsic::riscv_cv_simd_dotusp_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotusp_sc_b:
    ID = Intrinsic::riscv_cv_simd_dotusp_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotsp_h:
    ID = Intrinsic::riscv_cv_simd_dotsp_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotsp_b:
    ID = Intrinsic::riscv_cv_simd_dotsp_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotsp_sc_h:
    ID = Intrinsic::riscv_cv_simd_dotsp_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_dotsp_sc_b:
    ID = Intrinsic::riscv_cv_simd_dotsp_sc_b;
    break;

  // XCVsimd - SDOT (accumulating dot products — rd is both input and output)
  case RISCV::BI__builtin_riscv_cv_simd_sdotup_h:
    ID = Intrinsic::riscv_cv_simd_sdotup_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotup_b:
    ID = Intrinsic::riscv_cv_simd_sdotup_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotup_sc_h:
    ID = Intrinsic::riscv_cv_simd_sdotup_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotup_sc_b:
    ID = Intrinsic::riscv_cv_simd_sdotup_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotusp_h:
    ID = Intrinsic::riscv_cv_simd_sdotusp_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotusp_b:
    ID = Intrinsic::riscv_cv_simd_sdotusp_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotusp_sc_h:
    ID = Intrinsic::riscv_cv_simd_sdotusp_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotusp_sc_b:
    ID = Intrinsic::riscv_cv_simd_sdotusp_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotsp_h:
    ID = Intrinsic::riscv_cv_simd_sdotsp_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotsp_b:
    ID = Intrinsic::riscv_cv_simd_sdotsp_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotsp_sc_h:
    ID = Intrinsic::riscv_cv_simd_sdotsp_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_sdotsp_sc_b:
    ID = Intrinsic::riscv_cv_simd_sdotsp_sc_b;
    break;

  // XCVsimd - EXTRACT / INSERT
  case RISCV::BI__builtin_riscv_cv_simd_extract_h:
    ID = Intrinsic::riscv_cv_simd_extract_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_extract_b:
    ID = Intrinsic::riscv_cv_simd_extract_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_extractu_h:
    ID = Intrinsic::riscv_cv_simd_extractu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_extractu_b:
    ID = Intrinsic::riscv_cv_simd_extractu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_insert_h:
    ID = Intrinsic::riscv_cv_simd_insert_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_insert_b:
    ID = Intrinsic::riscv_cv_simd_insert_b;
    break;

  // XCVsimd - SHUFFLE / SHUFFLE2
  case RISCV::BI__builtin_riscv_cv_simd_shuffle_h:
    ID = Intrinsic::riscv_cv_simd_shuffle_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_shuffle_b:
    ID = Intrinsic::riscv_cv_simd_shuffle_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_shuffle_sci_h:
    ID = Intrinsic::riscv_cv_simd_shuffle_sci_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_shuffle_sci_b:
    ID = Intrinsic::riscv_cv_simd_shuffle_sci_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_shuffle2_h:
    ID = Intrinsic::riscv_cv_simd_shuffle2_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_shuffle2_b:
    ID = Intrinsic::riscv_cv_simd_shuffle2_b;
    break;

  // XCVsimd - PACK
  case RISCV::BI__builtin_riscv_cv_simd_packhi_h:
    ID = Intrinsic::riscv_cv_simd_packhi_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_packlo_h:
    ID = Intrinsic::riscv_cv_simd_packlo_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_packhi_b:
    ID = Intrinsic::riscv_cv_simd_packhi_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_packlo_b:
    ID = Intrinsic::riscv_cv_simd_packlo_b;
    break;

  // XCVsimd - COMPARE (result is mask in packed reg)
  case RISCV::BI__builtin_riscv_cv_simd_cmpeq_h:
    ID = Intrinsic::riscv_cv_simd_cmpeq_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpeq_b:
    ID = Intrinsic::riscv_cv_simd_cmpeq_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpeq_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpeq_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpeq_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpeq_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpne_h:
    ID = Intrinsic::riscv_cv_simd_cmpne_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpne_b:
    ID = Intrinsic::riscv_cv_simd_cmpne_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpne_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpne_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpne_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpne_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgt_h:
    ID = Intrinsic::riscv_cv_simd_cmpgt_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgt_b:
    ID = Intrinsic::riscv_cv_simd_cmpgt_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgt_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpgt_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgt_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpgt_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpge_h:
    ID = Intrinsic::riscv_cv_simd_cmpge_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpge_b:
    ID = Intrinsic::riscv_cv_simd_cmpge_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpge_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpge_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpge_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpge_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmplt_h:
    ID = Intrinsic::riscv_cv_simd_cmplt_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmplt_b:
    ID = Intrinsic::riscv_cv_simd_cmplt_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmplt_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmplt_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmplt_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmplt_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmple_h:
    ID = Intrinsic::riscv_cv_simd_cmple_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmple_b:
    ID = Intrinsic::riscv_cv_simd_cmple_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmple_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmple_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmple_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmple_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgtu_h:
    ID = Intrinsic::riscv_cv_simd_cmpgtu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgtu_b:
    ID = Intrinsic::riscv_cv_simd_cmpgtu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgtu_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpgtu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgtu_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpgtu_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgeu_h:
    ID = Intrinsic::riscv_cv_simd_cmpgeu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgeu_b:
    ID = Intrinsic::riscv_cv_simd_cmpgeu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgeu_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpgeu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpgeu_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpgeu_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpltu_h:
    ID = Intrinsic::riscv_cv_simd_cmpltu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpltu_b:
    ID = Intrinsic::riscv_cv_simd_cmpltu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpltu_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpltu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpltu_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpltu_sc_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpleu_h:
    ID = Intrinsic::riscv_cv_simd_cmpleu_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpleu_b:
    ID = Intrinsic::riscv_cv_simd_cmpleu_b;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpleu_sc_h:
    ID = Intrinsic::riscv_cv_simd_cmpleu_sc_h;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cmpleu_sc_b:
    ID = Intrinsic::riscv_cv_simd_cmpleu_sc_b;
    break;

  // XCVsimd - COMPLEX
  case RISCV::BI__builtin_riscv_cv_simd_cplxmul_r:
    ID = Intrinsic::riscv_cv_simd_cplxmul_r;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cplxmul_i:
    ID = Intrinsic::riscv_cv_simd_cplxmul_i;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_cplxconj:
    ID = Intrinsic::riscv_cv_simd_cplxconj;
    break;
  case RISCV::BI__builtin_riscv_cv_simd_subrotmj:
    ID = Intrinsic::riscv_cv_simd_subrotmj;
    break;

  // XCVmulh
  case RISCV::BI__builtin_riscv_cv_mulh_mulhr:
    ID = Intrinsic::riscv_cv_mulh_mulhr;
    break;
  case RISCV::BI__builtin_riscv_cv_mulh_mulha:
    ID = Intrinsic::riscv_cv_mulh_mulha;
    break;
  case RISCV::BI__builtin_riscv_cv_mulh_mulhar:
    ID = Intrinsic::riscv_cv_mulh_mulhar;
    break;

  // XAndesPerf
  case RISCV::BI__builtin_riscv_nds_ffb_32:
  case RISCV::BI__builtin_riscv_nds_ffb_64:
    IntrinsicTypes = {ResultType};
    ID = Intrinsic::riscv_nds_ffb;
    break;
  case RISCV::BI__builtin_riscv_nds_ffzmism_32:
  case RISCV::BI__builtin_riscv_nds_ffzmism_64:
    IntrinsicTypes = {ResultType};
    ID = Intrinsic::riscv_nds_ffzmism;
    break;
  case RISCV::BI__builtin_riscv_nds_ffmism_32:
  case RISCV::BI__builtin_riscv_nds_ffmism_64:
    IntrinsicTypes = {ResultType};
    ID = Intrinsic::riscv_nds_ffmism;
    break;
  case RISCV::BI__builtin_riscv_nds_flmism_32:
  case RISCV::BI__builtin_riscv_nds_flmism_64:
    IntrinsicTypes = {ResultType};
    ID = Intrinsic::riscv_nds_flmism;
    break;

  // XAndesBFHCvt
  case RISCV::BI__builtin_riscv_nds_fcvt_s_bf16:
    return Builder.CreateFPExt(Ops[0], FloatTy);
  case RISCV::BI__builtin_riscv_nds_fcvt_bf16_s:
    return Builder.CreateFPTrunc(Ops[0], BFloatTy);

    // Vector builtins are handled from here.
#include "clang/Basic/riscv_vector_builtin_cg.inc"

    // SiFive Vector builtins are handled from here.
#include "clang/Basic/riscv_sifive_vector_builtin_cg.inc"

    // Andes Vector builtins are handled from here.
#include "clang/Basic/riscv_andes_vector_builtin_cg.inc"
  }

  assert(ID != Intrinsic::not_intrinsic);

  llvm::Function *F = CGM.getIntrinsic(ID, IntrinsicTypes);
  return Builder.CreateCall(F, Ops, "");
}
