//===-- PULPElwHazard.cpp - Keep a p.elw apart from a load ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// el1 RTL (Ri5ky cores): a p.elw decoded while the load executed just before it
// is still waiting for its response puts the core to sleep too early, and the
// cluster deadlocks. Before such a p.elw this pass inserts an instruction that
// reads the loaded register (or rd, rd, rd; a nop for a load to x0), which
// keeps the p.elw out of the decode stage until the load is complete. The el
// SDK applied the same workaround (ci/toolchains/el_llvm.py, PULP_ELW_HAZARD).
//
// The load executed before a p.elw is:
//  - the instruction before it in its block, or the last instruction of the
//    block that falls through into it;
//  - for a p.elw that starts a hardware loop, also the last instruction of
//    the loop: at the loop end the core goes back to the start without a
//    branch (PULPFixupHwLoops, which runs next, removes the loop branch).
// Either one may be inline asm: its first (p.elw) or last (load) mnemonic is
// checked.
//
//===----------------------------------------------------------------------===//

#include "../RISCV.h"
#include "../RISCVInstrInfo.h"
#include "../RISCVSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/IR/InlineAsm.h"

using namespace llvm;

#define DEBUG_TYPE "pulp-elw-hazard"

namespace {

struct PULPElwHazard : public MachineFunctionPass {
  static char ID;
  PULPElwHazard() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override { return "PULP p.elw after a load"; }
  bool runOnMachineFunction(MachineFunction &MF) override;
};

char PULPElwHazard::ID = 0;

// The mnemonics of the instructions of an inline asm, without its labels,
// directives and comments.
SmallVector<StringRef, 4> asmMnemonics(const MachineInstr &MI) {
  SmallVector<StringRef, 4> Result;
  SmallVector<StringRef, 8> Lines;
  SplitString(MI.getOperand(InlineAsm::MIOp_AsmString).getSymbolName(), Lines,
              "\n;");
  for (StringRef Line : Lines) {
    SmallVector<StringRef, 4> Tokens;
    SplitString(Line, Tokens, " \t,");
    for (StringRef Token : Tokens) {
      if (Token.ends_with(":"))
        continue;
      if (!Token.starts_with(".") && !Token.starts_with("#") &&
          !Token.starts_with("/"))
        Result.push_back(Token);
      break;
    }
  }
  return Result;
}

bool isLoadMnemonic(StringRef M) {
  return M == "lb" || M == "lbu" || M == "lh" || M == "lhu" || M == "lw" ||
         M == "c.lw" || M == "c.lwsp" || (M.starts_with("p.l") && M != "p.elw");
}

bool isElw(const MachineInstr &MI) {
  if (MI.getOpcode() == RISCV::PULP_ELW)
    return true;
  if (!MI.isInlineAsm())
    return false;
  SmallVector<StringRef, 4> M = asmMnemonics(MI);
  return !M.empty() && M.front() == "p.elw";
}

bool isHwLoopSetup(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case RISCV::LOOP0setup:
  case RISCV::LOOP1setup:
  case RISCV::LOOP0setupi:
  case RISCV::LOOP1setupi:
    return true;
  default:
    return false;
  }
}

// Whether MI is a load (not a p.elw, which holds the core until its response),
// and the integer register it writes in Dest (none for x0).
bool isLoad(MachineInstr &MI, Register &Dest) {
  Dest = Register();
  MachineOperand *Def = nullptr;
  if (MI.isInlineAsm()) {
    SmallVector<StringRef, 4> M = asmMnemonics(MI);
    if (M.empty() || !isLoadMnemonic(M.back()))
      return false;
    for (MachineOperand &MO : MI.operands())
      if (MO.isReg() && MO.isDef() && !MO.isImplicit() &&
          RISCV::GPRRegClass.contains(MO.getReg())) {
        Def = &MO;
        break;
      }
  } else {
    if (!MI.mayLoad() || MI.isCall() || MI.isTerminator() || isElw(MI))
      return false;
    if (MI.getNumOperands() > 0) {
      MachineOperand &MO = MI.getOperand(0);
      if (MO.isReg() && MO.isDef() && RISCV::GPRRegClass.contains(MO.getReg()))
        Def = &MO;
    }
  }
  if (Def && Def->getReg() != RISCV::X0)
    Dest = Def->getReg();
  return true;
}

// The last instruction of MBB that is emitted, ignoring its terminators when
// SkipTerminators is set; null if there is none, or if it is a branch.
MachineInstr *lastEmitted(MachineBasicBlock &MBB, bool SkipTerminators) {
  for (MachineInstr &I : reverse(MBB)) {
    if (I.isMetaInstruction() || (SkipTerminators && I.isTerminator()))
      continue;
    return I.isTerminator() || I.isBranch() ? nullptr : &I;
  }
  return nullptr;
}

// The instructions that may execute right before MI.
SmallVector<MachineInstr *, 2> predecessorsOf(MachineInstr &MI) {
  SmallVector<MachineInstr *, 2> Result;
  MachineBasicBlock *MBB = MI.getParent();
  for (auto I = std::next(MI.getReverseIterator()); I != MBB->rend(); ++I) {
    if (I->isMetaInstruction())
      continue;
    if (isHwLoopSetup(*I)) {
      // MI starts a hardware loop: entered from the setup, and from the end of
      // the loop at each new iteration.
      if (MachineInstr *Last =
              lastEmitted(*I->getOperand(0).getMBB(), /*SkipTerminators=*/true))
        Result.push_back(Last);
      return Result;
    }
    Result.push_back(&*I);
    return Result;
  }
  MachineBasicBlock *Prev = MBB->getPrevNode();
  if (!Prev || !Prev->isSuccessor(MBB))
    return Result;
  for (MachineInstr &I : reverse(*Prev)) {
    if (I.isMetaInstruction())
      continue;
    if (isHwLoopSetup(I)) {
      if (MachineInstr *Last =
              lastEmitted(*I.getOperand(0).getMBB(), /*SkipTerminators=*/true))
        Result.push_back(Last);
      return Result;
    }
    if (!I.isTerminator() && !I.isBranch())
      Result.push_back(&I);
    return Result;
  }
  return Result;
}

} // end anonymous namespace

bool PULPElwHazard::runOnMachineFunction(MachineFunction &MF) {
  if (!MF.getSubtarget<RISCVSubtarget>().hasPULPExtV2())
    return false;
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!isElw(MI))
        continue;
      Register Dest;
      MachineInstr *Load = nullptr;
      for (MachineInstr *Prev : predecessorsOf(MI))
        if (isLoad(*Prev, Dest)) {
          Load = Prev;
          break;
        }
      if (!Load)
        continue;
      LLVM_DEBUG(dbgs() << "p.elw after " << *Load);
      if (Dest.isValid()) {
        // The register is read now.
        for (MachineOperand &MO : Load->operands())
          if (MO.isReg() && MO.isDef() && MO.getReg() == Dest)
            MO.setIsDead(false);
        // Only the dependency on the load matters. When the load is not before
        // the p.elw in its block (the end of a hardware loop, or a block
        // falling through into this one), the register may not be defined on
        // every path to the p.elw.
        bool LoadBefore = false;
        for (MachineInstr &I : MBB) {
          if (&I == &MI)
            break;
          LoadBefore |= &I == Load;
        }
        RegState Undef = LoadBefore ? RegState{} : RegState::Undef;
        BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(), TII->get(RISCV::OR),
                Dest)
            .addReg(Dest, Undef)
            .addReg(Dest, Undef);
      } else {
        BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(), TII->get(RISCV::ADDI),
                RISCV::X0)
            .addReg(RISCV::X0)
            .addImm(0);
      }
      Changed = true;
    }
  }
  return Changed;
}

INITIALIZE_PASS(PULPElwHazard, DEBUG_TYPE, "PULP p.elw after a load", false,
                false)

FunctionPass *llvm::createPULPElwHazard() { return new PULPElwHazard(); }
