//===-- PULPElwHazard.cpp - Keep a p.elw apart from a load ---------------===//
//
// el1 RTL (Ri5ky cores): a p.elw decoded while the load just before it waits
// for its response (a read of the event unit waiting for an event) puts the
// core to sleep too early, and the cluster deadlocks. Before a p.elw executed
// right after a load, this pass inserts an instruction reading the loaded
// register (or rd, rd, rd; a nop for a load to x0 or to no integer register),
// which keeps the p.elw out of the decode stage until the load is complete.
// The p.elw and the load may be inline asm. Patch of the SDK
// (ci/toolchains/el_llvm.py, PULP_ELW_HAZARD).
//
//===----------------------------------------------------------------------===//

#include "../RISCV.h"
#include "../RISCVInstrInfo.h"
#include "../RISCVSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/InlineAsm.h"

using namespace llvm;

#define DEBUG_TYPE "pulp-elw-hazard"

namespace {

struct PULPElwHazard : public MachineFunctionPass {
  static char ID;
  PULPElwHazard() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override {
    return "PULP p.elw after a load";
  }
  bool runOnMachineFunction(MachineFunction &MF) override;
};

char PULPElwHazard::ID = 0;

// The mnemonics of the instructions of an inline asm, without its labels,
// directives and comments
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
         M == "c.lw" || M == "c.lwsp" || M.starts_with("p.l");
}

bool isElw(const MachineInstr &MI) {
  if (MI.getOpcode() == RISCV::PULP_ELW)
    return true;
  if (!MI.isInlineAsm())
    return false;
  SmallVector<StringRef, 4> M = asmMnemonics(MI);
  return !M.empty() && M.front() == "p.elw";
}

// Whether MI is a load (not a p.elw, which keeps the core until its
// response), and the integer register it writes in Dest (none for x0)
bool isLoad(MachineInstr &MI, Register &Dest) {
  Dest = Register();
  MachineOperand *Def = nullptr;
  if (MI.isInlineAsm()) {
    SmallVector<StringRef, 4> M = asmMnemonics(MI);
    if (M.empty() || !isLoadMnemonic(M.back()))
      return false;
    for (MachineOperand &MO : MI.operands()) {
      if (MO.isReg() && MO.isDef() && !MO.isImplicit() &&
          RISCV::GPRRegClass.contains(MO.getReg())) {
        Def = &MO;
        break;
      }
    }
  } else {
    if (!MI.mayLoad() || MI.isCall() || MI.isTerminator() ||
        MI.getOpcode() == RISCV::PULP_ELW)
      return false;
    if (MI.getNumOperands() > 0) {
      MachineOperand &MO = MI.getOperand(0);
      if (MO.isReg() && MO.isDef() && RISCV::GPRRegClass.contains(MO.getReg()))
        Def = &MO;
    }
  }
  if (Def != nullptr && Def->getReg() != RISCV::X0) {
    Dest = Def->getReg();
    // It is read now
    Def->setIsDead(false);
  }
  return true;
}

// The instruction executed before MI when MI is reached in sequence: the
// previous one of its block, or the last one of the block falling through
// into it (null if none, or a branch)
MachineInstr *previous(MachineInstr &MI) {
  MachineBasicBlock *MBB = MI.getParent();
  for (auto I = std::next(MI.getReverseIterator()); I != MBB->rend(); ++I) {
    if (!I->isMetaInstruction())
      return &*I;
  }
  MachineBasicBlock *Prev = MBB->getPrevNode();
  if (Prev == nullptr || !Prev->isSuccessor(MBB))
    return nullptr;
  for (auto I = Prev->rbegin(); I != Prev->rend(); ++I) {
    if (!I->isMetaInstruction())
      return I->isTerminator() || I->isBranch() ? nullptr : &*I;
  }
  return nullptr;
}

} // end anonymous namespace

bool PULPElwHazard::runOnMachineFunction(MachineFunction &MF) {
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!isElw(MI))
        continue;
      MachineInstr *Prev = previous(MI);
      Register Dest;
      if (Prev == nullptr || !isLoad(*Prev, Dest))
        continue;
      if (Dest.isValid())
        BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(), TII->get(RISCV::OR),
                Dest)
            .addReg(Dest)
            .addReg(Dest);
      else
        BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(), TII->get(RISCV::ADDI),
                RISCV::X0)
            .addReg(RISCV::X0)
            .addImm(0);
      Changed = true;
    }
  }
  return Changed;
}

INITIALIZE_PASS(PULPElwHazard, DEBUG_TYPE, "PULP p.elw after a load", false,
                false)

FunctionPass *llvm::createPULPElwHazard() { return new PULPElwHazard(); }
