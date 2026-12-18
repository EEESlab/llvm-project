//===---- PULPFixupHwLoops.cpp - Fixup HW loops too far from LOOPn. ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// FIXME: Add description
//===----------------------------------------------------------------------===//

#include "../RISCVTargetMachine.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Pass.h"

#include <queue>
#include <set>

using namespace llvm;

#define DEBUG_TYPE "hwloopsfixup"

// Off by default (the original layout). On: lay out short hardware loops as
// GAP9 GCC does: a body of one instruction is padded with one NOP after it,
// which becomes the loop end (body; nop), instead of NOPs after the setup
// (c.nop; c.nop; body), and the lp.setup block is not aligned to 4 bytes
// (GCC aligns neither the setup nor the loop start). Also counts the size
// increase of the lp.starti/endi/counti expansion in bytes.
static cl::opt<bool> HwLoopGCCLayout(
    "pulp-hwloop-gcc-layout",
    cl::desc("Pad short PULP hardware loops after their last instruction and "
             "do not align lp.setup, as GAP9 GCC (default off)"),
    cl::init(false), cl::Hidden);

static cl::opt<signed> MaxLoopRangeImm(
    "pulp-loop-range-immediate", cl::Hidden, cl::init(50),
    cl::desc("Restrict range of lp.setupi to N instructions."));

static cl::opt<signed> MaxLoopRangeReg(
    "pulp-loop-range-register", cl::Hidden, cl::init(8190),
    cl::desc("Restrict range of lp.setup to N instructions."));

namespace llvm {
  FunctionPass *createPULPFixupHwLoops();
  void initializePULPFixupHwLoopsPass(PassRegistry&);
}

namespace {

// TODO: This function is not needed for the latest LLVM versions, as MBB has
//       had the splitAt() method added. This version is adapted from that
//       method, from https://github.com/llvm/llvm-project/blob/
//       d7c219a506ec9aabe7c5d36c0da55656af487b73/llvm/lib/CodeGen/
//       MachineBasicBlock.cpp
//       CAVEAT: The above function will not split, as the loop instruction is
//               a terminator, in which case the above linked version would
//               chicken out.
MachineBasicBlock *splitMBBAt(MachineBasicBlock *OldMBB, MachineInstr &MI) {
  MachineBasicBlock::iterator SplitPoint(&MI);

  MachineFunction *MF = OldMBB->getParent();

  MachineBasicBlock *SplitBB =
      MF->CreateMachineBasicBlock(OldMBB->getBasicBlock());

  MF->insert(++MachineFunction::iterator(OldMBB), SplitBB);
  SplitBB->splice(SplitBB->begin(), OldMBB, SplitPoint, OldMBB->end());

  SplitBB->transferSuccessorsAndUpdatePHIs(OldMBB);
  OldMBB->addSuccessor(SplitBB);

  // The new block's live-ins are the registers live before MI (which moved
  // into it), e.g. the loop count register read by lp.setup. Compute them
  // from the successors' live-ins and the block's instructions, as upstream
  // block-splitting code does (computeAndAddLiveIns). (The earlier version
  // stepped back to just after MI, so MI's own operands were missing, and
  // added the function's pristine callee-saved registers.)
  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *SplitBB);

  return SplitBB;
}


  struct PULPFixupHwLoops : public MachineFunctionPass {
  public:
    static char ID;

    PULPFixupHwLoops() : MachineFunctionPass(ID) {
      initializePULPFixupHwLoopsPass(*PassRegistry::getPassRegistry());
    }

    bool runOnMachineFunction(MachineFunction &MF) override;

    MachineFunctionProperties getRequiredProperties() const override {
      return MachineFunctionProperties().set(
          MachineFunctionProperties::Property::NoVRegs);
    }

    StringRef getPassName() const override {
      return "PULP Hardware Loop Fixup";
    }

    void getAnalysisUsage(AnalysisUsage &AU) const override {
      AU.setPreservesCFG();
      AU.addRequired<MachineLoopInfoWrapperPass>();
      MachineFunctionPass::getAnalysisUsage(AU);
    }

  private:
    bool removeUncountableLoops(MachineFunction &MF);
    bool fixupLoopLayout(MachineFunction &MF);
    bool fixupLoopPreheader(MachineFunction &MF);
    bool fixupLoopLatch(MachineFunction &MF);
    bool fixupLoopInstrs(MachineFunction &MF);

  };

  char PULPFixupHwLoops::ID = 0;
}

INITIALIZE_PASS(PULPFixupHwLoops, "hwloopsfixup",
                "PULP Hardware Loops Fixup", false, false)

FunctionPass *llvm::createPULPFixupHwLoops() {
  return new PULPFixupHwLoops();
}

/// Returns true if the instruction is a hardware loop instruction.
static bool isHardwareLoop(const MachineInstr &MI) {
  return MI.getOpcode() == RISCV::LOOP0setup ||
         MI.getOpcode() == RISCV::LOOP1setup ||
         MI.getOpcode() == RISCV::LOOP0setupi ||
         MI.getOpcode() == RISCV::LOOP1setupi;
}

static bool isHardwareLoopZero(const MachineInstr &MI) {
  return MI.getOpcode() == RISCV::LOOP0setup ||
         MI.getOpcode() == RISCV::LOOP0setupi;
}

static bool isHardwareLoopOne(const MachineInstr &MI) {
  return MI.getOpcode() == RISCV::LOOP1setup ||
         MI.getOpcode() == RISCV::LOOP1setupi;
}

static bool isHardwareLoopReg(const MachineInstr &MI) {
  return MI.getOpcode() == RISCV::LOOP0setup ||
         MI.getOpcode() == RISCV::LOOP1setup;
}

static bool isHardwareLoopImm(const MachineInstr &MI) {
  return MI.getOpcode() == RISCV::LOOP0setupi ||
         MI.getOpcode() == RISCV::LOOP1setupi;
}

bool PULPFixupHwLoops::runOnMachineFunction(MachineFunction &MF) {


  // FIXME: Cannot add xpulpv2 to march. Problem in Koen's implementation?
  // We can only use hardware loops if we have the PULPv2 extension enabled.
  //if (!MF.getSubtarget<RISCVSubtarget>().hasPULPExtV2()) {
  //  return false;
  //}

  if (skipFunction(MF.getFunction())) {
    return false;
  }
  bool removedLoops = removeUncountableLoops(MF);
  bool fixedLayout = fixupLoopLayout(MF);
  bool fixedPreHd = fixupLoopPreheader(MF);
  bool fixedLatch = fixupLoopLatch(MF);
  bool fixedInstr = fixupLoopInstrs(MF);

  // Without -pulp-hwloop-gcc-layout the loop setup gets a block of its own,
  // aligned to 4 bytes (on entry into a loop that falls through to it this
  // can execute a c.nop; GAP9 GCC aligns neither the setup nor the loop start).
  // TODO Move to own function
  if (!HwLoopGCCLayout) {
    for (MachineBasicBlock &MBB : MF) {
      unsigned instrs = 0;
      for (MachineInstr &MI : MBB) {
        instrs++;
        // If this is a loop instruction that has not been moved to a dedicated
        // block (for alignment of that block), then split and align it.
        if (isHardwareLoop(MI) && instrs > 1) {
          MachineBasicBlock *New = splitMBBAt(&MBB, MI);
          if (New == &MBB) {
            // Nothing changed
            continue;
          }
          New->setAlignment(Align(4));
          break;
        }
      }
    }
  }

  return removedLoops || fixedLayout || fixedPreHd || fixedLatch || fixedInstr;
}

// Get the size of an instruction. This function currently only works if
// instruction compression (standard extension C is disabled).
size_t getMISize(const MachineInstr &MI) {
  // Handle fast-path if we are not going to compress instructions.
  const MachineFunction * MF = MI.getMF();
  const RISCVInstrInfo *RII =
      static_cast<const RISCVInstrInfo *>(MF->getSubtarget().getInstrInfo());
  return RII->getInstSizeInBytes(MI);
}

// Returns the last block of the run of loop blocks that starts at the loop
// header and is contiguous in the layout. This is what
// MachineLoop::getBottomBlock() computes, except that it stops at the end of
// the function instead of dereferencing the end iterator, which asserts
// (!NodePtr->isKnownSentinel()) when the loop is the last code in the function.
static MachineBasicBlock *getLayoutBottom(MachineLoop *L) {
  MachineBasicBlock *Bottom = L->getHeader();
  for (MachineBasicBlock *Next = Bottom->getNextNode();
       Next && L->contains(Next); Next = Next->getNextNode())
    Bottom = Next;
  return Bottom;
}

// From used to fall through into To (its layout successor) and no longer
// does after a block move: make the edge an explicit branch, so that the
// control flow does not change. Same approach as
// ARMBlockPlacement::moveBasicBlock.
static void keepFallthrough(MachineBasicBlock *From, MachineBasicBlock *To,
                            const TargetInstrInfo *TII) {
  if (!From || !To || !From->isSuccessor(To) || From->isLayoutSuccessor(To))
    return;
  MachineBasicBlock::iterator Last = From->getLastNonDebugInstr();
  DebugLoc DL;
  if (Last != From->end()) {
    if (Last->isBarrier())
      return; // Unconditional branch, return, ...: no fallthrough.
    DL = Last->getDebugLoc();
  }
  TII->insertBranch(*From, To, nullptr, {}, DL);
}

// Returns the single successor of Latch outside L (where the hardware loop
// continues when its count is exhausted), or nullptr if there is none or more
// than one.
static MachineBasicBlock *getLatchExit(MachineLoop *L,
                                       MachineBasicBlock *Latch) {
  MachineBasicBlock *Exit = nullptr;
  for (MachineBasicBlock *Succ : Latch->successors()) {
    if (L->contains(Succ))
      continue;
    if (Exit && Exit != Succ)
      return nullptr;
    Exit = Succ;
  }
  return Exit;
}

// The hardware counts iterations at one place only: the end of the loop
// range, i.e. the latch named by the setup instruction. Block placement runs
// after PULPHardwareLoops and may tail-duplicate the latch into another loop
// block, which then also jumps back to the header (and tests the exit
// condition). Iterations that take that second back edge are not counted, so
// the counter and the software condition disagree: the loop runs too often,
// too rarely or forever. A latch that can leave the loop to two different
// blocks cannot be expressed either (the hardware has one fall-out point).
// Such loops cannot be hardware loops; the software loop is still complete
// at this point (its compare-and-branch instructions are only removed by
// fixupLoopLatch below), so keep it as a normal loop by deleting the setup
// instruction. The count register computed for it becomes dead code.
bool PULPFixupHwLoops::removeUncountableLoops(MachineFunction &MF) {
  MachineLoopInfo *MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  SmallVector<MachineInstr *, 8> ToRemove;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB) {
      if (!isHardwareLoop(MI))
        continue;
      MachineBasicBlock *LastMBB = MI.getOperand(0).getMBB();
      MachineLoop *L = MLI->getLoopFor(LastMBB);
      assert(L && L->contains(LastMBB) && "Loop does not contain LastMBB");
      MachineBasicBlock *Latch = L->getLoopLatch(); // null: several back edges
      if (!Latch || (Latch == LastMBB && !getLatchExit(L, LastMBB))) {
        LLVM_DEBUG(dbgs() << "PULP hwloop fixup: " << printMBBReference(*LastMBB)
                          << ": loop has " << (Latch ? "no single latch exit"
                                                     : "several back edges")
                          << ", keeping it a software loop\n");
        ToRemove.push_back(&MI);
      }
    }
  for (MachineInstr *MI : ToRemove)
    MI->eraseFromParent();
  return !ToRemove.empty();
}

// A PULP hardware loop repeats the address range from the instruction after
// lp.setup (the loop header) to the end of the block named by the setup
// instruction (the latch, chosen by PULPHardwareLoops): the jump back to the
// header happens only when the end address is reached. Machine block
// placement runs after PULPHardwareLoops and may place the latch above the
// header (loop rotation, MachineBlockPlacement::findBestLoopTop), so that the
// back edge is a fallthrough. Such a layout cannot be expressed as a hardware
// loop: the latch would lie outside the repeated range. Move the latch (with
// the loop blocks laid out right before it) after the last loop block that
// follows the header, which restores the header-first layout the hardware
// needs. The CFG does not change; broken fallthroughs become branches.
bool PULPFixupHwLoops::fixupLoopLayout(MachineFunction &MF) {
  MachineLoopInfo *MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();

  SmallVector<MachineInstr *, 8> Setups;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB)
      if (isHardwareLoop(MI))
        Setups.push_back(&MI);

  bool Changed = false;
  for (MachineInstr *MI : Setups) {
    MachineBasicBlock *LastMBB = MI->getOperand(0).getMBB();
    MachineLoop *L = MLI->getLoopFor(LastMBB);
    assert(L && L->contains(LastMBB) && "Loop does not contain LastMBB");
    MachineBasicBlock *Header = L->getHeader();
    MachineBasicBlock *Bottom = getLayoutBottom(L);

    // Is LastMBB in the layout run Header..Bottom?
    bool InRun = false;
    for (MachineBasicBlock *B = Header;; B = B->getNextNode()) {
      if (B == LastMBB) {
        InRun = true;
        break;
      }
      if (B == Bottom)
        break;
    }

    MachineBasicBlock *Top = LastMBB;
    if (InRun) {
      // In the run and last: the layout is fine. In the run but followed by
      // other loop blocks (placed after the latch, reached by branches): if
      // LastMBB is the loop's only latch, move it alone to the end of the run,
      // so that the back edge is at the end of the range. (If LastMBB is not
      // the latch, e.g. it was split, fixupLoopLatch retargets the end.)
      if (LastMBB == Bottom || LastMBB == Header ||
          L->getLoopLatch() != LastMBB)
        continue;
    } else {
      // Rotated: collect the loop blocks laid out contiguously before LastMBB
      // (the rest of the rotated loop top); they move together with it.
      while (Top->getPrevNode() && L->contains(Top->getPrevNode()))
        Top = Top->getPrevNode();
      assert(Top != &MF.front() && "Hardware loop latch is the entry block");
    }

    MachineBasicBlock *BeforeTop = Top->getPrevNode();
    MachineBasicBlock *AfterLast = LastMBB->getNextNode();
    MachineBasicBlock *AfterBottom = Bottom->getNextNode();

    MF.splice(std::next(Bottom->getIterator()), Top->getIterator(),
              std::next(LastMBB->getIterator()));

    keepFallthrough(BeforeTop, Top, TII);
    keepFallthrough(Bottom, AfterBottom, TII);
    keepFallthrough(LastMBB, AfterLast, TII);

    // The branch from Bottom to Top (typically the loop back edge into the
    // rotated latch) now targets the layout successor: drop it, so it does
    // not cost a jump in every iteration.
    MachineBasicBlock::iterator BI = Bottom->getLastNonDebugInstr();
    if (BI != Bottom->end() && BI->getDesc().isUnconditionalBranch() &&
        BI->getOperand(0).isMBB() && BI->getOperand(0).getMBB() == Top)
      BI->eraseFromParent();

    Changed = true;
  }

  // The repeated range starts at the instruction after lp.setup, so the
  // loop header must be the layout successor of the block holding the setup
  // instruction (the preheader chosen by PULPHardwareLoops). Block placement
  // may lay the preheader out after the loop (it is reached through a
  // branch, e.g. when it is the "else" side of a test in an outer loop); the
  // setup then names an end address before itself, which the assembler
  // rejects ("fixup value out of range", B164), and the range would not hold
  // the loop anyway. Move the preheader right before the header (or, for the
  // entry block, which cannot move, split the setup off into a block of its
  // own and move that). Only the layout changes; broken fallthroughs become
  // branches. Same approach as the latch move above and
  // ARMBlockPlacement::moveBasicBlock, which moves a WLS target block so that
  // its branch is forward.
  for (MachineInstr *MI : Setups) {
    MachineBasicBlock *SetupMBB = MI->getParent();
    MachineLoop *L = MLI->getLoopFor(MI->getOperand(0).getMBB());
    MachineBasicBlock *Header = L->getHeader();
    if (SetupMBB->isLayoutSuccessor(Header))
      continue;
    // The preheader branches to the header only (fixupLoopPreheader relies on
    // the same); anything else is left as it is.
    if (SetupMBB->succ_size() != 1 || !SetupMBB->isSuccessor(Header))
      continue;
    MachineBasicBlock *Move = SetupMBB;
    if (SetupMBB == &MF.front()) {
      Move = splitMBBAt(SetupMBB, *MI);
      if (Move == SetupMBB)
        continue;
    }
    MachineBasicBlock *BeforeMove = Move->getPrevNode();
    MachineBasicBlock *AfterMove = Move->getNextNode();
    MachineBasicBlock *BeforeHeader = Header->getPrevNode();
    Move->moveBefore(Header);
    keepFallthrough(BeforeMove, Move, TII);
    keepFallthrough(Move, AfterMove, TII);
    keepFallthrough(BeforeHeader, Header, TII);
    Changed = true;
  }
  return Changed;
}

bool PULPFixupHwLoops::fixupLoopPreheader(MachineFunction &MF) {
  bool changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (isHardwareLoop(MI)) {
        MachineInstr &Term = *(--MBB.end());
        if (Term.getDesc().isUnconditionalBranch()) {
          assert(MBB.succ_size() == 1 && "Too many successors!");
          MachineBasicBlock *LoopStartMBB = *MBB.succ_begin();
          if (MBB.isLayoutSuccessor(LoopStartMBB)) {
            Term.eraseFromParent();
            changed = true;
            break;
          }
        }
      }
    }
  }
  return changed;
}

// Returns true if it is safe to remove uses of bumpReg. This is the case if it
// is not used between setup and the end of lastBlock AND the first use of the
// register after lastBlock is a write-only (no dependency on old value). The
// instructions that operate on the bump register throughout the loop are
// inserted into regUsers. Debug instructions are not users: they must not
// change the generated code (otherwise compiling with -g keeps the bump in
// the loop). The ones that refer to bumpReg inside the loop are returned in
// dbgUsers, so that the caller can mark them undef if it removes the bump.
bool fixupBump(MachineBasicBlock *lastBlock, MachineInstr *setup,
               unsigned bumpReg, std::set<MachineInstr *> &regUsers,
               std::set<MachineInstr *> &dbgUsers,
               const TargetRegisterInfo *TRI) {

  std::set<MachineBasicBlock *> visited;
  std::set<MachineInstr *> tmpRegUsers;

  // Track backwards to find all instruction uses. Goal is to ensure bumped
  // register is not used within loop.
  std::queue<MachineBasicBlock *> backtrackQ;
  backtrackQ.push(lastBlock);
  while (!backtrackQ.empty()) {
    // Get next from queue.
    MachineBasicBlock *MBB = backtrackQ.front();
    backtrackQ.pop();
    if (visited.count(MBB) > 0) {
      continue;
    }
    visited.insert(MBB);

    // Loop backwards through block, recording any users of the bump register.
    // If we reach the top of the loop (setup), we will stop our search.
    bool foundSetup = false;
    for (auto I = MBB->instr_rbegin(), E = MBB->instr_rend(); I != E; I++) {
      MachineInstr *MII = &(*I);
      if (MII == setup) {
        foundSetup = true;
        break;
      }
      for (unsigned i = 0; i < MII->getNumOperands(); i++) {
        MachineOperand &MOp = MII->getOperand(i);
        // Compare with regsOverlap: with Zhinx a use of the bump register
        // can be through one of its sub-registers (e.g. x14_h).
        if (MOp.isReg() && MOp.getReg() &&
            TRI->regsOverlap(MOp.getReg(), bumpReg)) {
          if (MII->isDebugInstr())
            dbgUsers.insert(MII);
          else
            tmpRegUsers.insert(MII);
        }
      }
    }

    // Enqueue its predecessors.
    if (!foundSetup) {
      for (MachineBasicBlock *Pred : MBB->predecessors()) {
        backtrackQ.push(Pred);
      }
    }
  }

  // Track forwards, bfs, to check that the first use of the instruction is
  // always a write. Backloops are prevented, as the loop blocks are already in
  // the visited set.
  std::queue<MachineBasicBlock *> fwdQ;
  for (MachineBasicBlock *Succ : lastBlock->successors()) {
    fwdQ.push(Succ);
  }
  visited.insert(lastBlock);
  bool alwaysWrite = true;
  while (!fwdQ.empty()) {
    MachineBasicBlock *MBB = fwdQ.front();
    fwdQ.pop();
    if (visited.count(MBB) > 0) {
      continue;
    }
    visited.insert(MBB);

    // Check for uses
    bool found = false;
    for (MachineInstr &MI : *MBB) {
      if (MI.isDebugInstr())
        continue;
      // If this is a read of the register (or of one of its sub-registers),
      // and we have not yet encountered a write, then it is not safe to
      // remove this register.
      alwaysWrite &= !MI.readsRegister(bumpReg, TRI);
      if (MI.modifiesRegister(bumpReg, nullptr)) {
        // We do not need to continue searching, the old value is killed here.
        found = true;
        break;
      }
    }

    // If we didn't find the first use, continue to next block(s). Quit early
    // if we already know that we don't always write.
    if (!found && alwaysWrite) {
      for (MachineBasicBlock *Succ : MBB->successors()) {
        fwdQ.push(Succ);
      }
    }
  }

  // If we don't always see an overwrite of the register value before the next
  // read after the hardware loop, then it is not safe to remove the bump
  // instruction: Return false.
  // TODO: If we can calculate the end value and assign it to the register after
  //       the loop, then we can just insert that load-immediate and continue.
  if (!alwaysWrite) {
    return false;
  }

  // Get all the users of the bump registers to the referenced set, and then
  // return true.
  regUsers.insert(tmpRegUsers.begin(), tmpRegUsers.end());
  return true;

}

bool PULPFixupHwLoops::fixupLoopLatch(MachineFunction &MF) {

  bool changedNow = false;
  bool changedOverall = false;
  std::set<MachineInstr *> toRemove;

  // Look at each loop instruction in turn, removing the branching instructions
  // at the end of them. The outer do...while loop and the breaks ensure that we
  // are not modifying the instruction stream while iterating over it in the
  // inner for loops: If we have changed the data structure, restart from
  // scratch.
  // TODO We might be able to optimize this a bit, but it shouldn't affect the
  //      total compilation time too much.
  do {
    changedNow = false;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (isHardwareLoop(MI)) {
          // Get the ExitingBlock, and from there the ExitBlock
          MachineLoopInfo *MLI =
              &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
          MachineBasicBlock *LastMBB = MI.getOperand(0).getMBB();
          MachineLoop *L = MLI->getLoopFor(LastMBB);
          assert(L->contains(LastMBB) && "Loop does not contain LastMBB");
          if (getLayoutBottom(L) != LastMBB) {
            // Update the end of the loop from previous transformations. If the
            // new bottom is reachable from the previous LastMBB, and all blocks
            // are in layout order and are still in the loop, then update.
            MachineBasicBlock *current = LastMBB;
            bool reachedEnd = false;
            while (current != getLayoutBottom(L) && !reachedEnd) {
              bool found = false;
              for (MachineBasicBlock &succ : MF) {
                if (current->isLayoutSuccessor(&succ) &&
                    L->getBlocksSet().find(&succ) != L->getBlocksSet().end()) {
                  current = &succ;
                  found = true;
                  break;
                }
              }
              if (!found) {
                reachedEnd = true;
              }
            }
            if (current == getLayoutBottom(L)) {
              LastMBB = getLayoutBottom(L);
              MachineOperand countMO = MI.getOperand(1);
              MI.removeOperand(1);
              MI.removeOperand(0);
              MI.addOperand(MachineOperand::CreateMBB(LastMBB));
              MI.addOperand(countMO);
            }
          }
          assert(getLayoutBottom(L) == LastMBB && "Last is not Bottom");
          // Where the hardware loop continues when the count is exhausted:
          // the latch's own exit. L->getExitBlock() is not used, because it is
          // null when other blocks also exit the loop (early exits) or when
          // two exit edges go to the same block.
          MachineBasicBlock *ExitBlock = getLatchExit(L, LastMBB);
          MachineBasicBlock::iterator LastI = LastMBB->getFirstTerminator();
          // LastMBB may have no terminator left (a back-edge branch removed
          // in an earlier round of this do...while loop): do not dereference
          // end() then.
          if (LastI != LastMBB->end()) {
            DebugLoc LastIDL = LastI->getDebugLoc();
            if (LastI->getOpcode() == RISCV::BEQ ||
                LastI->getOpcode() == RISCV::BNE ||
                LastI->getOpcode() == RISCV::BLT ||
                LastI->getOpcode() == RISCV::BGE ||
                LastI->getOpcode() == RISCV::BLTU ||
                LastI->getOpcode() == RISCV::BGEU ||
                LastI->getOpcode() == RISCV::P_BNEIMM ||
                LastI->getOpcode() == RISCV::P_BEQIMM) {
              // Check if it is safe to remove the bump instruction, in which
              // case the instructions to remove are placed in regUsers.
              for (unsigned i = 0; i < LastI->getNumOperands(); i++) {
                MachineOperand &MO = LastI->getOperand(i);
                if (MO.isReg()) {
                  std::set<MachineInstr *> regUsers;
                  std::set<MachineInstr *> dbgUsers;
                  if (MO.getReg() == RISCV::X0)
                    continue;
                  if (fixupBump(LastMBB, &MI, MO.getReg(), regUsers, dbgUsers,
                                MF.getSubtarget().getRegisterInfo())) {
                    // Remove the LastI from regUsers, since this instruction is
                    // handled separately.
                    if (regUsers.count(&(*LastI)) > 0) {
                      regUsers.erase(&(*LastI));
                    }
                    // If only the bump instruction remains, then it is safe to
                    // remove it. Caveat: With the current implementation we
                    // need to make sure that we are not violating the minimum
                    // length for HW loops.
                    if (regUsers.size() == 1) {
                      MachineInstr *Cand = (*regUsers.begin());
                      if (Cand->getOpcode() == RISCV::ADD ||
                          Cand->getOpcode() == RISCV::ADDI ||
                          Cand->getOpcode() == RISCV::SUB) {
                        if (Cand->getOperand(0).isReg() &&
                            Cand->getOperand(1).isReg() &&
                            Cand->getOperand(0).getReg()
                            == Cand->getOperand(1).getReg()) {
                          // Count only the non-branch instructions: the
                          // block's terminators are rewritten below and the
                          // latch can end with two branches (conditional
                          // plus unconditional), in which case size() <= 2
                          // let the bump go and left the latch without any
                          // instruction to mark the loop end with.
                          // (Only for the latch; other blocks keep the
                          // original rule.)
                          MachineBasicBlock *CandMBB = Cand->getParent();
                          if (CandMBB == LastMBB
                                  ? std::distance(CandMBB->begin(),
                                                  CandMBB->getFirstTerminator()) <= 1
                                  : CandMBB->size() <= 2) {
                            // If this is part of the two last (potentially)
                            // mandatory (hw loops require length of at least 2)
                            // instructions in the block, it would require much
                            // more work to remove it. Either because this is
                            // the instruction that marks the end of the HW
                            // loop, or because the length would change such
                            // that we need to insert more nops.
                            // FIXME: The bump fixup should be done at an
                            //        earlier stage such that we do not have to
                            //        worry about it during this phase of the
                            //        fixup.
                          } else {
                            toRemove.insert(Cand);
                            // The register no longer holds the counter.
                            for (MachineInstr *DbgMI : dbgUsers)
                              for (MachineOperand &DMO : DbgMI->operands())
                                if (DMO.isReg() && DMO.getReg() &&
                                    MF.getSubtarget()
                                        .getRegisterInfo()
                                        ->regsOverlap(DMO.getReg(),
                                                      MO.getReg()))
                                  DMO.setReg(0U);
                          }
                        }
                      }
                    }
                  }
                }
              }
              // Delete one and change/add an uncond. branch to out of the loop.
              MachineBasicBlock *BranchTarget = LastI->getOperand(2).getMBB();
              LastI = LastMBB->erase(LastI);
              if (BranchTarget == ExitBlock) {
                // This is the branch we want to keep.
                if (LastI != LastMBB->end()) {
                  LastI = LastMBB->erase(LastI);
                }
                SmallVector<MachineOperand, 0> Cond;
                const RISCVSubtarget &HST = MF.getSubtarget<RISCVSubtarget>();
                const RISCVInstrInfo *TII = HST.getInstrInfo();
                TII->insertBranch(*LastMBB, BranchTarget, nullptr, Cond,
                                  LastIDL);
                changedNow = true;
                changedOverall = true;
              }
            } else if (LastI->getOpcode() == RISCV::PseudoBR) {
              MachineBasicBlock *BranchTarget = LastI->getOperand(0).getMBB();
              if (BranchTarget == L->getHeader())  {
                // Unconditional branch to loop start; just delete it.
                LastMBB->erase(LastI);
                changedNow = true;
                changedOverall = true;
              }
            } else {
              llvm_unreachable("Unknown branch type!");
            }
          }
        }
        if (changedNow) {
          break;
        }
      }
      if (changedNow) {
        break;
      }
    }

  } while (changedNow == true);

  for (MachineInstr *MI : toRemove) {
    MI->eraseFromParent();
  }

  return changedOverall;
}

/// This function makes three passes over the basic blocks.  The first
/// pass labels all loop ends. The second calculates the offset of the
/// instructions between blocks. The third checks the length of the hardware
/// loops, and pads them with NOPs if they are too short, or uses the explicit
/// setup instructions if they are too long.
bool PULPFixupHwLoops::fixupLoopInstrs(MachineFunction &MF) {

  // Offset of the current instruction from the start.
  unsigned InstOffset = 0;
  // Map for each basic block to it's first instruction.
  DenseMap<const MachineBasicBlock *, unsigned> BlockToInstOffset;

  const RISCVInstrInfo *RII =
      static_cast<const RISCVInstrInfo *>(MF.getSubtarget().getInstrInfo());

  // First pass: Label the end of each loop.
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    // Loop over all the instructions.
    MachineBasicBlock::iterator MII = MBB.begin();
    MachineBasicBlock::iterator MIE = MBB.end();
    while (MII != MIE) {
      if (MII->isMetaInstruction()) {
        ++MII;
        continue;
      }
      if (isHardwareLoop(*MII)) {
        assert(MII->getOperand(0).isMBB() &&
               "Expect a basic block as loop operand");
        // Figure out which MBB that is the last one in the loop.
        MachineBasicBlock *LastMBB = MII->getOperand(0).getMBB();

        // The latch can be left without any non-branch instruction once
        // fixupLoopLatch removed its compare-and-branch (for example a loop
        // whose counter update was folded into a post-increment load in the
        // header). The loop end must still label an instruction of the loop:
        // put a NOP there, as for inline asm below, instead of stepping
        // before the start of the block.
        // The last instruction of the loop the code emits: with -g, debug
        // instructions follow it, which the empty latch and inline asm checks
        // below must not take for it
        MachineInstr *LastEmitted = nullptr;
        for (auto I = LastMBB->getFirstTerminator(); I != LastMBB->begin();) {
          --I;
          if (!I->isMetaInstruction()) {
            LastEmitted = &*I;
            break;
          }
        }
        if (LastEmitted == nullptr) {
          DebugLoc DL = MII->getDebugLoc();
          BuildMI(*LastMBB, LastMBB->getFirstTerminator(), DL,
                  RII->get(RISCV::ADDI), RISCV::X0).addReg(RISCV::X0)
                                        .addImm(0);
        }

        // Create a new basic block in the loop, and insert it after the
        // current last. It will be used to label the last instruction in the
        // loop.
        MachineBasicBlock::iterator instrToMove = --LastMBB->getFirstTerminator();

        // Inline ASM can contain multiple instructions, causing the loop to end
        // too early. Work around this by inserting a NOP at the end.
        if (LastEmitted != nullptr && LastEmitted->isInlineAsm()) {
          DebugLoc DL = instrToMove->getDebugLoc();
          BuildMI(*LastMBB, LastMBB->getFirstTerminator(), DL,
                  RII->get(RISCV::ADDI), RISCV::X0).addReg(RISCV::X0)
                                        .addImm(0);
          instrToMove = --LastMBB->getFirstTerminator();
        }

        MachineBasicBlock::iterator firstPossibleMove = LastMBB->getFirstNonPHI();
        MachineFunction *MF = LastMBB->getParent();
        auto LoopEnd = MF->CreateMachineBasicBlock();
        MF->insert(++LastMBB->getIterator(), LoopEnd);
        // Adopt the control flow.
        LoopEnd->transferSuccessors(LastMBB);
        LastMBB->addSuccessor(LoopEnd);
        // Put the last instruction of the loop in this new block, whose label
        // we will use to calculate the length of the hardware loop.
        while ((instrToMove->isTransient() ||
              instrToMove->isBranch()) && instrToMove != firstPossibleMove) {
          instrToMove--;
        }
        LoopEnd->splice(LoopEnd->begin(), LastMBB, instrToMove, LastMBB->end());
        LoopEnd->setLabelMustBeEmitted();

        // LoopEnd inherited the loop back edge to the header, which no
        // instruction takes: the hardware jumps back by itself at the end
        // address. Mark it with the zero-size PseudoLOOPend terminator (as
        // Hexagon marks its hardware loop end with ENDLOOP0), so that the
        // block's successors are explained by its terminators; branch
        // analysis treats the block as unanalyzable, like any block ending
        // in a target-specific loop branch. The asm printer emits nothing
        // for it, so addresses and the loop length computed below do not
        // change. It carries no source location: with -g it must not change
        // the line table, and the debug-info writer takes the last located
        // instruction of a block as the line the block leaves with (for
        // is_stmt on the successor, DwarfDebug::findForceIsStmtInstrs).
        MachineLoopInfo *MLI =
            &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
        if (MachineLoop *L = MLI->getLoopFor(LastMBB)) {
          MachineBasicBlock *Header = L->getHeader();
          if (LoopEnd->isSuccessor(Header))
            BuildMI(*LoopEnd, LoopEnd->getFirstTerminator(), DebugLoc(),
                    RII->get(RISCV::PseudoLOOPend))
                .addMBB(Header);
        }

        // The registers read by the moved instructions are live into
        // LoopEnd: compute its live-ins from its successors, as upstream
        // block-splitting code does (the block had none, which the machine
        // verifier reports as uses of undefined registers).
        LivePhysRegs LiveRegs;
        computeAndAddLiveIns(LiveRegs, *LoopEnd);

        // Update the loop setup instruction with the actual loop end.
        DebugLoc DL = MII->getDebugLoc();
        MachineInstrBuilder MIB = BuildMI(*MII->getParent(), MII,
            DL, RII->get(MII->getOpcode()));
        MIB.addMBB(LoopEnd);
        MIB.add(MII->getOperand(1));
        // Remove old
        MII = MII->getParent()->erase(MII);
      } else {
        ++MII;
      }
    }
  }

  // Second pass: Compute offset from start
  for (const MachineBasicBlock &MBB : MF) {
    BlockToInstOffset[&MBB] = InstOffset;
    for (const MachineInstr &MI : MBB) {
      InstOffset += getMISize(MI);
    }
  }
  
  // Third pass: Pad with nops if short, switch to separate instructions if too
  // long.
  for (MachineBasicBlock &MBB : MF) {
    InstOffset = BlockToInstOffset[&MBB];

    // Loop over all the instructions.
    MachineBasicBlock::iterator MII = MBB.begin();
    MachineBasicBlock::iterator MIE = MBB.end();
    while (MII != MIE) {
      unsigned InstSize = getMISize(*MII);
      if (MII->isMetaInstruction()) {
        ++MII;
        continue;
      }
      if (isHardwareLoop(*MII)) {
        unsigned offsetIncrease = 0;
        assert(MII->getOperand(0).isMBB() &&
               "Expect a basic block as loop operand");
        MachineBasicBlock *TargetBB = MII->getOperand(0).getMBB();

        unsigned Diff = AbsoluteDifference(InstOffset,
                                           BlockToInstOffset[TargetBB]);
        signed LoopLen = Diff - getMISize(*MII);
        // Adjust for too short or too long loops.
        MachineBasicBlock::iterator inspt = MII;
        DebugLoc DL = inspt->getDebugLoc();
        inspt++;

        // Handle loop lengths (address range).
        if (isHardwareLoopImm(*MII) && LoopLen > MaxLoopRangeImm) {
          // If the loop spans a larger address range than what can be supported
          // by lp.setupi (five bits for relative end address), we have to
          // switch to the separate lp.starti, lp.endi, and lp.counti
          // instructions.
          assert(MBB.succ_size() == 1 && "Too many successors!");
          assert(isHardwareLoopZero(*MII) || isHardwareLoopOne(*MII));
          MachineBasicBlock *LoopStartMBB = *MBB.succ_begin();
          MachineInstrBuilder Start;
          MachineInstrBuilder End;
          MachineInstrBuilder Count;
          // Expand into long loop setup instructions, depending on if it is
          // loop 0 or loop 1.
          if (isHardwareLoopZero(*MII)) {
            Start = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP0starti))
                .addMBB(LoopStartMBB);
            End = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP0endi))
                .addMBB(TargetBB);
            Count = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP0counti))
                .addImm(MII->getOperand(1).getImm());
          } else  if (isHardwareLoopOne(*MII)) {
            Start = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP1starti))
                .addMBB(LoopStartMBB);
            End = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP1endi))
                .addMBB(TargetBB);
            Count = BuildMI(MBB, inspt, DL, RII->get(RISCV::LOOP1counti))
                .addImm(MII->getOperand(1).getImm());
          }
          // Compute new loop length
          LoopLen += getMISize(*Start.getInstr());
          offsetIncrease += getMISize(*Start.getInstr());
          LoopLen += getMISize(*End.getInstr());
          offsetIncrease += getMISize(*Start.getInstr());
          LoopLen += getMISize(*Count.getInstr());
          offsetIncrease += getMISize(*Start.getInstr());
          LoopLen -= getMISize(*MII);
          offsetIncrease -= getMISize(*MII);
          // Take address for start block.
          LoopStartMBB->setMachineBlockAddressTaken();
          LoopStartMBB->setLabelMustBeEmitted();
          // This line is needed to set the hasAddressTaken flag on the
          // BasicBlock object.
          BlockAddress::get(
              const_cast<BasicBlock *>(LoopStartMBB->getBasicBlock()));
          // Remove old instruction.
          MII->eraseFromParent();
        }
        if (isHardwareLoopReg(*MII) && LoopLen > MaxLoopRangeReg) {
          // FIXME: If the loop spans a larger address range than what can fit
          //        in lp.setup instruction format (twelve bits), I am not sure
          //        what to do. We have no way of storing more information in
          //        any of the "long" instructions. We'd have to roll back,
          //        probably?
          errs().changeColor(raw_fd_ostream::Colors::RED, true);
          errs() << "UNHANDLED: Hardware Loop length " << LoopLen << " is "
                 << "higher than limit for lp.setup: " << MaxLoopRangeReg
                 << "\n";
          errs().resetColor();
          abort();
        }
        if (LoopLen < 4 && !HwLoopGCCLayout) {
          // Loop length is too small (must be at least two instructions): Fill
          // up with nops.
          // The nops go right after the setup, where the loop starts. The
          // setup is a terminator and a block may not continue after its
          // terminators (the machine verifier rejects it), so when the setup
          // ends its block, put the nops in a block of their own between it
          // and the block it falls into. Not at the start of that block:
          // other blocks may jump to its label and must still skip the nops.
          // The instructions and their addresses are the same as with the
          // nops in the setup's block.
          MachineBasicBlock *PadMBB = &MBB;
          MachineBasicBlock::iterator PadPt = inspt;
          MachineBasicBlock *Next = MBB.getNextNode();
          if (inspt == MBB.end() && Next && MBB.isSuccessor(Next)) {
            PadMBB = MF.CreateMachineBasicBlock();
            MF.insert(Next->getIterator(), PadMBB);
            MBB.replaceSuccessor(Next, PadMBB);
            PadMBB->addSuccessor(Next);
            PadPt = PadMBB->end();
          }
          while (LoopLen < 4) {
            MachineInstrBuilder NOP = BuildMI(*PadMBB, PadPt, DL,
                                              RII->get(RISCV::ADDI));
            NOP.addReg(RISCV::X0, RegState::Define);
            NOP.addReg(RISCV::X0);
            NOP.addImm(0);
            LoopLen += getMISize(*NOP.getInstr());
            offsetIncrease += getMISize(*NOP.getInstr());
          }
          if (PadMBB != &MBB) {
            LivePhysRegs LiveRegs;
            computeAndAddLiveIns(LiveRegs, *PadMBB);
          }
        }
        if (LoopLen < 4 && HwLoopGCCLayout) {
          // Loop length is too small (the end must be at least 4 bytes after
          // the start: two instructions). Pad as GAP9 GCC does: NOPs after
          // the last instruction, the last NOP being the new loop end, so a
          // one-instruction body runs one NOP per iteration (body; nop), not
          // two compressed ones in front of it (c.nop; c.nop; body).
          // LoopLen does not count the end instruction: it grows by the old
          // end and by every NOP but the last.
          MachineBasicBlock *OldEnd = TargetBB;
          MachineBasicBlock *NewEnd = MF.CreateMachineBasicBlock();
          MF.insert(std::next(OldEnd->getIterator()), NewEnd);
          NewEnd->transferSuccessors(OldEnd);
          OldEnd->addSuccessor(NewEnd);
          // The terminators (PseudoLOOPend) go with the end.
          NewEnd->splice(NewEnd->end(), OldEnd, OldEnd->getFirstTerminator(),
                         OldEnd->end());
          NewEnd->setLabelMustBeEmitted();
          for (const MachineInstr &MI : *OldEnd)
            LoopLen += getMISize(MI);
          auto AddNOP = [&](MachineBasicBlock &B) {
            MachineInstr *NOP = BuildMI(B, B.getFirstTerminator(), DL,
                                        RII->get(RISCV::ADDI), RISCV::X0)
                                    .addReg(RISCV::X0)
                                    .addImm(0);
            return getMISize(*NOP);
          };
          unsigned PadSize = 0;
          while (LoopLen < 4) {
            unsigned Size = AddNOP(*OldEnd);
            LoopLen += Size;
            PadSize += Size;
          }
          unsigned OldEndSize = 0;
          for (const MachineInstr &MI : *OldEnd)
            OldEndSize += getMISize(MI);
          BlockToInstOffset[NewEnd] = BlockToInstOffset[OldEnd] + OldEndSize;
          PadSize += AddNOP(*NewEnd);
          MII->getOperand(0).setMBB(NewEnd);
          LivePhysRegs LiveRegs;
          computeAndAddLiveIns(LiveRegs, *NewEnd);
          // The blocks after the new end moved by the NOPs.
          for (MachineBasicBlock *B = NewEnd->getNextNode(); B;
               B = B->getNextNode())
            BlockToInstOffset[B] += PadSize;
        }

        // If the changes to the loop instructions caused the length of the
        // basic block to increase, update the data structure to match.
        MII = inspt;
        // Without -pulp-hwloop-gcc-layout the increase counts as at most one
        // byte, as when it was held in a bool (the original layout).
        if (!HwLoopGCCLayout)
          offsetIncrease = offsetIncrease != 0;
        if (offsetIncrease > 0) {
          bool hasSeenOurselves = false;
          for (const MachineBasicBlock &otherBlock : MF) {
            // Increase the offset for all blocks after the current one.
            // Currently we just go through the basic blocks in order, and once
            // we have found the current basic block (MBB), we apply the change
            // to all blocks following.
            if (&MBB == &otherBlock) {
              hasSeenOurselves = true;
              continue;
            } else if (!hasSeenOurselves) {
              continue;
            }
            BlockToInstOffset[&otherBlock] += offsetIncrease;
          }
        }
      } else {
        ++MII;
      }
      InstOffset += InstSize;
    }
  }

  return Changed;
}
