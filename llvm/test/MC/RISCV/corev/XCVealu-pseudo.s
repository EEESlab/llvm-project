# RUN: llvm-mc %s -triple=riscv32 --mattr=+xcvealu -M no-aliases \
# RUN:     | FileCheck -check-prefix=CHECK-S-OBJ-NOALIAS %s
# RUN: llvm-mc %s -triple=riscv32 --mattr=+xcvealu \
# RUN:     | FileCheck -check-prefix=CHECK-S-OBJ %s
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+xcvealu < %s \
# RUN:     | llvm-objdump --mattr=+xcvealu --no-print-imm-hex -d -r -M no-aliases - \
# RUN:     | FileCheck -check-prefix=CHECK-S-OBJ-NOALIAS %s
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+xcvealu < %s \
# RUN:     | llvm-objdump --mattr=+xcvealu --no-print-imm-hex -d -r - \
# RUN:     | FileCheck -check-prefix=CHECK-S-OBJ %s

# The pseudo instructions of the GAP assembler for the 64-bit instructions.
# CHECK-S-OBJ-NOALIAS      Match the .s and objdump output with aliases disabled
# CHECK-S-OBJ              Match the .s and objdump output with aliases enabled

# CHECK-S-OBJ-NOALIAS: cv.addi.d a0, a2, 0
# CHECK-S-OBJ: cv.mv.d a0, a2
cv.mv.d a0, a2
# CHECK-S-OBJ-NOALIAS: cv.addi.d a4, a6, 0
# CHECK-S-OBJ: cv.mv.d a4, a6
cv.addi.d a4, a6, 0

# CHECK-S-OBJ-NOALIAS: cv.sltiu.d a1, a2, 1
# CHECK-S-OBJ: cv.seqz.d a1, a2
cv.seqz.d a1, a2
# CHECK-S-OBJ-NOALIAS: cv.sltiu.d a3, a4, 1
# CHECK-S-OBJ: cv.seqz.d a3, a4
cv.sltiu.d a3, a4, 1

# CHECK-S-OBJ-NOALIAS: cv.sltu.d a1, zero, a2
# CHECK-S-OBJ: cv.snez.d a1, a2
cv.snez.d a1, a2
# CHECK-S-OBJ-NOALIAS: cv.sltu.d a3, zero, a4
# CHECK-S-OBJ: cv.snez.d a3, a4
cv.sltu.d a3, zero, a4

# CHECK-S-OBJ-NOALIAS: cv.slt.d a1, a2, zero
# CHECK-S-OBJ: cv.sltz.d a1, a2
cv.sltz.d a1, a2
# CHECK-S-OBJ-NOALIAS: cv.slt.d a3, a4, zero
# CHECK-S-OBJ: cv.sltz.d a3, a4
cv.slt.d a3, a4, zero

# CHECK-S-OBJ-NOALIAS: cv.slt.d a1, zero, a2
# CHECK-S-OBJ: cv.sgtz.d a1, a2
cv.sgtz.d a1, a2
# CHECK-S-OBJ-NOALIAS: cv.slt.d a3, zero, a4
# CHECK-S-OBJ: cv.sgtz.d a3, a4
cv.slt.d a3, zero, a4

# CHECK-S-OBJ-NOALIAS: cv.slt.d a1, a4, a2
# CHECK-S-OBJ: cv.slt.d a1, a4, a2
cv.sgt.d a1, a2, a4

# CHECK-S-OBJ-NOALIAS: cv.sltu.d a1, a4, a2
# CHECK-S-OBJ: cv.sltu.d a1, a4, a2
cv.sgtu.d a1, a2, a4
