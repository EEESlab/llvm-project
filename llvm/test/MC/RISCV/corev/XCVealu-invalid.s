# RUN: not llvm-mc -triple=riscv32 --mattr=+xcvealu %s 2>&1 \
# RUN:        | FileCheck %s --check-prefixes=CHECK-ERROR

cv.add.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.add.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.add.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.add.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.add.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.add.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.sub.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.sub.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.sub.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.sub.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.sub.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.and.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.and.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.and.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.and.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.and.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.or.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:9: error: register must be even

cv.or.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:13: error: register must be even

cv.or.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:17: error: register must be even

cv.or.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:17: error: invalid operand for instruction

cv.or.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.xor.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.xor.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.xor.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.xor.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.xor.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.min.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.min.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.min.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.min.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.min.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.minu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.minu.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.minu.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:19: error: register must be even

cv.minu.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.minu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.max.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.max.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.max.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.max.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.max.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.maxu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.maxu.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.maxu.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:19: error: register must be even

cv.maxu.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.maxu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sll.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.sll.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.sll.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.sll.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.sll.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.srl.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.srl.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.srl.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.srl.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.srl.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sra.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.sra.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.sra.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.sra.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.sra.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.abs.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.abs.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.abs.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.abs.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.abs.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.slt.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.slt.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.slt.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.slt.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.slt.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.sltu.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.sltu.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:19: error: register must be even

cv.sltu.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.sltu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sltu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.seq.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.seq.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.seq.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.seq.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.seq.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.sne.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.sne.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.sne.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.sne.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sne.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.slet.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.slet.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:19: error: register must be even

cv.slet.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.slet.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.slet.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.sletu.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:16: error: register must be even

cv.sletu.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:20: error: register must be even

cv.sletu.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.sletu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sletu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:24: error: invalid operand for instruction

cv.cnt.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.cnt.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.cnt.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.cnt.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.exths.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.exths.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.exths.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.exths.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.exthz.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.exthz.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.exthz.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.exthz.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.extbs.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.extbs.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.extbs.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.extbs.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.extbz.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.extbz.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.extbz.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.extbz.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.extws.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.extws.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.extws.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.extws.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.extwz.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:12: error: register must be even

cv.extwz.d a0, 0
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.extwz.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.extwz.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.slli.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.slli.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.slli.d a0, a2, 32
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.slli.d a0, a2, -1
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.slli.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.slli.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.slli.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.srli.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.srli.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.srli.d a0, a2, 32
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srli.d a0, a2, -1
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srli.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srli.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.srli.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.srai.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.srai.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.srai.d a0, a2, 32
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srai.d a0, a2, -1
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srai.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [0, 31]

cv.srai.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.srai.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.addi.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.addi.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.addi.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.addi.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.addi.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.addi.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.addi.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.xori.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.xori.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.xori.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.xori.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.xori.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.xori.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.xori.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.ori.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.ori.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.ori.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:18: error: immediate must be an integer in the range [-16, 15]

cv.ori.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:18: error: immediate must be an integer in the range [-16, 15]

cv.ori.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:18: error: immediate must be an integer in the range [-16, 15]

cv.ori.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.ori.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:21: error: invalid operand for instruction

cv.andi.d a1, a2, 5
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.andi.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.andi.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.andi.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.andi.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.andi.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.andi.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.slti.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.slti.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.slti.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.slti.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: immediate must be an integer in the range [-16, 15]

cv.slti.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.slti.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.sltiu.d a0, a3, 5
# CHECK-ERROR: :[[@LINE-1]]:16: error: register must be even

cv.sltiu.d a0, a2, 16
# CHECK-ERROR: :[[@LINE-1]]:20: error: immediate must be an integer in the range [-16, 15]

cv.sltiu.d a0, a2, -17
# CHECK-ERROR: :[[@LINE-1]]:20: error: immediate must be an integer in the range [-16, 15]

cv.sltiu.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:20: error: immediate must be an integer in the range [-16, 15]

cv.sltiu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sltiu.d a0, a2, 5, 6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.mulu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.mulu.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.mulu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.muls.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.muls.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.muls.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.muls.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.mulhu.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.mulhu.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.mulhu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulhu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:24: error: invalid operand for instruction

cv.mulhs.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:16: error: invalid operand for instruction

cv.mulhs.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:20: error: invalid operand for instruction

cv.mulhs.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulhs.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:24: error: invalid operand for instruction

cv.macu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.macu.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.macu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.macu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.mac.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.mac.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.mac.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mac.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.msuu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:11: error: register must be even

cv.msuu.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.msuu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.msuu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction

cv.msu.d a1, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:10: error: register must be even

cv.msu.d a0, 0, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.msu.d a0, a2
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.msu.d a0, a2, a4, a6
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.mv.d a1, a2
# CHECK-ERROR: :[[@LINE-1]]:9: error: register must be even

cv.mv.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:13: error: register must be even

cv.mv.d a0, a2, 0
# CHECK-ERROR: :[[@LINE-1]]:17: error: invalid operand for instruction

cv.seqz.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.seqz.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.snez.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.snez.d a0, a2, a4
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.sltz.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.sltz.d a0
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.sgtz.d a0, a3
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.sgtz.d a0, 1
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.sgt.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:14: error: register must be even

cv.sgt.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:18: error: register must be even

cv.sgtu.d a0, a3, a4
# CHECK-ERROR: :[[@LINE-1]]:15: error: register must be even

cv.sgtu.d a0, a2, a5
# CHECK-ERROR: :[[@LINE-1]]:19: error: register must be even
