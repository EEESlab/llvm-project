# RUN: not llvm-mc -triple=riscv32 --mattr=+xcvmulh %s 2>&1 \
# RUN:        | FileCheck %s --check-prefixes=CHECK-ERROR

cv.mulhr t0, t1, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.mulhr t0, 0, t2
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.mulhr 0, t1, t2
# CHECK-ERROR: :[[@LINE-1]]:10: error: invalid operand for instruction

cv.mulhr t0, t1
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulhr t0, t1, t2, t3
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.mulha t0, t1, 0
# CHECK-ERROR: :[[@LINE-1]]:18: error: invalid operand for instruction

cv.mulha t0, 0, t2
# CHECK-ERROR: :[[@LINE-1]]:14: error: invalid operand for instruction

cv.mulha 0, t1, t2
# CHECK-ERROR: :[[@LINE-1]]:10: error: invalid operand for instruction

cv.mulha t0, t1
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulha t0, t1, t2, t3
# CHECK-ERROR: :[[@LINE-1]]:22: error: invalid operand for instruction

cv.mulhar t0, t1, 0
# CHECK-ERROR: :[[@LINE-1]]:19: error: invalid operand for instruction

cv.mulhar t0, 0, t2
# CHECK-ERROR: :[[@LINE-1]]:15: error: invalid operand for instruction

cv.mulhar 0, t1, t2
# CHECK-ERROR: :[[@LINE-1]]:11: error: invalid operand for instruction

cv.mulhar t0, t1
# CHECK-ERROR: :[[@LINE-1]]:1: error: too few operands for instruction

cv.mulhar t0, t1, t2, t3
# CHECK-ERROR: :[[@LINE-1]]:23: error: invalid operand for instruction
