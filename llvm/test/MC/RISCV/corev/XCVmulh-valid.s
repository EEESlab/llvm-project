# RUN: llvm-mc -triple=riscv32 --mattr=+xcvmulh -M no-aliases -show-encoding %s \
# RUN:        | FileCheck %s --check-prefixes=CHECK-ENCODING,CHECK-INSTR
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+xcvmulh < %s \
# RUN:     | llvm-objdump --mattr=+xcvmulh -M no-aliases -d -r - \
# RUN:     | FileCheck --check-prefix=CHECK-INSTR %s
# RUN: not llvm-mc -triple riscv32 %s 2>&1 \
# RUN:     | FileCheck -check-prefix=CHECK-NO-EXT %s

cv.mulhr t0, t1, t2
# CHECK-INSTR: cv.mulhr t0, t1, t2
# CHECK-ENCODING: [0xab,0x32,0x73,0xa4]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhr a0, a1, a2
# CHECK-INSTR: cv.mulhr a0, a1, a2
# CHECK-ENCODING: [0x2b,0xb5,0xc5,0xa4]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhr t0, t1, zero
# CHECK-INSTR: cv.mulhr t0, t1, zero
# CHECK-ENCODING: [0xab,0x32,0x03,0xa4]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhr zero, zero, zero
# CHECK-INSTR: cv.mulhr zero, zero, zero
# CHECK-ENCODING: [0x2b,0x30,0x00,0xa4]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulha t0, t1, t2
# CHECK-INSTR: cv.mulha t0, t1, t2
# CHECK-ENCODING: [0xab,0x32,0x73,0xa8]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulha a0, a1, a2
# CHECK-INSTR: cv.mulha a0, a1, a2
# CHECK-ENCODING: [0x2b,0xb5,0xc5,0xa8]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulha t0, t1, zero
# CHECK-INSTR: cv.mulha t0, t1, zero
# CHECK-ENCODING: [0xab,0x32,0x03,0xa8]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulha zero, zero, zero
# CHECK-INSTR: cv.mulha zero, zero, zero
# CHECK-ENCODING: [0x2b,0x30,0x00,0xa8]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhar t0, t1, t2
# CHECK-INSTR: cv.mulhar t0, t1, t2
# CHECK-ENCODING: [0xab,0x32,0x73,0xac]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhar a0, a1, a2
# CHECK-INSTR: cv.mulhar a0, a1, a2
# CHECK-ENCODING: [0x2b,0xb5,0xc5,0xac]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhar t0, t1, zero
# CHECK-INSTR: cv.mulhar t0, t1, zero
# CHECK-ENCODING: [0xab,0x32,0x03,0xac]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}

cv.mulhar zero, zero, zero
# CHECK-INSTR: cv.mulhar zero, zero, zero
# CHECK-ENCODING: [0x2b,0x30,0x00,0xac]
# CHECK-NO-EXT: instruction requires the following: 'XCVmulh' (CORE-V High-Half Multiply){{$}}
