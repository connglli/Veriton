// Ported from Alive2: alive-tv/attrs/range-param-unused-narrow.srctgt.ll
// ERROR: Source is more defined than target
// Narrowing range(4, 10) to range(4, 8) introduces UB for 8 and 9.
module {
  tt.func public @src(%x: i8) -> i8 {
    %c4 = arith.constant 4 : i8
    %c6 = arith.constant 6 : i8
    %d = arith.subi %x, %c4 : i8
    %in = arith.cmpi ult, %d, %c6 : i8
    llvm.intr.assume %in : i1
    %z = arith.constant 0 : i8
    tt.return %z : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    %c4 = arith.constant 4 : i8
    %d = arith.subi %x, %c4 : i8
    %in = arith.cmpi ult, %d, %c4 : i8
    llvm.intr.assume %in : i1
    %z = arith.constant 0 : i8
    tt.return %z : i8
  }
}
