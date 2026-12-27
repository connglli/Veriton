// Ported from Alive2: alive-tv/attrs/range-param-unused.srctgt.ll
// %x is unused in src, but range(4, 8) is still assumed there, so tgt may assume it.
module {
  tt.func public @src(%x: i8) -> i8 {
    %c4 = arith.constant 4 : i8
    %d = arith.subi %x, %c4 : i8
    %in = arith.cmpi ult, %d, %c4 : i8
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
