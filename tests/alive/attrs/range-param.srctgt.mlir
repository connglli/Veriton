// Ported from Alive2: alive-tv/attrs/range-param.srctgt.ll
// range(i8 1, 2) constrains %x to 1.
module {
  tt.func public @src(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %d = arith.subi %x, %c1 : i8
    %in = arith.cmpi ult, %d, %c1 : i8
    llvm.intr.assume %in : i1
    tt.return %x : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    tt.return %c1 : i8
  }
}
