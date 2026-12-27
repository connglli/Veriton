// Ported from Alive2: alive-tv/attrs/range-param-poison.srctgt.ll
// Without noundef, a value outside range(1, 2) is poison, which 1 refines.
module {
  tt.func public @src(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    %d = arith.subi %x, %c1 : i8
    %in = arith.cmpi ult, %d, %c1 : i8
    %p = ub.poison : i8
    %v = arith.select %in, %x, %p : i8
    tt.return %v : i8
  }
  tt.func public @tgt(%x: i8) -> i8 {
    %c1 = arith.constant 1 : i8
    tt.return %c1 : i8
  }
}
