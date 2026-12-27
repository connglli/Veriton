// Ported from Alive2: alive-tv/smin.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%v0: i8, %v1: i8) -> i8 {
    %cmp = arith.cmpi slt, %v0, %v1 : i8
    %r = arith.select %cmp, %v0, %v1 : i8
    tt.return %r : i8
  }
  tt.func public @tgt(%v0: i8, %v1: i8) -> i8 {
    %r = arith.minsi %v0, %v1 : i8
    tt.return %r : i8
  }
}
