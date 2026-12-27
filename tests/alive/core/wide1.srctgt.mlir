// Ported from Alive2: alive-tv/wide1.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i128) -> i128 {
    %c5 = arith.constant 5 : i128
    %r = arith.shrui %x, %c5 : i128
    tt.return %r : i128
  }
  tt.func public @tgt(%x: i128) -> i128 {
    %c32 = arith.constant 32 : i128
    %r = arith.divui %x, %c32 : i128
    tt.return %r : i128
  }
}
