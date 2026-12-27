// Ported from Alive2: alive-tv/bigint.srctgt.ll
// Shift amount 2^64 + 1 exceeds bitwidth 256 -> result is poison.
module {
  tt.func public @src() -> i256 {
    %c2 = arith.constant 2 : i256
    %sh = arith.constant 18446744073709551617 : i256
    %r1 = arith.shrui %c2, %sh : i256
    tt.return %r1 : i256
  }
  tt.func public @tgt() -> i256 {
    %p = ub.poison : i256
    tt.return %p : i256
  }
}
