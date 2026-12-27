// Ported from Alive2: alive-tv/ret-fail.src.ll
// ERROR: Value mismatch
module {
  tt.func public @f() -> i8 {
    %c1 = arith.constant 1 : i8
    tt.return %c1 : i8
  }
}
