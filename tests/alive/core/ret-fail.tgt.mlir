// Ported from Alive2: alive-tv/ret-fail.tgt.ll
module {
  tt.func public @f() -> i8 {
    %c2 = arith.constant 2 : i8
    tt.return %c2 : i8
  }
}
