// Ported from Alive2: alive-tv/unreachable-2.tgt.ll
module {
  tt.func public @f() -> i32 {
    %c2 = arith.constant 2 : i32
    tt.return %c2 : i32
  }
}
