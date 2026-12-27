// Ported from Alive2: alive-tv/poison.srctgt.ll
module {
  tt.func public @src() -> i32 {
    %p = ub.poison : i32
    tt.return %p : i32
  }
  tt.func public @tgt() -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
