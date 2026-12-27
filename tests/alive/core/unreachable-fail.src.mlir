// Ported from Alive2: alive-tv/unreachable-fail.src.ll
// ERROR: Source is more defined than target
module {
  tt.func public @f() -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
