// Ported from Alive2: alive-tv/params/func-fail.src.ll
// TEST-ARGS: --func=c
// ERROR: Value mismatch
module {
  tt.func public @a() -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
  tt.func public @b() -> i32 {
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
  tt.func public @c() -> i32 {
    %c2 = arith.constant 2 : i32
    tt.return %c2 : i32
  }
}
