// Ported from Alive2: alive-tv/name-collision.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%arg0: i32, %arg1: i32) -> i32 {
    %r = arith.subi %arg0, %arg1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%arg0: i32, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
