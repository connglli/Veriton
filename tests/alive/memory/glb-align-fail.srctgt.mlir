// Ported from Alive2: alive-tv/memory/glb-align-fail.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: !tt.ptr<i32> {tt.divisibility = 4 : i32}) -> i32 {
    %i64 = tt.ptr_to_int %x : !tt.ptr<i32> -> i64
    %i = arith.trunci %i64 : i64 to i32
    %c4 = arith.constant 4 : i32
    %r = arith.remui %i, %c4 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: !tt.ptr<i32> {tt.divisibility = 4 : i32}) -> i32 {
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
}
