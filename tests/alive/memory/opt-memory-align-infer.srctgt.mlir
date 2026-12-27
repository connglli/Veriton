// Ported from Alive2: alive-tv/opt-memory/align-infer.srctgt.ll
// Masking a 4-byte aligned pointer with -8 yields an 8-byte aligned pointer.
module {
  tt.func public @src(%p: !tt.ptr<i32> {tt.divisibility = 4 : i32}) -> i64 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %m = arith.constant -8 : i64
    %p2i = arith.andi %ip, %m : i64
    %c8 = arith.constant 8 : i64
    %rem = arith.remui %p2i, %c8 : i64
    tt.return %rem : i64
  }
  tt.func public @tgt(%p: !tt.ptr<i32> {tt.divisibility = 4 : i32}) -> i64 {
    %z = arith.constant 0 : i64
    tt.return %z : i64
  }
}
