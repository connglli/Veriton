// Ported from Alive2: alive-tv/memory/gep-null.src.ll
// ERROR: Value mismatch
module {
  tt.func public @src() -> i64 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i32>
    %off = arith.constant 0 : i8
    %p2 = tt.addptr %null, %off : !tt.ptr<i32>, i8
    %v = tt.ptr_to_int %p2 : !tt.ptr<i32> -> i64
    %c3 = arith.constant 3 : i64
    %v2 = arith.addi %v, %c3 : i64
    tt.return %v2 : i64
  }
  tt.func public @tgt() -> i64 {
    %c4 = arith.constant 4 : i64
    tt.return %c4 : i64
  }
}
