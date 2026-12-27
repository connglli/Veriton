// Ported from Alive2: alive-tv/memory/nullptr.src.ll
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %i64 = tt.ptr_to_int %null : !tt.ptr<i8> -> i64
    %i = arith.trunci %i64 : i64 to i32
    tt.return %i : i32
  }
  tt.func public @tgt() -> i32 {
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
