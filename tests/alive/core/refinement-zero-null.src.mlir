// Ported from Alive2: alive-tv/refinement/zero-null.src.ll
module {
  tt.func public @f(%p: !tt.ptr<i64>) {
    %c0 = arith.constant 0 : i64
    tt.store %p, %c0 : !tt.ptr<i64>
    tt.return
  }
  tt.func public @f2(%p: !tt.ptr<i64>) {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %ni = tt.ptr_to_int %null : !tt.ptr<i8> -> i64
    tt.store %p, %ni : !tt.ptr<i64>
    tt.return
  }
}
