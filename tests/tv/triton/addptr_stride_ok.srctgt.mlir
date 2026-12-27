// Sound: addptr(%p : !tt.ptr<i32>, k) advances address by k * 4 bytes.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %k: i64) -> i64 {
    %q = tt.addptr %p, %k : !tt.ptr<i32>, i64
    %r = tt.ptr_to_int %q : !tt.ptr<i32> -> i64
    tt.return %r : i64
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %pi = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %off = arith.muli %k, %c4 : i64
    %r = arith.addi %pi, %off : i64
    tt.return %r : i64
  }
}
