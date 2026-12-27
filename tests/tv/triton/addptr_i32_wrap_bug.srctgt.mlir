// Splitting addptr(%p, %a +_i32 %b) into addptr(addptr(%p, %a), %b) miscompiles on i32 overflow.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i8>, %a: i32) -> i64 {
    %c1 = arith.constant 1 : i32
    %s = arith.addi %a, %c1 : i32
    %q = tt.addptr %p, %s : !tt.ptr<i8>, i32
    %r = tt.ptr_to_int %q : !tt.ptr<i8> -> i64
    tt.return %r : i64
  }
  tt.func public @tgt(%p: !tt.ptr<i8>, %a: i32) -> i64 {
    %c1 = arith.constant 1 : i32
    %q1 = tt.addptr %p, %a : !tt.ptr<i8>, i32
    %q2 = tt.addptr %q1, %c1 : !tt.ptr<i8>, i32
    %r = tt.ptr_to_int %q2 : !tt.ptr<i8> -> i64
    tt.return %r : i64
  }
}
