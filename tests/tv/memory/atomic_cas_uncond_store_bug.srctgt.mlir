// Unsound: replacing atomic_cas with unconditional store miscompiles when old != cmp (confirmed by veriton-eval).
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>, %init: i32, %cmp: i32, %val: i32) -> i32 {
    tt.store %p, %init : !tt.ptr<i32>
    %old = tt.atomic_cas acq_rel, gpu, %p, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    %cur = tt.atomic_load relaxed, gpu, %p : (!tt.ptr<i32>) -> i32
    %sum = arith.addi %old, %cur : i32
    tt.return %sum : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %init: i32, %cmp: i32, %val: i32) -> i32 {
    tt.store %p, %val : !tt.ptr<i32>
    %sum = arith.addi %init, %val : i32
    tt.return %sum : i32
  }
}
