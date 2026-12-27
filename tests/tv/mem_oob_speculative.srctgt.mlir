// Speculative unmasked tt.load introduces OOB read UB when %cond is false.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_OOB_READ_UB
module {
  tt.func public @src(%p: !tt.ptr<i32>, %cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %v = tt.load %p, %cond, %c0 : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %v = tt.load %p : !tt.ptr<i32>
    %r = arith.select %cond, %v, %c0 : i32
    tt.return %r : i32
  }
}
