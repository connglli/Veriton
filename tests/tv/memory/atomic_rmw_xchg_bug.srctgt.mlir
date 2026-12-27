// Dropping write-back in atomic_rmw xchg causes global memory mismatch.
// ERROR: Mismatch in global memory
// EXPECT-EVAL: CONFIRMED_MEM
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %old = tt.atomic_rmw exch, relaxed, gpu, %p, %v : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %old = tt.load %p : !tt.ptr<i32>
    tt.return %old : i32
  }
}
