// Upstream Triton regression: python/test/unit/language/test_core.py (test_atomic_cas)
// Unconditionally writing desired value (atomic_rmw exch) instead of atomic_cas corrupts memory on miss.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {
    %old = tt.atomic_cas acq_rel, gpu, %p, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %old : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {
    %old = tt.atomic_rmw exch, acq_rel, gpu, %p, %val : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
}
