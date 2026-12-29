// Upstream Triton regression: python/test/unit/language/test_core.py (test_atomic_rmw_predicate)
// Dropping the predicate mask on tt.atomic_rmw introduces OOB UB and spurious memory updates.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32, %m: i1) -> i32 {
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %v, %m : (!tt.ptr<i32>, i32, i1) -> i32
    tt.return %old : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32, %m: i1) -> i32 {
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %v : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
}
