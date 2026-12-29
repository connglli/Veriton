// Upstream Triton regression: python/test/unit/language/test_core.py (test_load_store_same_ptr)
// Moving a load ahead of a store to the same pointer reads stale memory instead of the stored value.
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %r = tt.load %p : !tt.ptr<i32>
    tt.store %p, %v : !tt.ptr<i32>
    tt.return %r : i32
  }
}
