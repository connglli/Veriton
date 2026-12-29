// Upstream Triton regression: python/test/unit/language/test_core.py (test_atomic_load_store)
// Reading a masked-off atomic_load yields poison instead of 0.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%p: !tt.ptr<i32>, %m: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %v = tt.atomic_load relaxed, gpu, %p, %m : (!tt.ptr<i32>, i1) -> i32
    %r = arith.select %m, %v, %c0 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %m: i1) -> i32 {
    %v = tt.atomic_load relaxed, gpu, %p, %m : (!tt.ptr<i32>, i1) -> i32
    tt.return %v : i32
  }
}
