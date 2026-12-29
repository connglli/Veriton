// Upstream Triton regression: python/test/unit/language/test_core.py (test_atomic_cas)
// Swapping expected and desired operands of tt.atomic_cas writes the wrong value to memory.
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%p: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {
    %old = tt.atomic_cas acq_rel, gpu, %p, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %old : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {
    %old = tt.atomic_cas acq_rel, gpu, %p, %val, %cmp : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %old : i32
  }
}
