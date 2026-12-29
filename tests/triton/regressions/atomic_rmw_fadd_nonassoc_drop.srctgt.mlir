// Upstream Triton regression: python/test/unit/language/test_core.py (test_atomic_rmw fadd)
// Dropping a second atomic_rmw fadd with -0.0 or finite delta miscompiles global memory.
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%p: !tt.ptr<f32>, %a: f32) {
    %c1 = arith.constant 1.0 : f32
    %r0 = tt.atomic_rmw fadd, relaxed, gpu, %p, %a : (!tt.ptr<f32>, f32) -> f32
    %r1 = tt.atomic_rmw fadd, relaxed, gpu, %p, %c1 : (!tt.ptr<f32>, f32) -> f32
    tt.return
  }

  tt.func public @tgt(%p: !tt.ptr<f32>, %a: f32) {
    %r0 = tt.atomic_rmw fadd, relaxed, gpu, %p, %a : (!tt.ptr<f32>, f32) -> f32
    tt.return
  }
}
