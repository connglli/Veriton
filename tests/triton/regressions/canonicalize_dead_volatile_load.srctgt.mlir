// Upstream Triton regression: test/Triton/canonicalize.mlir (@dead_load)
// Eliminating a dead volatile load violates volatile access trace refinement.
// ERROR: Volatile
module {
  tt.func public @src(%ptr: !tt.ptr<f32>) {
    %0 = tt.load %ptr {isVolatile = true} : !tt.ptr<f32>
    tt.return
  }

  tt.func public @tgt(%ptr: !tt.ptr<f32>) {
    tt.return
  }
}
