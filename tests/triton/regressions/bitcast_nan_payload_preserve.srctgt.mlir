// Upstream Triton regression: python/test/unit/language/test_core.py (test_bitcast)
// NaN payloads are preserved bit-for-bit through load -> bitcast -> store; inserting an
// arithmetic addf(x, -0.0) canonicalizes NaN payloads and breaks bitwise memory refinement.
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %x = tt.load %in : !tt.ptr<f32>
    %xi = tt.bitcast %x : f32 -> i32
    %xf = tt.bitcast %xi : i32 -> f32
    tt.store %out, %xf : !tt.ptr<f32>
    tt.return
  }

  tt.func public @tgt(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %nz = arith.constant -0.0 : f32
    %x = tt.load %in : !tt.ptr<f32>
    %y = arith.addf %x, %nz : f32
    tt.store %out, %y : !tt.ptr<f32>
    tt.return
  }
}
