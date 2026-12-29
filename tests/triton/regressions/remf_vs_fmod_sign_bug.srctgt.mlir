// Upstream Triton regression: arith.remf uses C fmod (truncation toward zero) semantics.
// Using floor-based modulo instead of trunc-based remf diverges on negative dividends.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%x: f32) -> f32 {
    %c3 = arith.constant 3.0 : f32
    %r = arith.remf %x, %c3 : f32
    tt.return %r : f32
  }

  tt.func public @tgt(%x: f32) -> f32 {
    %c3 = arith.constant 3.0 : f32
    %q = arith.divf %x, %c3 : f32
    %fl = math.floor %q : f32
    %p = arith.mulf %fl, %c3 : f32
    %r = arith.subf %x, %p : f32
    tt.return %r : f32
  }
}
