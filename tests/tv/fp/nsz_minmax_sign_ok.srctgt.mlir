// Per MLIR ArithOps.td and LLVM/Alive2 semantics, fastmath<nsz> on minimumf
// only affects opposite-sign zero inputs; with a non-zero operand 1.0, adding
// fastmath<nsz> preserves exact signed-zero semantics.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @src(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %r = arith.minimumf %x, %one : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %r = arith.minimumf %x, %one fastmath<nsz> : f32
    tt.return %r : f32
  }
}
