// Upstream Triton regression: test/Triton/canonicalize.mlir (@fp_to_fp_neg_zero_fold)
// Converting -0.0:f32 to f8E4M3FN preserves negative zero (0x80); folding to +0.0 miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src() -> tensor<4xf8E4M3FN> {
    %nz = arith.constant dense<-0.0> : tensor<4xf32>
    %r = tt.fp_to_fp %nz, rounding = rtne : tensor<4xf32> -> tensor<4xf8E4M3FN>
    tt.return %r : tensor<4xf8E4M3FN>
  }

  tt.func public @tgt() -> tensor<4xf8E4M3FN> {
    %pz = arith.constant dense<0.0> : tensor<4xf8E4M3FN>
    tt.return %pz : tensor<4xf8E4M3FN>
  }
}
