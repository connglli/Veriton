// Upstream Triton regression: test/Triton/combine.mlir (@test_combine_dot_add_pattern)
// Folding addf(dot(a, b, 0), d) into dot(a, b, d) is unsound in strict IEEE FP
// because floating-point accumulation is non-associative (e.g., d = -0.0 or cancellation).
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %d: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %dot = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    %res = arith.addf %dot, %d : tensor<2x2xf32>
    tt.return %res : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %d: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %res = tt.dot %a, %b, %d, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    tt.return %res : tensor<2x2xf32>
  }
}
