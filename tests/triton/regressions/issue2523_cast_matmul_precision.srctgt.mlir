// Upstream Triton regression: python/test/regression/test_cast_matmul.py (issue #2523)
// Mixed-precision matmul promoting i8 -> f32 before dot vs truncating to f16 first
// overflows/loses precision on large f32 inputs.
// TEST-ARGS: --concrete-precheck
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xi8>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %af = arith.sitofp %a : tensor<2x2xi8> to tensor<2x2xf32>
    %out = tt.dot %af, %b, %z, inputPrecision = ieee : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }

  tt.func public @tgt(%a: tensor<2x2xi8>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %af = arith.sitofp %a : tensor<2x2xi8> to tensor<2x2xf16>
    %bf = arith.truncf %b : tensor<2x2xf32> to tensor<2x2xf16>
    %out = tt.dot %af, %bf, %z, inputPrecision = ieee : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    tt.return %out : tensor<2x2xf32>
  }
}
