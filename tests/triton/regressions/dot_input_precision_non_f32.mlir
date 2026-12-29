// Upstream Triton spec (TritonOps.td): tt.dot inputPrecision only applies to f32 inputs;
// for f16/bf16/fp8/i8 inputs, inputPrecision = tf32 is ignored by Triton.
// RUN: %veriton-tv --passes=triton-combine,canonicalize,cse --func=dot_f16_tf32 %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --passes=triton-combine,canonicalize,cse --func=dot_i8_tf32 %s | grep -q "Transformation seems to be correct!"
// RUN: not %veriton-tv --passes=triton-combine,canonicalize,cse --func=dot_f32_tf32 %s | grep -q "Approximations used: dot_non_ieee"
// RUN: %veriton-eval --eval --func=dot_f16_tf32 %s | grep -q "Outcome: OK"
module {
  tt.func public @dot_f16_tf32(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = tf32 : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }

  tt.func public @dot_i8_tf32(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %z = arith.constant dense<0> : tensor<2x2xi32>
    %c = tt.dot %a, %b, %z, inputPrecision = tf32 : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %c : tensor<2x2xi32>
  }

  tt.func public @dot_f32_tf32(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = tf32 : tensor<2x2xf32> * tensor<2x2xf32> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
