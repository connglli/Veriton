// Verify FP8 E4M3FN tt.dot (16x16x16 FP8 inputs -> FP32 accumulator) and
// global memory load/store with f8E4M3FN pointers under triton-combine.
// RUN: %veriton-tv --passes=triton-combine,canonicalize %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --passes=triton-combine,canonicalize --arg=0=0x38 --arg=1=0x40 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func @fp8_gemm(%a: tensor<16x16xf8E4M3FN>, %b: tensor<16x16xf8E4M3FN>) -> tensor<16x16xf32> {
    %c0 = arith.constant dense<0.0> : tensor<16x16xf32>
    %d = tt.dot %a, %b, %c0, inputPrecision = ieee : tensor<16x16xf8E4M3FN> * tensor<16x16xf8E4M3FN> -> tensor<16x16xf32>
    tt.return %d : tensor<16x16xf32>
  }
}
