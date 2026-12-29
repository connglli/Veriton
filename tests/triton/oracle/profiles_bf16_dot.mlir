// Upstream Triton multi-profile test: bf16 IEEE dot compiles across NVIDIA Ampere/Hopper/Blackwell & AMD CDNA3/4.
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm80 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=sm100 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=gfx942 %s | grep -q "COMPILED profile="
module {
  tt.func public @k_bf16_dot(%A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %C: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %off = tt.reshape %r : tensor<256xi32> -> tensor<16x16xi32>
    %ab = tt.splat %A : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
    %ap = tt.addptr %ab, %off : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    %a = tt.load %ap : tensor<16x16x!tt.ptr<bf16>>
    %bb = tt.splat %B : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
    %bp = tt.addptr %bb, %off : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    %b = tt.load %bp : tensor<16x16x!tt.ptr<bf16>>
    %z = arith.constant dense<0.0> : tensor<16x16xf32>
    %c = tt.dot %a, %b, %z, inputPrecision = ieee : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    %cb = tt.splat %C : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %cp = tt.addptr %cb, %off : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %cp, %c : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
