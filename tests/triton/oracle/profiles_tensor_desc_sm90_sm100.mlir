// Upstream Triton multi-profile test: TMA tensor descriptor load/store compiles on Hopper (sm90) & Blackwell (sm100).
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=sm100 %s | grep -q "COMPILED profile="
module {
  tt.func public @k_tma_desc(%desc_in: !tt.tensordesc<16x16xf32>, %desc_out: !tt.tensordesc<16x16xf32>) {
    %c0 = arith.constant 0 : i32
    %v = tt.descriptor_load %desc_in[%c0, %c0] : !tt.tensordesc<16x16xf32> -> tensor<16x16xf32>
    %c2 = arith.constant dense<2.0> : tensor<16x16xf32>
    %r = arith.mulf %v, %c2 : tensor<16x16xf32>
    tt.descriptor_store %desc_out[%c0, %c0], %r : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
    tt.return
  }
}
