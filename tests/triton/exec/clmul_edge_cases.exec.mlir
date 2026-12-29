// Upstream Triton executable test: python/test/unit/language/test_core.py (test_clmul_edge_cases)
// Verifies GF(2) carry-less multiplication across i1, i8, and i32 edge values
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0, 1, 1, 0]" --arg=1="[0, 0, 1, 1]" --arg=2="[0, 1, 3, 255]" --arg=3="[3, 255, 170, 128]" --arg=4="[0, 1, 0x80000000, 0xffffffff]" --arg=5="[1, 0x80000000, 3, 0x55555555]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#b0, #b0, #b1, #b0]
// CHECK: ret_1 = [#x00, #xff, #xfe, #x80]
// CHECK: ret_2 = [#x00000000, #x80000000, #x80000000, #x33333333]
module {
  tt.func public @clmul_edges(
      %a1: tensor<4xi1>, %b1: tensor<4xi1>,
      %a8: tensor<4xi8>, %b8: tensor<4xi8>,
      %a32: tensor<4xi32>, %b32: tensor<4xi32>) -> (tensor<4xi1>, tensor<4xi8>, tensor<4xi32>) {
    %r1 = tt.clmul %a1, %b1 : tensor<4xi1>
    %r8 = tt.clmul %a8, %b8 : tensor<4xi8>
    %r32 = tt.clmul %a32, %b32 : tensor<4xi32>
    tt.return %r1, %r8, %r32 : tensor<4xi1>, tensor<4xi8>, tensor<4xi32>
  }
}
