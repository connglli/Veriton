// Upstream Triton executable test: python/test/unit/language/test_core.py (test_umulhi)
// Verifies unsigned high-half multiplication on i32 and i64 MSB=1 boundary values
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0, 1, 0x80000000, 0xffffffff]" --arg=1="[0xffffffff, 0xffffffff, 0x80000000, 0xffffffff]" --arg=2="[0, 0x8000000000000000, 0xffffffffffffffff, 0x123456789abcdef0]" --arg=3="[0xffffffffffffffff, 2, 0xffffffffffffffff, 0xfedcba9876543210]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000000, #x00000000, #x40000000, #xfffffffe]
// CHECK: ret_1 = [#x0000000000000000, #x0000000000000001, #xfffffffffffffffe, #x121fa00ad77d7422]
module {
  tt.func public @umulhi_edges(
      %a32: tensor<4xi32>, %b32: tensor<4xi32>,
      %a64: tensor<4xi64>, %b64: tensor<4xi64>) -> (tensor<4xi32>, tensor<4xi64>) {
    %r32 = tt.mulhiui %a32, %b32 : tensor<4xi32>
    %r64 = tt.mulhiui %a64, %b64 : tensor<4xi64>
    tt.return %r32, %r64 : tensor<4xi32>, tensor<4xi64>
  }
}
