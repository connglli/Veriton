// Upstream Triton executable test: python/test/unit/language/test_core.py (test_scan_dtype)
// Verifies wrapping i8 cumprod ([8, 64, 0, 0]) vs exact i64 cumprod ([8, 64, 512, 4096])
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[8, 8, 8, 8]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x08, #x40, #x00, #x00]
// CHECK: ret_1 = [#x0000000000000008, #x0000000000000040, #x0000000000000200, #x0000000000001000]
module {
  tt.func public @scan_i8_i64(%x: tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi64>) {
    %r8 = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %p = arith.muli %a, %b : i8
      tt.scan.return %p : i8
    }) : (tensor<4xi8>) -> tensor<4xi8>
    %w = arith.extsi %x : tensor<4xi8> to tensor<4xi64>
    %r64 = "tt.scan"(%w) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i64, %b: i64):
      %p = arith.muli %a, %b : i64
      tt.scan.return %p : i64
    }) : (tensor<4xi64>) -> tensor<4xi64>
    tt.return %r8, %r64 : tensor<4xi8>, tensor<4xi64>
  }
}
