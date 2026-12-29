// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_scalar_overflow & test_unsigned_name_mangling).
// Verifies two's complement i8/i32 overflow wraparound and math.absi on INT_MIN.
// TEST-ARGS: --arg=0="[127, -128, -1, 0]" --arg=1="[-2147483648, -42, 0, 42]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x80, #x7f, #x00, #x01]
// CHECK: ret_1 = [#x80000000, #x0000002a, #x00000000, #x0000002a]
module {
  tt.func public @overflow_and_abs(%x8: tensor<4xi8>, %x32: tensor<4xi32>) -> (tensor<4xi8>, tensor<4xi32>) {
    %c1 = arith.constant dense<1> : tensor<4xi8>
    %c1_sub = arith.constant dense<[1, -1, 1, 1]> : tensor<4xi8>
    %wrap = arith.addi %x8, %c1_sub : tensor<4xi8>
    %ab = math.absi %x32 : tensor<4xi32>
    tt.return %wrap, %ab : tensor<4xi8>, tensor<4xi32>
  }
}
