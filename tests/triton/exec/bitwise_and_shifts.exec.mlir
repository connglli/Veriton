// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_bitwise_op, test_shift_op, ctlz/cttz/ctpop, mulhiui, clmul).
// Verifies exact bit-manipulation ops across veriton-exec and automatic veriton-eval cross-check.
// TEST-ARGS: --arg=0="[0x80000000, 0x0000000f, 0x12345678, 0xffffffff]" --arg=1="[1, 4, 8, 16]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#xc0000000, #x00000000, #x00123456, #xffffffff]
// CHECK: ret_1 = [#x40000000, #x00000000, #x00123456, #x0000ffff]
// CHECK: ret_2 = [#x00000000, #x0000001c, #x00000003, #x00000000]
// CHECK: ret_3 = [#x0000001f, #x00000000, #x00000003, #x00000000]
// CHECK: ret_4 = [#x00000001, #x00000004, #x0000000d, #x00000020]
module {
  tt.func public @bit_ops(%x: tensor<4xi32>, %s: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %ashr = arith.shrsi %x, %s : tensor<4xi32>
    %lshr = arith.shrui %x, %s : tensor<4xi32>
    %lz = math.ctlz %x : tensor<4xi32>
    %tz = math.cttz %x : tensor<4xi32>
    %pc = math.ctpop %x : tensor<4xi32>
    %mh = tt.mulhiui %x, %x : tensor<4xi32>
    tt.return %ashr, %lshr, %lz, %tz, %pc, %mh : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }
}
