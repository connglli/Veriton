// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_histogram_out_of_range & test_histogram_mask).
// [0, 1, 2, 3, 4, 4, 5, -1] ignores out-of-range bins -> [1, 1, 1, 1];
// masked histogram only counts lanes where mask is true.
// TEST-ARGS: --arg=0="[0, 1, 2, 3, 4, 4, 5, -1]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000001, #x00000001, #x00000001, #x00000001]
// CHECK: ret_1 = [#x00000001, #x00000001, #x00000000, #x00000000]
module {
  tt.func public @histogram_oor_mask(%x: tensor<8xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c2 = arith.constant dense<2> : tensor<8xi32>
    %mask = arith.cmpi slt, %r, %c2 : tensor<8xi32>
    %h_all = tt.histogram %x : tensor<8xi32> -> tensor<4xi32>
    %h_masked = tt.histogram %x, %mask : tensor<8xi32> -> tensor<4xi32>
    tt.return %h_all, %h_masked : tensor<4xi32>, tensor<4xi32>
  }
}
