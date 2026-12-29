// Upstream Triton executable tests: python/test/unit/language/test_standard.py & test_core.py
// (test_ravel, test_squeeze, test_unsqueeze, test_flip_size_one, test_unsplat).
// Verifies shape ops and unsplat across veriton-exec and automatic veriton-eval cross-check.
// TEST-ARGS: --arg=0=42
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000000, #x00000001, #x00000002, #x00000003, #x00000004, #x00000005, #x00000006, #x00000007]
// CHECK: ret_1 = #x0000002a
module {
  tt.func public @shape_ops(%v: i32) -> (tensor<8xi32>, i32) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %r3 = tt.reshape %r : tensor<8xi32> -> tensor<1x2x4xi32>
    %sq = tt.reshape %r3 : tensor<1x2x4xi32> -> tensor<2x4xi32>
    %unsq = tt.expand_dims %sq {axis = 1 : i32} : tensor<2x4xi32> -> tensor<2x1x4xi32>
    %rav = tt.reshape %unsq : tensor<2x1x4xi32> -> tensor<8xi32>
    %sp = tt.splat %v : i32 -> tensor<1xi32>
    %unsp = tt.unsplat %sp : tensor<1xi32>
    tt.return %rav, %unsp : tensor<8xi32>, i32
  }
}
