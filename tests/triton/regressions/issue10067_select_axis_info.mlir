// Upstream Triton regression: test/Analysis/test-alignment.mlir (issue #10067 & rem_partial_groups)
// Verify fixed ModuleAxisInfoAnalysis is sound on SelectOp divisibility clamping and partial rem groups.
// CHECK-AXIS-INFO
module {
  tt.func public @select_cond_constancy_clamps_divisibility(
      %cond: tensor<8xi1>,
      %base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<8x!tt.ptr<f32>> {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %off = arith.select %cond, %r, %c0 : tensor<8xi1>, tensor<8xi32>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.return %ptrs : tensor<8x!tt.ptr<f32>>
  }

  tt.func public @rem_partial_groups(
      %divisor: tensor<8xi32> {tt.divisibility = 2 : i32, tt.constancy = 4 : i32}) -> (tensor<8xi32>, tensor<8xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c4 = arith.constant dense<4> : tensor<8xi32>
    %c2 = arith.constant dense<2> : tensor<8xi32>
    %partial = arith.remui %r, %c4 : tensor<8xi32>
    %r1 = arith.remsi %partial, %c2 : tensor<8xi32>
    %r2 = arith.remui %partial, %c2 : tensor<8xi32>
    tt.return %r1, %r2 : tensor<8xi32>, tensor<8xi32>
  }
}
