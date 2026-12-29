// Upstream Triton valid pass suite: test/Triton/reorder-broadcast.mlir
// Verifies triton-reorder-broadcast preserves semantics across splat, broadcast, and expand_dims.
// RUN: %veriton-tv --passes=triton-reorder-broadcast %s | grep -q "0 incorrect transformations"
module {
  tt.func public @reorder_splat_add(%a: i32, %b: i32) -> tensor<8xi32> {
    %sa = tt.splat %a : i32 -> tensor<8xi32>
    %sb = tt.splat %b : i32 -> tensor<8xi32>
    %s = arith.addi %sa, %sb : tensor<8xi32>
    tt.return %s : tensor<8xi32>
  }

  tt.func public @reorder_broadcast_mul(%a: tensor<4x1xi32>, %b: tensor<4x1xi32>) -> tensor<4x4xi32> {
    %ba = tt.broadcast %a : tensor<4x1xi32> -> tensor<4x4xi32>
    %bb = tt.broadcast %b : tensor<4x1xi32> -> tensor<4x4xi32>
    %m = arith.muli %ba, %bb : tensor<4x4xi32>
    tt.return %m : tensor<4x4xi32>
  }

  tt.func public @reorder_expand_dims_xor(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4x1xi32> {
    %ea = tt.expand_dims %a {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %eb = tt.expand_dims %b {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %x = arith.xori %ea, %eb : tensor<4x1xi32>
    tt.return %x : tensor<4x1xi32>
  }
}
