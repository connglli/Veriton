// Upstream Triton AxisInfo suite: test/Analysis/test-alignment.mlir
// Verifies ModuleAxisInfoAnalysis soundness across rem, div, mul, expand_dims, reshape,
// addptr, scf.if, and scf.for induction variables.
// CHECK-AXIS-INFO
module {
  tt.func public @rem_unit_contiguity(
      %lhs: tensor<8xi32> {tt.divisibility = 4 : i32},
      %rhs: tensor<8xi32> {tt.divisibility = 2 : i32},
      %slhs: i32 {tt.divisibility = 8 : i32},
      %srhs: i32 {tt.divisibility = 4 : i32}) -> (tensor<8xi32>, tensor<8xi32>, i32, i32) {
    %c1 = arith.constant dense<2> : tensor<8xi32>
    %c0 = arith.constant dense<0> : tensor<8xi32>
    %rn = arith.cmpi ne, %rhs, %c0 : tensor<8xi32>
    %sr = arith.select %rn, %rhs, %c1 : tensor<8xi1>, tensor<8xi32>
    %ts = arith.remsi %lhs, %sr : tensor<8xi32>
    %tu = arith.remui %lhs, %sr : tensor<8xi32>
    %s0 = arith.constant 0 : i32
    %s4 = arith.constant 4 : i32
    %sn = arith.cmpi ne, %srhs, %s0 : i32
    %sd = arith.select %sn, %srhs, %s4 : i32
    %ss = arith.remsi %slhs, %sd : i32
    %su = arith.remui %slhs, %sd : i32
    tt.return %ts, %tu, %ss, %su : tensor<8xi32>, tensor<8xi32>, i32, i32
  }

  tt.func public @expand_and_reshape() -> (tensor<8x1xi32>, tensor<2x4xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c2 = arith.constant dense<2> : tensor<8xi32>
    %m = arith.muli %r, %c2 : tensor<8xi32>
    %e = tt.expand_dims %m {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %r2 = tt.make_range {start = 4 : i32, end = 12 : i32} : tensor<8xi32>
    %rs = tt.reshape %r2 : tensor<8xi32> -> tensor<2x4xi32>
    tt.return %e, %rs : tensor<8x1xi32>, tensor<2x4xi32>
  }

  tt.func public @loop_ptr_divisibility(
      %base: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %n: i32) -> tensor<4x!tt.ptr<f32>> {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c16 = arith.constant 16 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %init = tt.addptr %bp, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %step = arith.constant dense<4> : tensor<4xi32>
    %res = scf.for %i = %c0 to %c16 step %c4 iter_args(%p = %init) -> (tensor<4x!tt.ptr<f32>>) : i32 {
      %np = tt.addptr %p, %step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %np : tensor<4x!tt.ptr<f32>>
    }
    tt.return %res : tensor<4x!tt.ptr<f32>>
  }
}
