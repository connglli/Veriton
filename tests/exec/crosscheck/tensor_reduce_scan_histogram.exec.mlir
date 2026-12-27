// Cross-check Triton tensor ops (reduce, scan, histogram, mulhiui, clampf).
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: unreachable
module {
  tt.func public @tensor_ops(%x: tensor<4xi8>, %f: f16) -> (i8, tensor<4xi8>, tensor<4xi32>, f16) {
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %s = arith.addi %a, %b : i8
      tt.reduce.return %s : i8
    }) : (tensor<4xi8>) -> i8
    %sc = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %s = arith.addi %a, %b : i8
      tt.scan.return %s : i8
    }) : (tensor<4xi8>) -> tensor<4xi8>
    %c3 = arith.constant dense<3> : tensor<4xi8>
    %m = arith.andi %x, %c3 : tensor<4xi8>
    %h = tt.histogram %m : tensor<4xi8> -> tensor<4xi32>
    %lo = arith.constant -1.0 : f16
    %hi = arith.constant 1.0 : f16
    %cl = tt.clampf %f, %lo, %hi, propagateNan = none : f16
    tt.return %sum, %sc, %h, %cl : i8, tensor<4xi8>, tensor<4xi32>, f16
  }
}
