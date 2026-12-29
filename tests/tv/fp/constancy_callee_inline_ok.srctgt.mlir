// Verify callee tt.constancy is symmetric with entry constancy on both f8E4M3FN
// bitwise NaN signs and mixed poison/defined lanes (compositional inlining).
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
module {
  tt.func private @callee_fp8(%x: tensor<2xf8E4M3FN> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xi8> {
    %b = arith.bitcast %x : tensor<2xf8E4M3FN> to tensor<2xi8>
    tt.return %b : tensor<2xi8>
  }

  tt.func private @callee_i32(%x: tensor<2xi32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xi32> {
    tt.return %x : tensor<2xi32>
  }

  tt.func private @callee_i32_opt(%x: tensor<2xi32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xi32> {
    %c0 = arith.constant dense<[0, 0]> : tensor<2xi32>
    %g = tt.gather %x[%c0] {axis = 0 : i32} : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
    tt.return %g : tensor<2xi32>
  }

  tt.func public @src(%x: tensor<2xf8E4M3FN>) -> (tensor<2xi8>, tensor<2xi32>) {
    %r0 = tt.call @callee_fp8(%x) : (tensor<2xf8E4M3FN>) -> tensor<2xi8>
    %p = ub.poison : tensor<2xi32>
    %z = arith.constant dense<0> : tensor<2xi32>
    %m = arith.constant dense<[true, false]> : tensor<2xi1>
    %v = arith.select %m, %p, %z : tensor<2xi1>, tensor<2xi32>
    %r1 = tt.call @callee_i32(%v) : (tensor<2xi32>) -> tensor<2xi32>
    tt.return %r0, %r1 : tensor<2xi8>, tensor<2xi32>
  }

  tt.func public @tgt(%x: tensor<2xf8E4M3FN>) -> (tensor<2xi8>, tensor<2xi32>) {
    %b = arith.bitcast %x : tensor<2xf8E4M3FN> to tensor<2xi8>
    %c0 = arith.constant dense<[0, 0]> : tensor<2xi32>
    %r0 = tt.gather %b[%c0] {axis = 0 : i32} : (tensor<2xi8>, tensor<2xi32>) -> tensor<2xi8>
    %p = ub.poison : tensor<2xi32>
    %z = arith.constant dense<0> : tensor<2xi32>
    %m = arith.constant dense<[true, false]> : tensor<2xi1>
    %v = arith.select %m, %p, %z : tensor<2xi1>, tensor<2xi32>
    %r1 = tt.call @callee_i32_opt(%v) : (tensor<2xi32>) -> tensor<2xi32>
    tt.return %r0, %r1 : tensor<2xi8>, tensor<2xi32>
  }
}
