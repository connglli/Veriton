// Ported from Alive2: alive-tv/fp/reduce_fminimumnum-tree.srctgt.ll
module {
  tt.func public @src(%x: tensor<4xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.minnumf %a, %b fastmath<nsz> : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: tensor<4xf32>) -> f32 {
    %lo_idx = arith.constant dense<[0, 1]> : tensor<2xi32>
    %hi_idx = arith.constant dense<[2, 3]> : tensor<2xi32>
    %lo = tt.gather %x[%lo_idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<2xi32>) -> tensor<2xf32>
    %hi = tt.gather %x[%hi_idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<2xi32>) -> tensor<2xf32>
    %m = arith.minnumf %lo, %hi fastmath<nsz> : tensor<2xf32>
    %i0 = arith.constant dense<0> : tensor<1xi32>
    %i1 = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %m[%i0] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g1 = tt.gather %m[%i1] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %m0 = tt.unsplat %g0 : tensor<1xf32>
    %m1 = tt.unsplat %g1 : tensor<1xf32>
    %r = arith.minnumf %m0, %m1 fastmath<nsz> : f32
    tt.return %r : f32
  }
}
