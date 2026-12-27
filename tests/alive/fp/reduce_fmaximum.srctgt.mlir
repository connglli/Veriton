// Ported from Alive2: alive-tv/fp/reduce_fmaximum.srctgt.ll
// Uses addf -0.0 fastmath<nsz> on select output to mirror LLVM select nsz.
module {
  tt.func public @src(%x: tensor<2xf32>) -> f32 {
    %c0 = arith.constant dense<0> : tensor<1xi32>
    %c1 = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g1 = tt.gather %x[%c1] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %v0 = tt.unsplat %g0 : tensor<1xf32>
    %v1 = tt.unsplat %g1 : tensor<1xf32>
    %cmp = arith.cmpf ogt, %v0, %v1 fastmath<nnan> : f32
    %s = arith.select %cmp, %v0, %v1 : f32
    %nz = arith.constant -0.000000e+00 : f32
    %r = arith.addf %s, %nz fastmath<nsz> : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: tensor<2xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maximumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }
}
