// Ported from Alive2: alive-tv/vector/vp-merge.srctgt.ll
// TEST-ARGS: --allow-poison-input
// vp.merge(m, a, b, evl) yields poison when evl > N, so unguarded select refines it.
module {
  tt.func public @src(%m: tensor<4xi1>, %a: tensor<4xi32>, %b: tensor<4xi32>, %evl: i32) -> tensor<4xi32> {
    %c4 = arith.constant 4 : i32
    %ok = arith.cmpi ule, %evl, %c4 : i32
    %splat = tt.splat %evl : i32 -> tensor<4xi32>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %evlmask = arith.cmpi ult, %rng, %splat : tensor<4xi32>
    %f = arith.constant dense<false> : tensor<4xi1>
    %mask = arith.select %evlmask, %m, %f : tensor<4xi1>, tensor<4xi1>
    %sel = arith.select %mask, %a, %b : tensor<4xi1>, tensor<4xi32>
    %p = ub.poison : tensor<4xi32>
    %r = arith.select %ok, %sel, %p : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%m: tensor<4xi1>, %a: tensor<4xi32>, %b: tensor<4xi32>, %evl: i32) -> tensor<4xi32> {
    %splat = tt.splat %evl : i32 -> tensor<4xi32>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %evlmask = arith.cmpi ult, %rng, %splat : tensor<4xi32>
    %f = arith.constant dense<false> : tensor<4xi1>
    %mask = arith.select %evlmask, %m, %f : tensor<4xi1>, tensor<4xi1>
    %r = arith.select %mask, %a, %b : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
