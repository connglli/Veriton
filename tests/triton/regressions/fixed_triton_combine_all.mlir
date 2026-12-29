// Upstream Triton valid pass suite: test/Triton/combine.mlir
// Verifies canonicalize + triton-combine across addptr, masked load/store, views, and nested transposes.
// RUN: %veriton-tv --passes=canonicalize,triton-combine %s | grep -q "0 incorrect transformations"
module {
  tt.func public @combine_addptr_i32(%base: !tt.ptr<f32>) -> tensor<8x!tt.ptr<f32>> {
    %off0 = arith.constant 10 : i32
    %off1 = arith.constant 15 : i32
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %i0 = tt.splat %off0 : i32 -> tensor<8xi32>
    %i1 = tt.splat %off1 : i32 -> tensor<8xi32>
    %p0 = tt.addptr %bp, %i0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %p1 = tt.addptr %p0, %i1 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.return %p1 : tensor<8x!tt.ptr<f32>>
  }

  tt.func public @combine_addptr_i64(%base: !tt.ptr<f32>) -> tensor<8x!tt.ptr<f32>> {
    %off0 = arith.constant 10 : i64
    %off1 = arith.constant dense<15> : tensor<8xi64>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %i0 = tt.splat %off0 : i64 -> tensor<8xi64>
    %p0 = tt.addptr %bp, %i0 : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
    %p1 = tt.addptr %p0, %off1 : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
    tt.return %p1 : tensor<8x!tt.ptr<f32>>
  }

  tt.func public @combine_addptr_mixed_kept(%base: !tt.ptr<f32>) -> tensor<8x!tt.ptr<f32>> {
    %off0 = arith.constant 10 : i16
    %off1 = arith.constant 15 : i32
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %i0 = tt.splat %off0 : i16 -> tensor<8xi16>
    %i1 = tt.splat %off1 : i32 -> tensor<8xi32>
    %p0 = tt.addptr %bp, %i0 : tensor<8x!tt.ptr<f32>>, tensor<8xi16>
    %p1 = tt.addptr %p0, %i1 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.return %p1 : tensor<8x!tt.ptr<f32>>
  }

  tt.func public @canonicalize_masked_load(%ptr: tensor<4x!tt.ptr<f32>>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %tm = arith.constant dense<true> : tensor<4xi1>
    %fm = arith.constant dense<false> : tensor<4xi1>
    %other = arith.constant dense<0.0> : tensor<4xf32>
    %x = tt.load %ptr, %tm : tensor<4x!tt.ptr<f32>>
    %y = tt.load %ptr, %tm, %other : tensor<4x!tt.ptr<f32>>
    %z = tt.load %ptr, %fm, %y : tensor<4x!tt.ptr<f32>>
    tt.return %x, %y, %z : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }

  tt.func public @canonicalize_masked_store(%ptr: tensor<4x!tt.ptr<f32>>, %val: tensor<4xf32>) {
    %tm = arith.constant dense<true> : tensor<4xi1>
    %fm = arith.constant dense<false> : tensor<4xi1>
    tt.store %ptr, %val, %tm : tensor<4x!tt.ptr<f32>>
    tt.store %ptr, %val, %fm : tensor<4x!tt.ptr<f32>>
    tt.return
  }

  tt.func public @nested_transpose(%x: tensor<2x4x2xi32>) -> tensor<2x2x4xi32> {
    %a = tt.trans %x {order = array<i32: 1, 0, 2>} : tensor<2x4x2xi32> -> tensor<4x2x2xi32>
    %b = tt.trans %a {order = array<i32: 2, 1, 0>} : tensor<4x2x2xi32> -> tensor<2x2x4xi32>
    tt.return %b : tensor<2x2x4xi32>
  }

  tt.func public @views_fold(%a: tensor<8xf32>, %b: tensor<1x1x4xf32>) -> (tensor<4x2xf32>, tensor<2x2x4xf32>) {
    %r0 = tt.reshape %a : tensor<8xf32> -> tensor<2x4xf32>
    %r1 = tt.reshape %r0 : tensor<2x4xf32> -> tensor<4x2xf32>
    %bc0 = tt.broadcast %b : tensor<1x1x4xf32> -> tensor<1x2x4xf32>
    %bc1 = tt.broadcast %bc0 : tensor<1x2x4xf32> -> tensor<2x2x4xf32>
    tt.return %r1, %bc1 : tensor<4x2xf32>, tensor<2x2x4xf32>
  }
}
