// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_softmax #11406)
// Verifies 2D softmax normalization along axis 0 and axis 1 on symmetric inputs via veriton-eval.
// RUN: %veriton-eval --eval --arg=0="[0.0, 0.0, 0.0, 0.0]" %s | grep -qF "ret_0 = [0.5 (0x3f000000), 0.5 (0x3f000000), 0.5 (0x3f000000), 0.5 (0x3f000000)]"
// RUN: %veriton-eval --eval --arg=0="[0.0, 0.0, 0.0, 0.0]" %s | grep -qF "ret_1 = [0.5 (0x3f000000), 0.5 (0x3f000000), 0.5 (0x3f000000), 0.5 (0x3f000000)]"
module {
  tt.func public @softmax_2d(%x: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %m0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maximumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %m0e = tt.expand_dims %m0 {axis = 0 : i32} : tensor<2xf32> -> tensor<1x2xf32>
    %m0b = tt.broadcast %m0e : tensor<1x2xf32> -> tensor<2x2xf32>
    %d0 = arith.subf %x, %m0b : tensor<2x2xf32>
    %e0 = math.exp %d0 : tensor<2x2xf32>
    %s0 = "tt.reduce"(%e0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %s0e = tt.expand_dims %s0 {axis = 0 : i32} : tensor<2xf32> -> tensor<1x2xf32>
    %s0b = tt.broadcast %s0e : tensor<1x2xf32> -> tensor<2x2xf32>
    %out0 = tt.precise_divf %e0, %s0b : tensor<2x2xf32>

    %m1 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maximumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %m1e = tt.expand_dims %m1 {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %m1b = tt.broadcast %m1e : tensor<2x1xf32> -> tensor<2x2xf32>
    %d1 = arith.subf %x, %m1b : tensor<2x2xf32>
    %e1 = math.exp %d1 : tensor<2x2xf32>
    %s1 = "tt.reduce"(%e1) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %s1e = tt.expand_dims %s1 {axis = 1 : i32} : tensor<2xf32> -> tensor<2x1xf32>
    %s1b = tt.broadcast %s1e : tensor<2x1xf32> -> tensor<2x2xf32>
    %out1 = tt.precise_divf %e1, %s1b : tensor<2x2xf32>
    tt.return %out0, %out1 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}
