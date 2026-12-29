// Upstream Triton executable test: python/test/unit/language/test_standard.py
// (test_argminmax_two_phase & test_argminmax_reused_index).
// Verifies 2D argmax along axis=1 with tie-break-left across veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[3.0, 5.0, 5.0, 1.0, -2.0, -2.0, -5.0, -1.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x81 #b01000000000000000000000), (fp #b1 #x7f #b00000000000000000000000)]
// CHECK: ret_1 = [#x00000001, #x00000003]
module {
  tt.func public @argmax_2d_axis1(%x: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %re : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%x, %idx) <{axis = 1 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %lt_i = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %eq, %lt_i : i1
      %take_a = arith.ori %gt, %tie : i1
      %ov = arith.select %take_a, %av, %bv : f32
      %oi = arith.select %take_a, %ai, %bi : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    tt.return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }
}
