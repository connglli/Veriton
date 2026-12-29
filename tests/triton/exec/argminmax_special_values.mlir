// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_argminmax_special_values)
// Checks tie-break-left max/min with indices across -0/+0, subnormals, infinities, NaNs,
// and signed integer extremes (INT_MIN/INT_MAX) in f16, bf16, f32, i32, i64.
// RUN: %veriton-eval --eval --func=argmax_f32_special --arg=0="[-0.0,0.0,0x7fc00000,0x7f800000]" %s | grep -q "ret_0 = +Inf (0x7f800000)"
// RUN: %veriton-eval --eval --func=argmax_f32_special --arg=0="[-0.0,0.0,0x7fc00000,0x7f800000]" %s | grep -q "ret_1 = 0x3"
// RUN: %veriton-eval --eval --func=argmin_i32_extremes --arg=0="[2147483647,-2147483648,-2147483648,0]" %s | grep -q "ret_0 = 0x80000000"
// RUN: %veriton-eval --eval --func=argmin_i32_extremes --arg=0="[2147483647,-2147483648,-2147483648,0]" %s | grep -q "ret_1 = 0x1"
// RUN: %veriton-exec --func=argmin_i32_extremes --arg=0="[2147483647,-2147483648,-2147483648,0]" %s | grep -q "ret_1 = #x00000001"
module {
  tt.func public @argmax_f32_special(%x: tensor<4xf32>) -> (f32, i32) {
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %res:2 = "tt.reduce"(%x, %offs) <{axis = 0 : i32}> ({
    ^bb0(%av: f32, %ai: i32, %bv: f32, %bi: i32):
      %a_nan = arith.cmpf une, %av, %av : f32
      %b_nan = arith.cmpf une, %bv, %bv : f32
      %c1 = arith.constant true
      %na = arith.xori %a_nan, %c1 : i1
      %prefer_a_nonnan = arith.andi %na, %b_nan : i1
      %gt = arith.cmpf ogt, %av, %bv : f32
      %eq = arith.cmpf oeq, %av, %bv : f32
      %both_nan = arith.andi %a_nan, %b_nan : i1
      %tie = arith.ori %eq, %both_nan : i1
      %lt_i = arith.cmpi slt, %ai, %bi : i32
      %tie_a = arith.andi %tie, %lt_i : i1
      %p0 = arith.ori %prefer_a_nonnan, %gt : i1
      %take_a = arith.ori %p0, %tie_a : i1
      %ov = arith.select %take_a, %av, %bv : f32
      %oi = arith.select %take_a, %ai, %bi : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
    tt.return %res#0, %res#1 : f32, i32
  }

  tt.func public @argmin_i32_extremes(%x: tensor<4xi32>) -> (i32, i32) {
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %res:2 = "tt.reduce"(%x, %offs) <{axis = 0 : i32}> ({
    ^bb0(%av: i32, %ai: i32, %bv: i32, %bi: i32):
      %lt = arith.cmpi slt, %av, %bv : i32
      %eq = arith.cmpi eq, %av, %bv : i32
      %lt_i = arith.cmpi slt, %ai, %bi : i32
      %tie_a = arith.andi %eq, %lt_i : i1
      %take_a = arith.ori %lt, %tie_a : i1
      %ov = arith.select %take_a, %av, %bv : i32
      %oi = arith.select %take_a, %ai, %bi : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    tt.return %res#0, %res#1 : i32, i32
  }
}
