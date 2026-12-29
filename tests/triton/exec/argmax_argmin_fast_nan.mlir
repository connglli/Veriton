// Upstream Triton executable regression: python/test/unit/language/test_core.py
// (test_argmax_argmin_tie_break_fast_with_nan, issue #10697).
// Checks [nan, 6, 8] -> (max=8, idx=2) / (min=6, idx=1), [3, 5, nan] -> (5, 1), [3, nan, 1] -> (1, 2).
// RUN: %veriton-eval --eval --func=argmax_fast --arg=0="[0x7fc00000,6.0,8.0,-inf]" %s | grep -q "ret_0 = 8 (0x41000000)"
// RUN: %veriton-eval --eval --func=argmax_fast --arg=0="[0x7fc00000,6.0,8.0,-inf]" %s | grep -q "ret_1 = 0x2"
// RUN: %veriton-eval --eval --func=argmax_fast --arg=0="[3.0,5.0,0x7fc00000,-inf]" %s | grep -q "ret_1 = 0x1"
// RUN: %veriton-eval --eval --func=argmin_fast --arg=0="[0x7fc00000,6.0,8.0,+inf]" %s | grep -q "ret_0 = 6 (0x40c00000)"
// RUN: %veriton-eval --eval --func=argmin_fast --arg=0="[0x7fc00000,6.0,8.0,+inf]" %s | grep -q "ret_1 = 0x1"
// RUN: %veriton-eval --eval --func=argmin_fast --arg=0="[3.0,0x7fc00000,1.0,+inf]" %s | grep -q "ret_1 = 0x2"
// RUN: %veriton-exec --func=argmax_fast --arg=0="[0x7fc00000,6.0,8.0,-inf]" %s | grep -q "ret_1 = #x00000002"
// RUN: %veriton-exec --func=argmin_fast --arg=0="[3.0,0x7fc00000,1.0,+inf]" %s | grep -q "ret_1 = #x00000002"
module {
  tt.func public @argmax_fast(%x: tensor<4xf32>) -> (f32, i32) {
    %inf_idx = arith.constant dense<2147483647> : tensor<4xi32>
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %val = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    %sval = tt.splat %val : f32 -> tensor<4xf32>
    %eq_val = arith.cmpf oeq, %x, %sval : tensor<4xf32>
    %val_ok = arith.cmpf oeq, %val, %val : f32
    %x_nan = arith.cmpf une, %x, %x : tensor<4xf32>
    %sv_ok = tt.splat %val_ok : i1 -> tensor<4xi1>
    %matches = arith.select %sv_ok, %eq_val, %x_nan : tensor<4xi1>, tensor<4xi1>
    %cands = arith.select %matches, %offs, %inf_idx : tensor<4xi1>, tensor<4xi32>
    %idx = "tt.reduce"(%cands) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.minsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<4xi32>) -> i32
    tt.return %val, %idx : f32, i32
  }

  tt.func public @argmin_fast(%x: tensor<4xf32>) -> (f32, i32) {
    %inf_idx = arith.constant dense<2147483647> : tensor<4xi32>
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %val = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.minnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    %sval = tt.splat %val : f32 -> tensor<4xf32>
    %eq_val = arith.cmpf oeq, %x, %sval : tensor<4xf32>
    %val_ok = arith.cmpf oeq, %val, %val : f32
    %x_nan = arith.cmpf une, %x, %x : tensor<4xf32>
    %sv_ok = tt.splat %val_ok : i1 -> tensor<4xi1>
    %matches = arith.select %sv_ok, %eq_val, %x_nan : tensor<4xi1>, tensor<4xi1>
    %cands = arith.select %matches, %offs, %inf_idx : tensor<4xi1>, tensor<4xi32>
    %idx = "tt.reduce"(%cands) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.minsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<4xi32>) -> i32
    tt.return %val, %idx : f32, i32
  }
}
