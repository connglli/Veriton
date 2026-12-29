// Upstream Triton regression: python/test/unit/language/test_core.py (issue #10697)
// tl.argmax(..., tie_break_left=False) must ignore NaNs (maxnumf); using
// maximumf propagates NaN and selects the NaN lane's index instead.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<4xf32>) -> i32 {
    %inf_idx = arith.constant dense<2147483647> : tensor<4xi32>
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %val = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    %sval = tt.splat %val : f32 -> tensor<4xf32>
    %eq_val = arith.cmpf oeq, %x, %sval : tensor<4xf32>
    %val_not_nan = arith.cmpf oeq, %val, %val : f32
    %x_is_nan = arith.cmpf une, %x, %x : tensor<4xf32>
    %s_not_nan = tt.splat %val_not_nan : i1 -> tensor<4xi1>
    %matches = arith.select %s_not_nan, %eq_val, %x_is_nan : tensor<4xi1>, tensor<4xi1>
    %cands = arith.select %matches, %offs, %inf_idx : tensor<4xi1>, tensor<4xi32>
    %idx = "tt.reduce"(%cands) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.minsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<4xi32>) -> i32
    tt.return %idx : i32
  }

  tt.func public @tgt(%x: tensor<4xf32>) -> i32 {
    %inf_idx = arith.constant dense<2147483647> : tensor<4xi32>
    %offs = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %val = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maximumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4xf32>) -> f32
    %sval = tt.splat %val : f32 -> tensor<4xf32>
    %eq_val = arith.cmpf oeq, %x, %sval : tensor<4xf32>
    %val_not_nan = arith.cmpf oeq, %val, %val : f32
    %x_is_nan = arith.cmpf une, %x, %x : tensor<4xf32>
    %s_not_nan = tt.splat %val_not_nan : i1 -> tensor<4xi1>
    %matches = arith.select %s_not_nan, %eq_val, %x_is_nan : tensor<4xi1>, tensor<4xi1>
    %cands = arith.select %matches, %offs, %inf_idx : tensor<4xi1>, tensor<4xi32>
    %idx = "tt.reduce"(%cands) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.minsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<4xi32>) -> i32
    tt.return %idx : i32
  }
}
