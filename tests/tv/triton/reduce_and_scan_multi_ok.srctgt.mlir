// Sound: multi-input tt.reduce and reverse tt.scan exercise TritonSemantics region callbacks and memoization.
module {
  tt.func public @src(%a: i32, %b: i32) -> (tensor<2xi32>, tensor<2x4xi32>) {
    %sa = tt.splat %a : i32 -> tensor<2x4xi32>
    %sb = tt.splat %b : i32 -> tensor<2x4xi32>
    %r0, %r1 = "tt.reduce"(%sa, %sb) <{axis = 1 : i32}> ({
    ^bb0(%x0: i32, %x1: i32, %y0: i32, %y1: i32):
      %s0 = arith.addi %x0, %y0 : i32
      %s1 = arith.addi %x1, %y1 : i32
      tt.reduce.return %s0, %s1 : i32, i32
    }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    %sum = arith.addi %r0, %r1 : tensor<2xi32>
    %sc = "tt.scan"(%sa) <{axis = 1 : i32, reverse = true}> ({
    ^bb0(%x: i32, %y: i32):
      %s = arith.addi %x, %y : i32
      tt.scan.return %s : i32
    }) : (tensor<2x4xi32>) -> tensor<2x4xi32>
    tt.return %sum, %sc : tensor<2xi32>, tensor<2x4xi32>
  }
  tt.func public @tgt(%a: i32, %b: i32) -> (tensor<2xi32>, tensor<2x4xi32>) {
    %c4 = arith.constant 4 : i32
    %ab = arith.addi %a, %b : i32
    %m4 = arith.muli %ab, %c4 : i32
    %sum = tt.splat %m4 : i32 -> tensor<2xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c4v = arith.constant dense<4> : tensor<4xi32>
    %mult = arith.subi %c4v, %r : tensor<4xi32>
    %e = tt.expand_dims %mult {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %br = tt.broadcast %e : tensor<1x4xi32> -> tensor<2x4xi32>
    %sa = tt.splat %a : i32 -> tensor<2x4xi32>
    %sc = arith.muli %sa, %br : tensor<2x4xi32>
    tt.return %sum, %sc : tensor<2xi32>, tensor<2x4xi32>
  }
}
