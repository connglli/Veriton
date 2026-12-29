// Buggy target: swaps LHS/RHS in non-commutative affine recurrence combine.
module {
  tt.func public @k_lin_rec(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %OA: !tt.ptr<i32>, %OB: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %ra, %rb = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i32, %b1: i32, %a2: i32, %b2: i32):
      %na = arith.muli %a1, %a2 : i32
      %p = arith.muli %a1, %b2 : i32
      %nb = arith.addi %p, %b1 : i32
      tt.scan.return %na, %nb : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    %oab = tt.splat %OA : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %oap = tt.addptr %oab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %oap, %ra : tensor<4x!tt.ptr<i32>>
    %obb = tt.splat %OB : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %obp = tt.addptr %obb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %obp, %rb : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
