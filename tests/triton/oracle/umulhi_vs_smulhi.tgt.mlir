// Buggy target: signed extension high-half multiply instead of unsigned tt.mulhiui.
module {
  tt.func public @k_umulhi(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %as = arith.extsi %a : tensor<4xi32> to tensor<4xi64>
    %bs = arith.extsi %b : tensor<4xi32> to tensor<4xi64>
    %p = arith.muli %as, %bs : tensor<4xi64>
    %c32 = arith.constant dense<32> : tensor<4xi64>
    %hi = arith.shrui %p, %c32 : tensor<4xi64>
    %r = arith.trunci %hi : tensor<4xi64> to tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
