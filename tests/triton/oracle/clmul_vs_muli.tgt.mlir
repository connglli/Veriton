// Buggy target: regular integer muli instead of GF(2) carry-less tt.clmul.
module {
  tt.func public @k_clmul(%A: !tt.ptr<i32>, %B: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<i32>>
    %bb = tt.splat %B : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<i32>>
    %r = arith.muli %a, %b : tensor<4xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
