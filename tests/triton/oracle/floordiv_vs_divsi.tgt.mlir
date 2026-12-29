// Buggy target: uses arith.floordivsi instead of truncating arith.divsi.
module {
  tt.func public @k_floordiv(%X: !tt.ptr<i32>, %Y: !tt.ptr<i32>, %Z: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %yb = tt.splat %Y : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<i32>>
    %q = arith.floordivsi %x, %y : tensor<4xi32>
    %zb = tt.splat %Z : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %zp = tt.addptr %zb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %zp, %q : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
