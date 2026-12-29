// Verifies the O(N) dynamic volatile read/trace path (>32 masked volatile loads)
// proves an identical 64-lane masked volatile load equivalent quickly.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %m: tensor<64xi1>) -> tensor<64xi32> {
    %off = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %ptrs = tt.addptr %pb, %off : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %z = arith.constant dense<0> : tensor<64xi32>
    %v = tt.load %ptrs, %m, %z {isVolatile = true} : tensor<64x!tt.ptr<i32>>
    tt.return %v : tensor<64xi32>
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %m: tensor<64xi1>) -> tensor<64xi32> {
    %off = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %c0 = arith.constant dense<0> : tensor<64xi32>
    %off0 = arith.addi %off, %c0 : tensor<64xi32>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %ptrs = tt.addptr %pb, %off0 : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %z = arith.constant dense<0> : tensor<64xi32>
    %v = tt.load %ptrs, %m, %z {isVolatile = true} : tensor<64x!tt.ptr<i32>>
    tt.return %v : tensor<64xi32>
  }
}
