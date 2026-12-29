// Verifies the O(N) array-backed dynamic volatile trace path (>32 masked volatile loads)
// catches an address-order mismatch quickly without quadratic Z3 AST blowup.
// ERROR: Volatile memory access mismatch
module {
  tt.func public @src(%p: !tt.ptr<i32>, %m: tensor<32xi1>) {
    %m2 = tt.expand_dims %m {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %mb = tt.broadcast %m2 : tensor<32x1xi1> -> tensor<32x2xi1>
    %m64 = tt.reshape %mb : tensor<32x2xi1> -> tensor<64xi1>
    %off = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %ptrs = tt.addptr %pb, %off : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %z = arith.constant dense<0> : tensor<64xi32>
    %v = tt.load %ptrs, %m64, %z {isVolatile = true} : tensor<64x!tt.ptr<i32>>
    tt.return
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %m: tensor<32xi1>) {
    %m2 = tt.expand_dims %m {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %mb = tt.broadcast %m2 : tensor<32x1xi1> -> tensor<32x2xi1>
    %m64 = tt.reshape %mb : tensor<32x2xi1> -> tensor<64xi1>
    %m64_tgt = arith.andi %m64, %m64 : tensor<64xi1>
    %off = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %c1 = arith.constant dense<1> : tensor<64xi32>
    %swapped = arith.xori %off, %c1 : tensor<64xi32>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %ptrs = tt.addptr %pb, %swapped : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %z = arith.constant dense<0> : tensor<64xi32>
    %v = tt.load %ptrs, %m64_tgt, %z {isVolatile = true} : tensor<64x!tt.ptr<i32>>
    tt.return
  }
}
