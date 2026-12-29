// Upstream Triton regression: test/TritonGPU/combine.mlir (@no_remat_volatile_load)
// Rematerializing a volatile load for two layouts duplicates the volatile access.
// ERROR: Mismatch in global memory
#layout0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#layout1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @src(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #layout1>
    %sa = tt.splat %a : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #layout1>
    %pa = tt.addptr %sa, %r : tensor<4x!tt.ptr<i32>, #layout1>, tensor<4xi32, #layout1>
    %sb = tt.splat %b : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #layout0>
    %r0 = ttg.convert_layout %r : tensor<4xi32, #layout1> -> tensor<4xi32, #layout0>
    %pb = tt.addptr %sb, %r0 : tensor<4x!tt.ptr<i32>, #layout0>, tensor<4xi32, #layout0>
    %v = tt.load %pa {isVolatile = true} : tensor<4x!tt.ptr<i32>, #layout1>
    %v0 = ttg.convert_layout %v : tensor<4xi32, #layout1> -> tensor<4xi32, #layout0>
    tt.store %pb, %v0 : tensor<4x!tt.ptr<i32>, #layout0>
    tt.store %pa, %v : tensor<4x!tt.ptr<i32>, #layout1>
    tt.return
  }

  tt.func public @tgt(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #layout1>
    %sa = tt.splat %a : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #layout1>
    %pa = tt.addptr %sa, %r : tensor<4x!tt.ptr<i32>, #layout1>, tensor<4xi32, #layout1>
    %pa0 = ttg.convert_layout %pa : tensor<4x!tt.ptr<i32>, #layout1> -> tensor<4x!tt.ptr<i32>, #layout0>
    %sb = tt.splat %b : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #layout0>
    %r0 = ttg.convert_layout %r : tensor<4xi32, #layout1> -> tensor<4xi32, #layout0>
    %pb = tt.addptr %sb, %r0 : tensor<4x!tt.ptr<i32>, #layout0>, tensor<4xi32, #layout0>
    %v0 = tt.load %pa0 {isVolatile = true} : tensor<4x!tt.ptr<i32>, #layout0>
    %v = tt.load %pa {isVolatile = true} : tensor<4x!tt.ptr<i32>, #layout1>
    tt.store %pb, %v0 : tensor<4x!tt.ptr<i32>, #layout0>
    tt.store %pa, %v : tensor<4x!tt.ptr<i32>, #layout1>
    tt.return
  }
}
