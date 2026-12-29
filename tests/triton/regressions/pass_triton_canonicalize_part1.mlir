// Upstream Triton pass test: test/Triton/canonicalize.mlir (chunks 0,1,2,3,4,5,6,7)
// RUN: %veriton-tv --smt-to=5000 --passes=canonicalize %s | grep -q "0 incorrect transformations"
module {
tt.func @false_store_predicates(%ptr: !tt.ptr<i32>, %value: i32, %pred: i1, %ptrs: tensor<4x!tt.ptr<i32>>, %values: tensor<4xi32>) {
  %false = arith.constant false
  %mask = arith.constant dense<false> : tensor<4xi1>
  tt.store %ptr, %value, %false : !tt.ptr<i32>
  tt.atomic_store release, gpu, %ptr, %value, %false : !tt.ptr<i32>
  tt.store %ptrs, %values, %mask : tensor<4x!tt.ptr<i32>>
  tt.atomic_store release, gpu, %ptrs, %values, %mask : tensor<4x!tt.ptr<i32>>
  tt.store %ptr, %value, %pred : !tt.ptr<i32>
  tt.atomic_store release, gpu, %ptr, %value, %pred : !tt.ptr<i32>
  tt.return
}

tt.func @load_false_mask_with_other(%ptr: !tt.ptr<i32>, %other: i32) -> i32 {
  %false = arith.constant false
  %value = tt.load %ptr, %false, %other : !tt.ptr<i32>
  tt.return %value : i32
}

tt.func @load_true_mask(%ptr: !tt.ptr<i32>, %other: i32) -> i32 {
  %true = arith.constant true
  %value = tt.load %ptr, %true, %other : !tt.ptr<i32>
  tt.return %value : i32
}

tt.func @fold_true_masks(%ptrs: tensor<4x!tt.ptr<i32>>, %mask: tensor<4xi1>) {
  %all = arith.constant dense<true> : tensor<4xi1>
  %val = tt.atomic_load acquire, gpu, %ptrs, %all : (tensor<4x!tt.ptr<i32>>, tensor<4xi1>) -> tensor<4xi32>
  %old = tt.atomic_rmw add, relaxed, gpu, %ptrs, %val, %all : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi1>) -> tensor<4xi32>
  %masked = tt.atomic_rmw add, relaxed, gpu, %ptrs, %old, %mask : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi1>) -> tensor<4xi32>
  %bins = tt.histogram %masked, %all : tensor<4xi32> -> tensor<4xi32>
  tt.atomic_store release, gpu, %ptrs, %bins, %all : tensor<4x!tt.ptr<i32>>
  tt.store %ptrs, %masked, %all : tensor<4x!tt.ptr<i32>>
  tt.return
}

tt.func @dead_load(%ptr: tensor<32x128x!tt.ptr<f16>>) {
  %mask = arith.constant dense<true> : tensor<32x128xi1>
  %other = arith.constant dense<0.00e+00> : tensor<32x128xf16>
  %a = tt.load %ptr, %mask, %other : tensor<32x128x!tt.ptr<f16>>
  %b = tt.load %ptr, %mask, %other {isVolatile = true} : tensor<32x128x!tt.ptr<f16>>
  tt.return
}

tt.func @dead_atomic_load(%ptr: !tt.ptr<i32>) {
  %unused = tt.atomic_load acquire, gpu, %ptr : (!tt.ptr<i32>) -> i32
  tt.return
}

tt.func @make_range() -> (tensor<128x1xi32>, tensor<1xi32>) {
  %a = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
  %b = tt.expand_dims %a {axis = 1 : i32} : tensor<1xi32> -> tensor<1x1xi32>
  %c = tt.broadcast %b : tensor<1x1xi32> -> tensor<128x1xi32>

  %d = tt.make_range {end = 2 : i32, start = 1 : i32} : tensor<1xi32>

  tt.return %c, %d : tensor<128x1xi32>, tensor<1xi32>
}

tt.func @range_comparisons() -> (tensor<8xi1>, tensor<8xi1>, tensor<8xi1>, tensor<8xi1>) {
  %r = tt.make_range {start = -4 : i32, end = 4 : i32} : tensor<8xi32>
  %end = arith.constant dense<4> : tensor<8xi32>
  %mid = arith.constant dense<0> : tensor<8xi32>
  %full = arith.cmpi slt, %r, %end : tensor<8xi32>
  %empty = arith.cmpi sge, %r, %end : tensor<8xi32>
  %tail = arith.cmpi slt, %r, %mid : tensor<8xi32>
  %unsigned = arith.cmpi ult, %r, %end : tensor<8xi32>
  tt.return %full, %empty, %tail, %unsigned : tensor<8xi1>, tensor<8xi1>, tensor<8xi1>, tensor<8xi1>
}
}
