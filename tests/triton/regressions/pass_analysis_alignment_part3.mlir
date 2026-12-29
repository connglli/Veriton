// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 21,22,23,24,25,26,27,28,29,30)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
tt.func @expanddims() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<2> : tensor<128xi32>
  %2 = arith.muli %0, %1 : tensor<128xi32>
  %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
  tt.return
}

tt.func @reshape(%arg0: tensor<8xi32> {tt.contiguity = 1 : i32, tt.divisibility = 8 : i32, tt.constancy = 4 : i32}) {
  %0 = tt.make_range {end = 8 : i32, start = 4 : i32} : tensor<4xi32>
  %1 = tt.reshape %0 : tensor<4xi32> -> tensor<1x1x4xi32>
  %2 = tt.make_range {end = 20 : i32, start = 4 : i32} : tensor<16xi32>
  %3 = tt.reshape %2 : tensor<16xi32> -> tensor<4x4xi32>
  %4 = tt.reshape %3 : tensor<4x4xi32> -> tensor<16xi32>
  %5 = tt.trans %3 {order = array<i32: 1, 0>} : tensor<4x4xi32> -> tensor<4x4xi32>
  %6 = tt.reshape %5 : tensor<4x4xi32> -> tensor<2x2x4xi32>
  %7 = tt.reshape %5 : tensor<4x4xi32> -> tensor<16xi32>
  %8 = tt.reshape %arg0 : tensor<8xi32> -> tensor<4x2xi32>
  %9 = tt.make_range {end = 24 : i32, start = 16 : i32} : tensor<8xi32>
  %10 = tt.reshape %9 : tensor<8xi32> -> tensor<1x8xi32>
  %11 = tt.make_range {end = 5 : i32, start = 1 : i32} : tensor<4xi32>
  %12 = arith.constant dense<2> : tensor<4xi32>
  %13 = arith.muli %11, %12 : tensor<4xi32>
  %14 = tt.reshape %13 : tensor<4xi32> -> tensor<1x4xi32>
  tt.return
}

tt.func @reshape_refined_piece_merge(
    %arg0: tensor<4x4xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[1, 1]> : tensor<2xi32>, tt.constancy = dense<[2, 4]> : tensor<2xi32>},
    %arg1: tensor<2x2x2xi32> {tt.contiguity = dense<[1, 1, 2]> : tensor<3xi32>, tt.divisibility = dense<[1, 1, 1]> : tensor<3xi32>, tt.constancy = dense<[2, 2, 1]> : tensor<3xi32>}) {
  %0 = tt.reshape %arg0 : tensor<4x4xi32> -> tensor<16xi32>
  %1 = tt.reshape %arg1 : tensor<2x2x2xi32> -> tensor<4x2xi32>
  tt.return
}

tt.func @reshape_global_divisibility(
    %arg0: tensor<2x2xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[8, 2]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>},
    %arg1: tensor<2x2xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[2, 8]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>},
    %arg2: tensor<2x1x2xi32> {tt.contiguity = dense<[1, 1, 1]> : tensor<3xi32>, tt.divisibility = dense<[2, 32, 4]> : tensor<3xi32>, tt.constancy = dense<[1, 1, 1]> : tensor<3xi32>},
    %arg3: tensor<4x4xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[8, 2]> : tensor<2xi32>, tt.constancy = dense<[2, 4]> : tensor<2xi32>},
    %arg4: tensor<2x2x!tt.ptr<i32>> {tt.contiguity = dense<[1, 2]> : tensor<2xi32>, tt.divisibility = dense<[4, 8]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
  %0 = tt.reshape %arg0 : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %1 = tt.reshape %arg1 : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %2 = tt.reshape %arg2 : tensor<2x1x2xi32> -> tensor<4xi32>
  %3 = tt.reshape %arg3 : tensor<4x4xi32> -> tensor<16xi32>
  %4 = tt.reshape %arg4 : tensor<2x2x!tt.ptr<i32>> -> tensor<4x1x!tt.ptr<i32>>
  tt.return
}

tt.func @global_divisibility_is_axis_independent(
    %arg0: tensor<2x2xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[8, 2]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>},
    %arg1: tensor<2x2xi32> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[2, 8]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>},
    %cond: i1) {
  %0 = tt.expand_dims %arg0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %1 = tt.trans %arg0 {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
  %2 = tt.broadcast %0 : tensor<1x2x2xi32> -> tensor<4x2x2xi32>
  %zero = arith.constant dense<0> : tensor<2x2xi32>
  %3 = arith.addi %arg0, %zero : tensor<2x2xi32>
  %4 = scf.if %cond -> tensor<2x2xi32> {
    scf.yield %arg0 : tensor<2x2xi32>
  } else {
    scf.yield %arg1 : tensor<2x2xi32>
  }
  tt.return
}

tt.func @broadcast() {
  %0 = arith.constant dense<64> : tensor<128xi32>
  %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
  %2 = tt.broadcast %1 : tensor<128x1xi32> -> tensor<128x128xi32>
  tt.return
}

tt.func @splat(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
  %0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>>
  tt.return
}

tt.func @cmp_all_contiguous() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<0> : tensor<128xi32>
  %2 = arith.cmpi eq, %0, %1 : tensor<128xi32>
  %3 = arith.cmpi ne, %0, %1 : tensor<128xi32>
  %4 = arith.cmpi slt, %0, %1 : tensor<128xi32>
  %5 = arith.cmpi sle, %0, %1 : tensor<128xi32>
  %6 = arith.cmpi sge, %0, %1 : tensor<128xi32>
  %7 = arith.cmpi sgt, %0, %1 : tensor<128xi32>
  %8 = arith.cmpi eq, %1, %0 : tensor<128xi32>
  %9 = arith.cmpi ne, %1, %0 : tensor<128xi32>
  %10 = arith.cmpi slt, %1, %0 : tensor<128xi32>
  %11 = arith.cmpi sle, %1, %0 : tensor<128xi32>
  %12 = arith.cmpi sge, %1, %0 : tensor<128xi32>
  %13 = arith.cmpi sgt, %1, %0 : tensor<128xi32>
  %14 = arith.constant dense<8> : tensor<128xi32>
  %15 = arith.cmpi sgt, %14, %0 : tensor<128xi32>
  %16 = arith.cmpi sgt, %14, %1 : tensor<128xi32>
  tt.return
}

tt.func @cmp_partial_contiguous() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<8> : tensor<128xi32>
  %3 = arith.constant dense<32> : tensor<128xi32>
  %4 = arith.remsi %0, %3 : tensor<128xi32>
  %5 = arith.cmpi eq, %4, %1 : tensor<128xi32>
  %6 = arith.cmpi ne, %4, %1 : tensor<128xi32>
  %7 = arith.cmpi slt, %4, %1 : tensor<128xi32>
  %8 = arith.cmpi sle, %4, %1 : tensor<128xi32>
  %9 = arith.cmpi sge, %4, %1 : tensor<128xi32>
  %10 = arith.cmpi sgt, %4, %1 : tensor<128xi32>
  %11 = arith.cmpi eq, %1, %4 : tensor<128xi32>
  %12 = arith.cmpi ne, %1, %4 : tensor<128xi32>
  %13 = arith.cmpi slt, %1, %4 : tensor<128xi32>
  %14 = arith.cmpi sle, %1, %4 : tensor<128xi32>
  %15 = arith.cmpi sge, %1, %4 : tensor<128xi32>
  %16 = arith.cmpi sgt, %1, %4 : tensor<128xi32>
  %17 = arith.constant dense<48> : tensor<128xi32>
  %18 = arith.remsi %0, %17 : tensor<128xi32>
  %19 = arith.cmpi eq, %18, %3 : tensor<128xi32>
  %20 = arith.cmpi ne, %18, %3 : tensor<128xi32>
  %21 = arith.cmpi slt, %18, %3 : tensor<128xi32>
  %22 = arith.cmpi sle, %18, %3 : tensor<128xi32>
  %23 = arith.cmpi sge, %18, %3 : tensor<128xi32>
  %24 = arith.cmpi sgt, %18, %3 : tensor<128xi32>
  %25 = arith.cmpi eq, %3, %18 : tensor<128xi32>
  %26 = arith.cmpi ne, %3, %18 : tensor<128xi32>
  %27 = arith.cmpi slt, %3, %18 : tensor<128xi32>
  %28 = arith.cmpi sle, %3, %18 : tensor<128xi32>
  %29 = arith.cmpi sge, %3, %18 : tensor<128xi32>
  %30 = arith.cmpi sgt, %3, %18 : tensor<128xi32>
  tt.return
}

tt.func @logic() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<64> : tensor<128xi32>
  %2 = arith.divsi %0, %1 : tensor<128xi32>
  %3 = arith.constant dense<8> : tensor<128xi32>
  %4 = arith.divsi %0, %3 : tensor<128xi32>
  %5 = arith.andi %0, %1 : tensor<128xi32>
  %6 = arith.ori %0, %1 : tensor<128xi32>
  %7 = arith.xori %0, %1 : tensor<128xi32>
  %8 = arith.andi %2, %4 : tensor<128xi32>
  %9 = arith.ori %2, %4 : tensor<128xi32>
  %10 = arith.xori %2, %4 : tensor<128xi32>
  tt.return
}

tt.func @select(%arg0 : i1, %arg1 : tensor<4xi1>) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<0> : tensor<128xi32>
  %2 = arith.cmpi eq, %0, %1 : tensor<128xi32>
  %3 = arith.cmpi slt, %0, %1 : tensor<128xi32>
  %4 = arith.constant 0 : i1
  %7 = tt.splat %4 : i1 -> tensor<128xi1>
  %5 = arith.select %4, %3, %7 : tensor<128xi1>
  %8 = arith.select %7, %3, %2 : tensor<128xi1>, tensor<128xi1>
  %9 = tt.expand_dims %2 {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %10 = tt.expand_dims %3 {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %11 = arith.select %arg0, %9, %10 : tensor<128x1xi1>
  %cst = arith.constant dense<4> : tensor<4xi32>
  %12 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %13 = arith.muli %12, %cst : tensor<4xi32>
  %14 = tt.make_range {end = 20 : i32, start = 16 : i32} : tensor<4xi32>
  %15 = arith.select %arg1, %12, %13 : tensor<4xi1>, tensor<4xi32>
  tt.return
}
}
