// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 46,55,56,57,58)
// CHECK-AXIS-INFO
// TEST-ARGS: --smt-to=5000
module {
tt.func public @chained_for(%8: tensor<16x16x!tt.ptr<bf16>> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>}) {
  %cst = arith.constant dense<0.000000e+00> : tensor<16x16xbf16>
  %c4_i32 = arith.constant 4 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i32 = arith.constant 0 : i32
  %cst_0 = arith.constant dense<64> : tensor<16x16xi32>
  %9 = scf.for %arg7 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg8 = %8) -> (tensor<16x16x!tt.ptr<bf16>>)  : i32 {
    %11 = tt.addptr %arg8, %cst_0 : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    scf.yield %11 : tensor<16x16x!tt.ptr<bf16>>
  }
  %10 = scf.for %arg7 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg8 = %9) -> (tensor<16x16x!tt.ptr<bf16>>)  : i32 {
    tt.store %arg8, %cst : tensor<16x16x!tt.ptr<bf16>>
    %11 = tt.addptr %arg8, %cst_0 : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    scf.yield %11 : tensor<16x16x!tt.ptr<bf16>>
  }
  tt.return
}

tt.func @mul_zero_constancy() {
  %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %zeros = arith.constant dense<0> : tensor<128xi32>
  %product = arith.muli %zeros, %range : tensor<128xi32>
  tt.return
}

tt.func @max_constancy() {
  %c5 = arith.constant dense<5> : tensor<4xi32>
  %c7 = arith.constant dense<7> : tensor<4xi32>
  %max = arith.maxsi %c5, %c7 : tensor<4xi32>
  tt.return
}

tt.func @select_same_value_constancy() {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %two = arith.constant dense<2> : tensor<4xi32>
  %mod = arith.remsi %range, %two : tensor<4xi32>
  %zero = arith.constant dense<0> : tensor<4xi32>
  %cond = arith.cmpi ne, %mod, %zero : tensor<4xi32>
  %lhs = arith.constant dense<42> : tensor<4xi32>
  %rhs = arith.constant dense<42> : tensor<4xi32>
  %sel = arith.select %cond, %lhs, %rhs : tensor<4xi1>, tensor<4xi32>
  tt.return
}

tt.func @select_cond_constancy_clamps_divisibility(%arg0: tensor<8xi1>) {
  %lhs = tt.make_range {end = 16 : i32, start = 8 : i32} : tensor<8xi32>
  %rhs = tt.make_range {end = 24 : i32, start = 16 : i32} : tensor<8xi32>
  %sel = arith.select %arg0, %lhs, %rhs : tensor<8xi1>, tensor<8xi32>
  tt.return
}
}
