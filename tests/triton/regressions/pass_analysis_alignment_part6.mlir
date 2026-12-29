// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 59,60,61,62,63,64,65,66)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
tt.func @select_pointer_groups(
    %lhs: tensor<8x!tt.ptr<f32>> {tt.contiguity = 8 : i32, tt.divisibility = 64 : i32},
    %rhs: tensor<8x!tt.ptr<f32>> {tt.contiguity = 8 : i32, tt.divisibility = 64 : i32},
    %whole: tensor<8xi1> {tt.constancy = 8 : i32},
    %half: tensor<8xi1> {tt.constancy = 4 : i32},
    %each: tensor<8xi1>) {
  %same_groups = arith.select %whole, %lhs, %rhs : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  %split_groups = arith.select %half, %lhs, %rhs : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  %split_elements = arith.select %each, %lhs, %rhs : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  tt.return
}

tt.func @select_pointer_mixed_groups(
    %lhs: tensor<8x!tt.ptr<f32>> {tt.contiguity = 8 : i32, tt.divisibility = 64 : i32},
    %rhs: tensor<8x!tt.ptr<f32>> {tt.contiguity = 4 : i32, tt.divisibility = 64 : i32},
    %cond: tensor<8xi1> {tt.constancy = 8 : i32}) {
  %mixed = arith.select %cond, %lhs, %rhs : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  %poison = ub.poison : tensor<8x!tt.ptr<f32>>
  %defined = arith.select %cond, %lhs, %poison : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  tt.return
}

tt.func @select_aligned_splats(
    %lhs: !tt.ptr<f32> {tt.divisibility = 64 : i32},
    %rhs: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %cond: tensor<8xi1>) {
  %a = tt.splat %lhs : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %b = tt.splat %rhs : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %pointers = arith.select %cond, %a, %b : tensor<8xi1>, tensor<8x!tt.ptr<f32>>
  %c64 = arith.constant dense<64> : tensor<8xi32>
  %c32 = arith.constant dense<32> : tensor<8xi32>
  %integers = arith.select %cond, %c64, %c32 : tensor<8xi1>, tensor<8xi32>
  tt.return
}

tt.func @select_integer_groups(%whole: tensor<8xi1> {tt.constancy = 8 : i32},
                               %half: tensor<8xi1> {tt.constancy = 4 : i32}) {
  %lhs = tt.make_range {end = 72 : i32, start = 64 : i32} : tensor<8xi32>
  %rhs = tt.make_range {end = 136 : i32, start = 128 : i32} : tensor<8xi32>
  %same_groups = arith.select %whole, %lhs, %rhs : tensor<8xi1>, tensor<8xi32>
  %split_groups = arith.select %half, %lhs, %rhs : tensor<8xi1>, tensor<8xi32>
  tt.return
}

tt.func @cmp_after_max_constancy() {
  %c5 = arith.constant dense<5> : tensor<4xi32>
  %c7 = arith.constant dense<7> : tensor<4xi32>
  %max = arith.maxsi %c5, %c7 : tensor<4xi32>
  %cmp = arith.cmpi sgt, %max, %c5 : tensor<4xi32>
  tt.return
}

tt.func public @test_inductor_for() {
  %c64_i32 = arith.constant 64 : i32
  %c0_i64 = arith.constant 0 : i64
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c64_i64 = arith.constant 64 : i64
  %0 = arith.cmpi slt, %c0_i32, %c1_i32 : i32

  %1:2 = scf.if %0 -> (i32, i32) {
    scf.yield %c0_i32, %c64_i32 : i32, i32
  } else {
    scf.yield %c1_i32, %c64_i32 : i32, i32
  }

  %2 = scf.for %arg0 = %1#0 to %1#1 step %c64_i32 iter_args(%arg1 = %c0_i64) -> (i64)  : i32 {
    %3 = arith.addi %arg1, %c64_i64 : i64
    scf.yield %3 : i64
  }
  tt.return
}

tt.func @dead_op_pessimistic() {
  %c5 = arith.constant dense<5> : tensor<4xi32>
  %c7 = arith.constant dense<7> : tensor<4xi32>
  %false = arith.constant false
  scf.if %false {
    %add = arith.addi %c5, %c7 : tensor<4xi32>
  }
  tt.return
}

tt.func @negative_constants() {
  %neg8_scalar = arith.constant -8 : i32
  %neg8_dense = arith.constant dense<-8> : tensor<128xi32>
  %sixteen = arith.constant dense<16> : tensor<128xi32>
  %sum = arith.addi %neg8_dense, %sixteen : tensor<128xi32>
  tt.return
}
}
