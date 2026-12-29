// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 11,12,13,14,15,16,17,18,19,20)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
tt.func @integer_cast_flags() {
  %negative = arith.constant -1 : i8
  %positive = arith.constant 1 : i8
  %unsigned_byte = arith.constant 255 : i16
  %signed_byte = arith.constant -1 : i16
  %negative_ext = arith.extui %negative nneg : i8 to i16
  %positive_ext = arith.extui %positive nneg : i8 to i16
  %signed_trunc_overflow = arith.trunci %unsigned_byte overflow<nsw> : i16 to i8
  %unsigned_trunc = arith.trunci %unsigned_byte overflow<nuw> : i16 to i8
  %unsigned_trunc_overflow = arith.trunci %signed_byte overflow<nuw> : i16 to i8
  %signed_trunc = arith.trunci %signed_byte overflow<nsw> : i16 to i8
  tt.return
}

tt.func @bitcast_pointer_element_width(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i1> {tt.divisibility = 16 : i32}) {
  %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %ptrs = tt.addptr %base, %range : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %same_width = tt.bitcast %ptrs : tensor<128x!tt.ptr<f32>> -> tensor<128x!tt.ptr<i32>>
  %cast = tt.bitcast %ptrs : tensor<128x!tt.ptr<f32>> -> tensor<128x!tt.ptr<f16>>
  %cast_fp8 = tt.bitcast %cast : tensor<128x!tt.ptr<f16>> -> tensor<128x!tt.ptr<f8E4M3FN>>
  %byte_base = tt.splat %arg1 : !tt.ptr<i1> -> tensor<128x!tt.ptr<i1>>
  %byte_ptrs = tt.addptr %byte_base, %range : tensor<128x!tt.ptr<i1>>, tensor<128xi32>
  %same_storage_width = tt.bitcast %byte_ptrs : tensor<128x!tt.ptr<i1>> -> tensor<128x!tt.ptr<i8>>
  tt.return
}

tt.func @add(%arg0: tensor<128xi32> {tt.contiguity = 1 : i32, tt.divisibility = 4 : i32, tt.constancy = 2: i32}, %arg1: tensor<128xi32> {tt.contiguity = 4 : i32, tt.divisibility = 4 : i32, tt.constancy = 1: i32}) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<1> : tensor<128xi32>
  %2 = arith.addi %0, %1 : tensor<128xi32>
  %3 = arith.constant dense<127> : tensor<128xi32>
  %4 = arith.addi %1, %3 : tensor<128xi32>
  %5 = arith.addi %0, %0 : tensor<128xi32>
  %odd = tt.make_range {end = 129 : i32, start = 1 : i32} : tensor<128xi32>
  %even_plus_odd = arith.addi %0, %odd : tensor<128xi32>
  %odd_plus_odd = arith.addi %odd, %odd : tensor<128xi32>
  %9 = arith.addi %0, %arg0 : tensor<128xi32>
  %11 = arith.addi %arg1, %arg1 : tensor<128xi32>
  %12 = arith.addi %arg0, %arg0 : tensor<128xi32>
  tt.return
}

tt.func @addptr(%arg0: !tt.ptr<i1> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<i64> {tt.divisibility = 16 : i32}) {
  %cst1 = arith.constant 1 : i32
  %0 = tt.addptr %arg0, %cst1 : !tt.ptr<i1>, i32
  %1 = tt.addptr %arg1, %cst1 : !tt.ptr<i8>, i32
  %2 = tt.addptr %arg2, %cst1 : !tt.ptr<i16>, i32
  %3 = tt.addptr %arg3, %cst1 : !tt.ptr<i32>, i32
  %4 = tt.addptr %arg4, %cst1 : !tt.ptr<i64>, i32
  %cst4 = arith.constant 4 : i32
  %5 = tt.addptr %arg0, %cst4 : !tt.ptr<i1>, i32
  %6 = tt.addptr %arg1, %cst4 : !tt.ptr<i8>, i32
  %7 = tt.addptr %arg2, %cst4 : !tt.ptr<i16>, i32
  %8 = tt.addptr %arg3, %cst4 : !tt.ptr<i32>, i32
  %9 = tt.addptr %arg4, %cst4 : !tt.ptr<i64>, i32
  %10 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %11 = tt.expand_dims %10 {axis = 0: i32} : tensor<128xi32> -> tensor<1x128xi32>
  %12 = tt.broadcast %11 : tensor<1x128xi32> -> tensor<128x128xi32>
  %13 = tt.splat %arg0 : !tt.ptr<i1> -> tensor<128x128x!tt.ptr<i1>>
  %14 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x128x!tt.ptr<i8>>
  %15 = tt.splat %arg2 : !tt.ptr<i16> -> tensor<128x128x!tt.ptr<i16>>
  %16 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<128x128x!tt.ptr<i32>>
  %17 = tt.splat %arg4 : !tt.ptr<i64> -> tensor<128x128x!tt.ptr<i64>>
  %18 = tt.addptr %13, %12 : tensor<128x128x!tt.ptr<i1>>, tensor<128x128xi32>
  %19 = tt.addptr %14, %12 : tensor<128x128x!tt.ptr<i8>>, tensor<128x128xi32>
  %20 = tt.addptr %15, %12 : tensor<128x128x!tt.ptr<i16>>, tensor<128x128xi32>
  %21 = tt.addptr %16, %12 : tensor<128x128x!tt.ptr<i32>>, tensor<128x128xi32>
  %22 = tt.addptr %17, %12 : tensor<128x128x!tt.ptr<i64>>, tensor<128x128xi32>
  tt.return
}

tt.func @sub(%arg0: tensor<128xi32> {tt.contiguity = 1 : i32, tt.divisibility = 4 : i32, tt.constancy = 2: i32}, %arg1: tensor<128xi32> {tt.contiguity = 4 : i32, tt.divisibility = 4 : i32, tt.constancy = 1: i32}) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<1> : tensor<128xi32>
  %2 = arith.subi %0, %1 : tensor<128xi32>
  %3 = arith.subi %1, %0 : tensor<128xi32>
  %4 = arith.constant dense<129> : tensor<128xi32>
  %5 = arith.subi %4, %1 : tensor<128xi32>
  %rhs_range = tt.make_range {end = 144 : i32, start = 16 : i32} : tensor<128xi32>
  %sub_clamp = arith.subi %0, %rhs_range : tensor<128xi32>
  %even_even_diff_contig = arith.subi %0, %arg1 : tensor<128xi32>
  %arg1_plus_one = arith.addi %arg1, %1 : tensor<128xi32>
  %6 = arith.subi %0, %0 : tensor<128xi32>
  %odd = tt.make_range {end = 129 : i32, start = 1 : i32} : tensor<128xi32>
  %even_minus_odd = arith.subi %0, %odd : tensor<128xi32>
  %odd_minus_arg1_plus_one = arith.subi %odd, %arg1_plus_one : tensor<128xi32>
  %7 = arith.subi %0, %arg0 : tensor<128xi32>
  %8 = arith.subi %arg1, %arg1 : tensor<128xi32>
  %9 = arith.subi %arg0, %arg0 : tensor<128xi32>
  tt.return
}

tt.func @mul(%arg0: i64 {tt.divisibility = 16 : i32}) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<1> : tensor<128xi32>
  %2 = arith.muli %0, %1 : tensor<128xi32>
  %3 = arith.constant dense<128> : tensor<128xi32>
  %4 = arith.muli %3, %1 : tensor<128xi32>
  %5 = arith.constant dense<2> : tensor<128xi32>
  %6 = arith.muli %4, %5 : tensor<128xi32>
  %7 = arith.constant 4611686018427387904: i64
  %8 = arith.muli %arg0, %7 : i64
  tt.return
}

tt.func @div(%arg0: i32 {tt.divisibility = 16 : i32}) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<1> : tensor<128xi32>
  %2 = arith.divsi %0, %1 : tensor<128xi32>
  %3 = arith.divui %1, %0 : tensor<128xi32>
  %4 = arith.constant dense<64> : tensor<128xi32>
  %5 = arith.divsi %0, %4 : tensor<128xi32>
  %6 = arith.divsi %4, %0 : tensor<128xi32>
  %7 = arith.divsi %4, %1 : tensor<128xi32>
  %8 = arith.constant dense<66> : tensor<128xi32>
  %9 = arith.divui %0, %8 : tensor<128xi32>
  %10 = tt.make_range {end = 8320 : i32, start = 8192 : i32} : tensor<128xi32>
  %11 = arith.divsi %10, %4 : tensor<128xi32>
  %12 = arith.constant 2 : i32
  %13 = arith.divsi %arg0, %12 : i32
  %14 = arith.constant 32 : i32
  %15 = arith.divsi %arg0, %14 : i32
  %16 = arith.constant 6 : i32
  %17 = arith.divsi %arg0, %16 : i32
  %18 = arith.constant dense<2> : tensor<128xi32>
  %19 = arith.divsi %0, %18 : tensor<128xi32>
  tt.return
}

tt.func @rem() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<1> : tensor<128xi32>
  %2 = arith.remsi %0, %1 : tensor<128xi32>
  %3 = arith.remui %1, %0 : tensor<128xi32>
  %4 = arith.constant dense<64> : tensor<128xi32>
  %5 = arith.remsi %0, %4 : tensor<128xi32>
  %6 = arith.remsi %4, %0 : tensor<128xi32>
  %7 = arith.constant dense<66> : tensor<128xi32>
  %8 = arith.remui %0, %7 : tensor<128xi32>
  %9 = arith.constant dense<192> : tensor<128xi32>
  %10 = arith.remsi %0, %9 : tensor<128xi32>
  %11 = arith.remsi %9, %0 : tensor<128xi32>
  %12 = tt.make_range {end = 160 : i32, start = 32 : i32} : tensor<128xi32>
  %13 = arith.remsi %0, %12 : tensor<128xi32>
  %14 = arith.remsi %12, %0 : tensor<128xi32>
  %15 = arith.remsi %12, %4 : tensor<128xi32>
  %16 = arith.remsi %4, %12 : tensor<128xi32>
  %short_range = tt.make_range {end = 36 : i32, start = 32 : i32} : tensor<4xi32>
  %large_divisor = arith.constant dense<64> : tensor<4xi32>
  %preserved_group = arith.remui %short_range, %large_divisor : tensor<4xi32>
  tt.return
}

tt.func @rem_partial_groups(%divisor: tensor<32xi32> {tt.divisibility = 2 : i32, tt.constancy = 16 : i32}) {
  %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %partial_rhs_signed = arith.remsi %range, %divisor : tensor<32xi32>
  %partial_rhs_unsigned = arith.remui %range, %divisor : tensor<32xi32>

  %eight = arith.constant dense<8> : tensor<32xi32>
  %two = arith.constant dense<2> : tensor<32xi32>
  %partial_range = arith.remui %range, %eight : tensor<32xi32>
  %partial_lhs_signed = arith.remsi %partial_range, %two : tensor<32xi32>
  %partial_lhs_unsigned = arith.remui %partial_range, %two : tensor<32xi32>
  tt.return
}

tt.func @rem_unit_contiguity(
    %lhs: tensor<8xi32> {tt.divisibility = 4 : i32},
    %rhs: tensor<8xi32> {tt.divisibility = 2 : i32},
    %scalar_lhs: i32 {tt.divisibility = 8 : i32},
    %scalar_rhs: i32 {tt.divisibility = 4 : i32}) {
  %tensor_signed = arith.remsi %lhs, %rhs : tensor<8xi32>
  %tensor_unsigned = arith.remui %lhs, %rhs : tensor<8xi32>
  %scalar_signed = arith.remsi %scalar_lhs, %scalar_rhs : i32
  %scalar_unsigned = arith.remui %scalar_lhs, %scalar_rhs : i32
  tt.return
}
}
