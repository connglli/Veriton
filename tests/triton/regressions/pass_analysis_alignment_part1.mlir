// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 1,2,3,4,5,6,7,8,9,10)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
tt.func @cast() {
  %cst = arith.constant 1 : i32
  %0 = arith.extsi %cst : i32 to i64
  %cst_tensor = arith.constant dense<1> : tensor<128xi32>
  %1 = tt.bitcast %cst_tensor : tensor<128xi32> -> tensor<128xf32>
  tt.return
}

tt.func @int_to_ptr_alignment(
    %aligned: i64 {tt.divisibility = 16 : i32}, %unknown: i64,
    %tensor_addresses: tensor<4xi64> {tt.contiguity = 4 : i32, tt.divisibility = 16 : i32}) {
  %byte = tt.int_to_ptr %aligned : i64 -> !tt.ptr<i8>
  %word = tt.int_to_ptr %aligned : i64 -> !tt.ptr<f32>
  %unaligned = tt.int_to_ptr %unknown : i64 -> !tt.ptr<i8>
  %constant_address = arith.constant 16 : i64
  %constant_ptr = tt.int_to_ptr %constant_address : i64 -> !tt.ptr<i8>
  %tensor_byte_ptrs = tt.int_to_ptr %tensor_addresses : tensor<4xi64> -> tensor<4x!tt.ptr<i8>>
  %tensor_bool_ptrs = tt.int_to_ptr %tensor_addresses : tensor<4xi64> -> tensor<4x!tt.ptr<i1>>
  %tensor_word_ptrs = tt.int_to_ptr %tensor_addresses : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
  %splat_addresses = tt.splat %constant_address : i64 -> tensor<4xi64>
  %splat_ptrs = tt.int_to_ptr %splat_addresses : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
  tt.return
}

tt.func @ptr_to_int_alignment(
    %byte_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
    %word_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %unknown: !tt.ptr<i8>,
    %tensor_byte_ptrs: tensor<4x!tt.ptr<i8>> {tt.contiguity = 4 : i32, tt.divisibility = 16 : i32},
    %tensor_word_ptrs: tensor<4x!tt.ptr<f32>> {tt.contiguity = 4 : i32, tt.divisibility = 16 : i32},
    %less_aligned_ptrs: tensor<2x4x!tt.ptr<f32>> {tt.contiguity = dense<[1, 4]> : tensor<2xi32>, tt.divisibility = dense<2> : tensor<2xi32>, tt.constancy = dense<[2, 1]> : tensor<2xi32>}) {
  %byte_address = tt.ptr_to_int %byte_ptr : !tt.ptr<i8> -> i64
  %word_address = tt.ptr_to_int %word_ptr : !tt.ptr<f32> -> i64
  %unknown_address = tt.ptr_to_int %unknown : !tt.ptr<i8> -> i64
  %round_trip = tt.int_to_ptr %byte_address : i64 -> !tt.ptr<i8>
  %tensor_byte_addresses = tt.ptr_to_int %tensor_byte_ptrs : tensor<4x!tt.ptr<i8>> -> tensor<4xi64>
  %tensor_bool_ptrs = tt.bitcast %tensor_byte_ptrs : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i1>>
  %tensor_bool_addresses = tt.ptr_to_int %tensor_bool_ptrs : tensor<4x!tt.ptr<i1>> -> tensor<4xi64>
  %tensor_word_addresses = tt.ptr_to_int %tensor_word_ptrs : tensor<4x!tt.ptr<f32>> -> tensor<4xi64>
  %less_aligned_addresses = tt.ptr_to_int %less_aligned_ptrs : tensor<2x4x!tt.ptr<f32>> -> tensor<2x4xi64>
  tt.return
}

tt.func @integer_cast_constants() {
  %minus_one = arith.constant -1 : i8
  %unsigned = arith.extui %minus_one : i8 to i32
  %signed = arith.extsi %minus_one : i8 to i32
  %narrow = arith.trunci %unsigned : i32 to i8
  %true = arith.constant true
  %unsigned_bool = arith.extui %true : i1 to i32
  %signed_bool = arith.extsi %true : i1 to i32
  %splat = arith.constant dense<256> : tensor<4xi16>
  %zero = arith.trunci %splat : tensor<4xi16> to tensor<4xi8>
  tt.return
}

tt.func @wide_integer_cast_constants() {
  %minus_one = arith.constant -1 : i64
  %signed = arith.extsi %minus_one : i64 to i128
  %unsigned = arith.extui %minus_one : i64 to i128
  %round_trip = arith.trunci %unsigned : i128 to i64
  %narrow = arith.trunci %signed : i128 to i8
  tt.return
}

tt.func @narrow_integer_arithmetic_constants() {
  %min = arith.constant -128 : i8
  %one = arith.constant 1 : i8
  %sum = arith.addi %min, %min : i8
  %difference = arith.subi %min, %one : i8
  %sixteen = arith.constant dense<16> : tensor<4xi8>
  %product = arith.muli %sixteen, %sixteen : tensor<4xi8>
  %shift = arith.shli %min, %one : i8
  tt.return
}

tt.func @signed_unsigned_integer_constants() {
  %negative = arith.constant -7 : i8
  %one = arith.constant 1 : i8
  %two = arith.constant 2 : i8
  %signed_div = arith.divsi %negative, %two : i8
  %unsigned_div = arith.divui %negative, %two : i8
  %signed_rem = arith.remsi %negative, %two : i8
  %unsigned_rem = arith.remui %negative, %two : i8
  %signed_shift = arith.shrsi %negative, %one : i8
  %unsigned_shift = arith.shrui %negative, %one : i8
  %signed_min = arith.minsi %negative, %two : i8
  %unsigned_min = arith.minui %negative, %two : i8
  %signed_max = arith.maxsi %negative, %two : i8
  %unsigned_max = arith.maxui %negative, %two : i8
  %signed_cmp = arith.cmpi slt, %negative, %two : i8
  %unsigned_cmp = arith.cmpi ult, %negative, %two : i8
  tt.return
}

tt.func @invalid_integer_constants() {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  %min = arith.constant -128 : i8
  %minus_one = arith.constant -1 : i8
  %width = arith.constant 8 : i8
  %div_zero = arith.divsi %one, %zero : i8
  %rem_zero = arith.remui %one, %zero : i8
  %div_overflow = arith.divsi %min, %minus_one : i8
  %rem_min = arith.remsi %min, %minus_one : i8
  %left_overshift = arith.shli %one, %width : i8
  %right_overshift = arith.shrui %one, %width : i8
  tt.return
}

tt.func @integer_overflow_flags() {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  %two = arith.constant 2 : i8
  %min = arith.constant -128 : i8
  %max = arith.constant 127 : i8
  %signed_add = arith.addi %max, %one overflow<nsw> : i8
  %unsigned_sub = arith.subi %zero, %one overflow<nuw> : i8
  %unsigned_mul = arith.muli %min, %two overflow<nuw> : i8
  %signed_shift = arith.shli %max, %one overflow<nsw> : i8
  %valid = arith.addi %one, %two overflow<nsw, nuw> : i8
  tt.return
}

tt.func @integer_exact_flags() {
  %odd = arith.constant -7 : i8
  %even = arith.constant -8 : i8
  %one = arith.constant 1 : i8
  %two = arith.constant 2 : i8
  %signed_div = arith.divsi %odd, %two exact : i8
  %unsigned_div = arith.divui %odd, %two exact : i8
  %inexact_shift = arith.shrui %odd, %one exact : i8
  %valid_div = arith.divui %even, %two exact : i8
  %valid_shift = arith.shrsi %even, %one exact : i8
  tt.return
}
}
