// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunks 31,32,33,34,35,36,37,38,40,41)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
module {
tt.func @shift(%arg0: i32 {tt.divisibility = 4 : i32}) {
  %s = tt.splat %arg0 : i32 -> tensor<128xi32>
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = arith.constant dense<8> : tensor<128xi32>
  %2 = arith.constant dense<4> : tensor<128xi32>
  %3 = arith.shli %0, %1 : tensor<128xi32>
  %4 = arith.shrsi %0, %2 : tensor<128xi32>
  %5 = arith.shli %1, %2 : tensor<128xi32>
  %6 = arith.shli %1, %s : tensor<128xi32>
  %unknown_left = arith.shli %0, %s : tensor<128xi32>
  %7 = arith.shrsi %0, %s : tensor<128xi32>
  tt.return
}

tt.func @max_min() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = tt.make_range {end = 192 : i32, start = 64 : i32} : tensor<128xi32>
  %2 = arith.maxsi %0, %1 : tensor<128xi32>
  %3 = arith.minsi %0, %1 : tensor<128xi32>
  %4 = arith.constant dense<8> : tensor<128xi32>
  %5 = arith.constant dense<4> : tensor<128xi32>
  %6 = arith.maxsi %4, %5 : tensor<128xi32>
  tt.return
}

tt.func @contiguity_dependent_divisibility(%arg0: tensor<8xi32> {tt.contiguity = 8 : i32, tt.divisibility = 4 : i32, tt.constancy = 1 : i32}, %arg1: tensor<8xi32> {tt.contiguity = 2 : i32, tt.divisibility = 8 : i32, tt.constancy = 1 : i32}) {
  %0 = arith.maxsi %arg0, %arg1 : tensor<8xi32>
  %1 = arith.minsi %arg0, %arg1 : tensor<8xi32>
  %2 = arith.constant 0 : i1
  %3 = arith.select %2, %0, %1 : tensor<8xi32>
  tt.return
}

tt.func @if(%i1 : i1) {
  %cst_64 = arith.constant dense<64> : tensor<128x32xi32>
  %cst_1 = arith.constant dense<1> : tensor<128x32xi32>
  %a = arith.muli %cst_64, %cst_1 : tensor<128x32xi32>
  %ret = scf.if %i1 -> tensor<128x32xi32> {
    scf.yield %a : tensor<128x32xi32>
  } else {
    scf.yield %cst_1 : tensor<128x32xi32>
  }
  tt.return
}

tt.func @for() {
  %a_init = arith.constant dense<0> : tensor<128x32xi32>
  %b_init = arith.constant dense<1> : tensor<128x32xi32>
  %c_init = arith.constant dense<4> : tensor<128x32xi32>
  %ub = arith.constant 128 : i32
  %lb = arith.constant 0 : i32
  %step = arith.constant 16 : i32
  %a, %b, %c = scf.for %iv = %lb to %ub step %step iter_args(%a = %a_init, %b = %b_init, %c = %c_init) -> (tensor<128x32xi32>, tensor<128x32xi32>, tensor<128x32xi32>) : i32 {
    %t = arith.addi %iv, %lb : i32
    scf.yield %b, %a, %c : tensor<128x32xi32>, tensor<128x32xi32>, tensor<128x32xi32>
  }
  tt.return
}

tt.func @for_dynamic(%lb: i32 {tt.divisibility = 16 : i32}, %step: i32 {tt.divisibility = 8 : i32}, %ub: i32) {
  %c0 = arith.constant 0 : i32
  scf.for %iv = %lb to %ub step %step : i32 {
    %t = arith.addi %iv, %c0 : i32
  }
  tt.return
}

tt.func @for_if(%i1: i1, %arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c10_i32 = arith.constant 10 : i32
  %cst = arith.constant dense<64> : tensor<128x64xi32>
  %1 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>>
  %2 = scf.for %arg9 = %c0_i32 to %c10_i32 step %c1_i32 iter_args(%arg1 = %1) -> (tensor<128x64x!tt.ptr<f16>>): i32 {
    %3 = scf.if %i1 -> (tensor<128x64x!tt.ptr<f16>>) {
      scf.yield %arg1 : tensor<128x64x!tt.ptr<f16>>
    } else {
      scf.yield %arg1 : tensor<128x64x!tt.ptr<f16>>
    }
    %4 = tt.addptr %3, %cst : tensor<128x64x!tt.ptr<f16>>, tensor<128x64xi32>
    scf.yield %1 : tensor<128x64x!tt.ptr<f16>>
  }
  tt.return
}

tt.func @for_if_for(%i1: i1, %arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 8 : i32}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c10_i32 = arith.constant 10 : i32
  %cst = arith.constant dense<64> : tensor<128x64xi32>
  %1 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>>
  %2 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>>
  %3 = scf.for %arg9 = %c0_i32 to %c10_i32 step %c1_i32 iter_args(%arg2 = %1) -> (tensor<128x64x!tt.ptr<f16>>) : i32 {
    %4 = scf.if %i1 -> (tensor<128x64x!tt.ptr<f16>>) {
      %5 = scf.for %arg10 = %c0_i32 to %c10_i32 step %c1_i32 iter_args(%arg3 = %2) -> (tensor<128x64x!tt.ptr<f16>>) : i32 {
        scf.yield %arg3 : tensor<128x64x!tt.ptr<f16>>
      }
      scf.yield %5 : tensor<128x64x!tt.ptr<f16>>
    } else {
      scf.yield %arg2 : tensor<128x64x!tt.ptr<f16>>
    }
    %6 = tt.addptr %4, %cst : tensor<128x64x!tt.ptr<f16>>, tensor<128x64xi32>
    scf.yield %1 : tensor<128x64x!tt.ptr<f16>>
  }
  tt.return
}

tt.func @load_constancy(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 1 : i32}) {
  %sixteen = arith.constant dense<16> : tensor<1024xi32>
  %eight = arith.constant dense<8> : tensor<1024xi32>
  %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %2 = arith.divsi %1, %sixteen : tensor<1024xi32>
  %3 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %4 = tt.splat %arg1 : i32 -> tensor<1024xi32>
  %5 = arith.divsi %1, %eight : tensor<1024xi32>
  %6 = arith.cmpi slt, %5, %4 : tensor<1024xi32>
  %7 = tt.addptr %3, %2 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %7 : tensor<1024x!tt.ptr<i32>>
  %9 = tt.load %7, %6 : tensor<1024x!tt.ptr<i32>>
  %10 = tt.load %7, %6, %1 : tensor<1024x!tt.ptr<i32>>
  %11 = tt.load %7, %6, %5 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

tt.func @store_constant_align(%addr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
  %pid = tt.get_program_id x : i32
  %c128_i32 = arith.constant 128 : i32
  %1 = arith.muli %pid, %c128_i32 : i32
  %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %3 = tt.splat %1 : i32 -> tensor<128xi32>
  %4 = arith.addi %3, %2 : tensor<128xi32>
  %5 = tt.splat %addr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %6 = tt.addptr %5, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %9 = tt.splat %n : i32 -> tensor<128xi32>
  %mask = arith.cmpi slt, %4, %9 : tensor<128xi32>
  %cst = arith.constant dense<0.0> : tensor<128xf32>
  tt.store %5, %cst, %mask : tensor<128x!tt.ptr<f32>>
  tt.return
}
}
