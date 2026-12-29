// Upstream Triton pass test: test/Triton/combine.mlir (part 2)
// RUN: %veriton-tv --smt-to=5000 --passes=triton-combine %s | grep -q "0 incorrect transformations"
module {
tt.func @test_not_combine_addptr_pattern_1(%base: !tt.ptr<f32>, %idx0: tensor<8xi32>) -> tensor<8x!tt.ptr<f32>> {
    %off1 = arith.constant 15 : i32

    %base_ = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %idx1 = tt.splat %off1 : i32 -> tensor<8xi32>

    %ptr0 = tt.addptr %base_, %idx0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %ptr1 = tt.addptr %ptr0, %idx1 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.return %ptr1 : tensor<8x!tt.ptr<f32>>
}

tt.func @test_not_combine_addptr_pattern(%base: !tt.ptr<f32>) -> tensor<8x!tt.ptr<f32>> {
    %off0 = arith.constant 10 : i16
    %off1 = arith.constant 15 : i32


    %base_ = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>

    %idx0 = tt.splat %off0 : i16 -> tensor<8xi16>
    %idx1 = tt.splat %off1 : i32 -> tensor<8xi32>

    %ptr0 = tt.addptr %base_, %idx0 : tensor<8x!tt.ptr<f32>>, tensor<8xi16>
    %ptr1 = tt.addptr %ptr0, %idx1 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>

    tt.return %ptr1 : tensor<8x!tt.ptr<f32>>
}

tt.func @test_not_combine_addptr_pattern_overflow(%base: !tt.ptr<f32>) -> tensor<8x!tt.ptr<f32>> {
    %off0 = arith.constant 127 : i8
    %off1 = arith.constant 1 : i8


    %base_ = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>

    %idx0 = tt.splat %off0 : i8 -> tensor<8xi8>
    %idx1 = tt.splat %off1 : i8 -> tensor<8xi8>

    %ptr0 = tt.addptr %base_, %idx0 : tensor<8x!tt.ptr<f32>>, tensor<8xi8>
    %ptr1 = tt.addptr %ptr0, %idx1 : tensor<8x!tt.ptr<f32>>, tensor<8xi8>

    tt.return %ptr1 : tensor<8x!tt.ptr<f32>>
}

tt.func @test_combine_select_masked_load_pattern(%ptr: tensor<8x!tt.ptr<f32>>, %cond: i1) -> (tensor<8xf32>, tensor<8xf32>) {
    %mask = tt.splat %cond : i1 -> tensor<8xi1>
    %false_val = arith.constant dense<0.0> : tensor<8xf32>

    %x = tt.load %ptr, %mask, %false_val : tensor<8x!tt.ptr<f32>>
    %0 = arith.select %cond, %x, %false_val : tensor<8xf32>

    %y = tt.load %ptr, %mask, %false_val : tensor<8x!tt.ptr<f32>>
    %1 = arith.select %cond, %y, %false_val : tensor<8xf32>

    tt.return %0, %1 : tensor<8xf32>, tensor<8xf32>
}

tt.func @test_combine_select_volatile_masked_load_single_use(%ptr: tensor<8x!tt.ptr<f32>>, %cond: i1, %old_other: tensor<8xf32>, %false_value: tensor<8xf32>) -> tensor<8xf32> {
    %mask = tt.splat %cond : i1 -> tensor<8xi1>
    %load = tt.load %ptr, %mask, %old_other {isVolatile = true} : tensor<8x!tt.ptr<f32>>
    %select = arith.select %cond, %load, %false_value : tensor<8xf32>
    tt.return %select : tensor<8xf32>
}

tt.func @test_not_combine_select_volatile_masked_load_multi_use(%ptr: tensor<8x!tt.ptr<f32>>, %cond: i1, %old_other: tensor<8xf32>, %false_value: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
    %mask = tt.splat %cond : i1 -> tensor<8xi1>
    %load = tt.load %ptr, %mask, %old_other {isVolatile = true} : tensor<8x!tt.ptr<f32>>
    %select = arith.select %cond, %load, %false_value : tensor<8xf32>
    tt.return %select, %load : tensor<8xf32>, tensor<8xf32>
}

tt.func @test_not_combine_select_volatile_masked_load_false_after(%ptr: tensor<8x!tt.ptr<f32>>, %cond: i1, %old_other: tensor<8xf32>) -> tensor<8xf32> {
    %mask = tt.splat %cond : i1 -> tensor<8xi1>
    %load = tt.load %ptr, %mask, %old_other {isVolatile = true} : tensor<8x!tt.ptr<f32>>
    %false_value = arith.negf %old_other : tensor<8xf32>
    %select = arith.select %cond, %load, %false_value : tensor<8xf32>
    tt.return %select : tensor<8xf32>
}

tt.func @test_not_combine_select_masked_load_false_after(%ptr: tensor<8x!tt.ptr<f32>>, %cond: i1, %old_other: tensor<8xf32>) -> tensor<8xf32> {
    %mask = tt.splat %cond : i1 -> tensor<8xi1>
    %load = tt.load %ptr, %mask, %old_other : tensor<8x!tt.ptr<f32>>
    %false_value = arith.negf %old_other : tensor<8xf32>
    %select = arith.select %cond, %load, %false_value : tensor<8xf32>
    tt.return %select : tensor<8xf32>
}
}
