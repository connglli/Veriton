// Upstream Triton fixed regression passes: combine, canonicalize, licm, descriptor rewrite.
// Verify Veriton reports zero false positives on upstream Triton's fixed optimization passes.
// RUN: %veriton-tv %s > %t.1
// RUN: grep -q "0 incorrect transformations" %t.1 && grep -q "0 failed-to-prove transformations" %t.1 && grep -q "0 Veriton errors" %t.1
// RUN: %veriton-tv --passes=triton-licm,canonicalize %s > %t.2
// RUN: grep -q "0 incorrect transformations" %t.2 && grep -q "0 failed-to-prove transformations" %t.2 && grep -q "0 Veriton errors" %t.2
// RUN: %veriton-tv --passes=triton-rewrite-tensor-descriptor-to-pointer,canonicalize %s > %t.3
// RUN: grep -q "0 incorrect transformations" %t.3 && grep -q "0 failed-to-prove transformations" %t.3 && grep -q "0 Veriton errors" %t.3
module {
  tt.func public @addptr_i8_no_overflow_combine(%base: !tt.ptr<f32>) -> tensor<4x!tt.ptr<f32>> {
    %c127 = arith.constant dense<127> : tensor<4xi8>
    %c1 = arith.constant dense<1> : tensor<4xi8>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %bp, %c127 : tensor<4x!tt.ptr<f32>>, tensor<4xi8>
    %p2 = tt.addptr %p1, %c1 : tensor<4x!tt.ptr<f32>>, tensor<4xi8>
    tt.return %p2 : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @range_ult_negative_not_folded() -> tensor<8xi1> {
    %r = tt.make_range {start = -4 : i32, end = 4 : i32} : tensor<8xi32>
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %cmp = arith.cmpi ult, %r, %c8 : tensor<8xi32>
    tt.return %cmp : tensor<8xi1>
  }

  tt.func public @volatile_load_not_removed(%ptr: !tt.ptr<f32>) {
    %0 = tt.load %ptr {isVolatile = true} : !tt.ptr<f32>
    tt.return
  }

  tt.func public @licm_guarded_or_aliasing(%ptr: !tt.ptr<i32>, %lb: i32, %ub: i32, %x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %v = tt.load %ptr : !tt.ptr<i32>
      %n = arith.addi %acc, %v : i32
      tt.store %ptr, %x : !tt.ptr<i32>
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @descriptor_dynamic_shape_rewrite(%base: !tt.ptr<f32>, %shape: i32) -> tensor<4xf32> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %base, [%shape], [%c1_i64] : <f32>, <4xf32>
    %val = tt.descriptor_load %desc[%c0_i32] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %val : tensor<4xf32>
  }
}
