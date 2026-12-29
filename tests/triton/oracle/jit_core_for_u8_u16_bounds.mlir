// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (unsigned u8/u16 loop bounds zero-extension)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:4 --arg=2=i8:-6 --arg=3=i16:258 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_for_u8_u16_bounds(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>, %lb_u8: i8, %ub_u16: i16) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %acc = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %acc_0 = tt.addptr %acc, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %acc_1 = tt.load %acc_0 : tensor<4x!tt.ptr<i32>>
    %0 = arith.extui %lb_u8 : i8 to i32
    %1 = arith.extui %ub_u16 : i16 to i32
    %acc_2 = scf.for %i = %0 to %1 step %c1_i32 iter_args(%acc_3 = %acc_1) -> (tensor<4xi32>)  : i32 {
      %acc_4 = tt.splat %i : i32 -> tensor<4xi32>
      %acc_5 = arith.addi %acc_3, %acc_4 : tensor<4xi32>
      scf.yield %acc_5 : tensor<4xi32>
    }
    %2 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %3 = tt.addptr %2, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %3, %acc_2 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
