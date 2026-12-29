// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (nested for + if/elif/else loop-carried state)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:4 --arg=2=i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_nested_for_if_elif(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>, %k_iters: i32) attributes {noinline = false} {
    %cst = arith.constant dense<2> : tensor<4xi32>
    %cst_0 = arith.constant dense<1> : tensor<4xi32>
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %acc = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %acc_1 = tt.addptr %acc, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %acc_2 = tt.load %acc_1 : tensor<4x!tt.ptr<i32>>
    %acc_3 = scf.for %i = %c0_i32 to %k_iters step %c1_i32 iter_args(%acc_4 = %acc_2) -> (tensor<4xi32>)  : i32 {
      %2 = arith.cmpi eq, %i, %c0_i32 : i32
      %3 = scf.if %2 -> (tensor<4xi32>) {
        %acc_5 = arith.addi %acc_4, %cst_0 : tensor<4xi32>
        scf.yield %acc_5 : tensor<4xi32>
      } else {
        %4 = arith.cmpi eq, %i, %c1_i32 : i32
        %acc_5 = scf.if %4 -> (tensor<4xi32>) {
          %acc_6 = arith.muli %acc_4, %cst : tensor<4xi32>
          scf.yield %acc_6 : tensor<4xi32>
        } else {
          %acc_6 = tt.splat %i : i32 -> tensor<4xi32>
          %acc_7 = arith.subi %acc_4, %acc_6 : tensor<4xi32>
          scf.yield %acc_7 : tensor<4xi32>
        }
        scf.yield %acc_5 : tensor<4xi32>
      }
      scf.yield %3 : tensor<4xi32>
    }
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %1, %acc_3 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
