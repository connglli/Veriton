// Upstream Triton compiler pass test: test/Triton/loop-invariant-code-motion.mlir (chunks 0 & 2, N=4 i32)
// Verifies --passes=triton-licm preserves semantics when hoisting unmasked and masked loads out of scf.for.
// PASSES: triton-licm
// TEST-ARGS: --unroll=4
module {
  tt.func public @hoist_load_without_mask(%arg0: tensor<4x!tt.ptr<i32>>, %arg3: i32, %arg4: i32, %arg5: tensor<4x!tt.ptr<i32>>) {
    %cst = arith.constant dense<0> : tensor<4xi32>
    %c1_i32 = arith.constant 1 : i32
    %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<4xi32>) : i32 {
      %2 = tt.load %arg0 : tensor<4x!tt.ptr<i32>>
      %3 = arith.addi %2, %2 : tensor<4xi32>
      %4 = arith.addi %arg6, %3 : tensor<4xi32>
      scf.yield %4 : tensor<4xi32>
    }
    tt.store %arg5, %1 : tensor<4x!tt.ptr<i32>>
    tt.return
  }

  tt.func public @hoist_load_with_mask(%arg0: tensor<4x!tt.ptr<i32>>, %arg1: tensor<4xi32>, %arg2: tensor<4xi32>, %arg3: i32, %arg4: i32, %arg5: tensor<4x!tt.ptr<i32>>) {
    %cst = arith.constant dense<0> : tensor<4xi32>
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.cmpi slt, %arg1, %arg2 : tensor<4xi32>
    %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<4xi32>) : i32 {
      %2 = tt.load %arg0, %0 : tensor<4x!tt.ptr<i32>>
      %3 = arith.addi %2, %2 : tensor<4xi32>
      %4 = arith.addi %arg6, %3 : tensor<4xi32>
      scf.yield %4 : tensor<4xi32>
    }
    tt.store %arg5, %1, %0 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
