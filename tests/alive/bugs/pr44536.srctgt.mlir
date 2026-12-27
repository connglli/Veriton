// Ported from Alive2: alive-tv/bugs/pr44536.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%arr: !tt.ptr<i32>) -> i32 {
    %o1 = arith.constant 1 : i64
    %o2 = arith.constant 2 : i64
    %o3 = arith.constant 3 : i64
    %o4 = arith.constant 4 : i64
    %o5 = arith.constant 5 : i64
    %o6 = arith.constant 6 : i64
    %o7 = arith.constant 7 : i64
    %v0 = tt.load %arr : !tt.ptr<i32>
    %p1 = tt.addptr %arr, %o1 : !tt.ptr<i32>, i64
    %v1 = tt.load %p1 : !tt.ptr<i32>
    %a0 = arith.addi %v1, %v0 overflow<nsw> : i32
    %p2 = tt.addptr %arr, %o2 : !tt.ptr<i32>, i64
    %v2 = tt.load %p2 : !tt.ptr<i32>
    %a1 = arith.addi %v2, %a0 overflow<nsw> : i32
    %p3 = tt.addptr %arr, %o3 : !tt.ptr<i32>, i64
    %v3 = tt.load %p3 : !tt.ptr<i32>
    %a2 = arith.addi %v3, %a1 overflow<nsw> : i32
    %p4 = tt.addptr %arr, %o4 : !tt.ptr<i32>, i64
    %v4 = tt.load %p4 : !tt.ptr<i32>
    %a3 = arith.addi %v4, %a2 overflow<nsw> : i32
    %p5 = tt.addptr %arr, %o5 : !tt.ptr<i32>, i64
    %v5 = tt.load %p5 : !tt.ptr<i32>
    %a4 = arith.addi %v5, %a3 overflow<nsw> : i32
    %p6 = tt.addptr %arr, %o6 : !tt.ptr<i32>, i64
    %v6 = tt.load %p6 : !tt.ptr<i32>
    %a5 = arith.addi %v6, %a4 overflow<nsw> : i32
    %p7 = tt.addptr %arr, %o7 : !tt.ptr<i32>, i64
    %v7 = tt.load %p7 : !tt.ptr<i32>
    %a6 = arith.addi %v7, %a5 overflow<nsw> : i32
    tt.return %a6 : i32
  }
  tt.func public @tgt(%arr: !tt.ptr<i32>) -> i32 {
    %rng = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %base = tt.splat %arr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %ptrs = tt.addptr %base, %rng : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %v = tt.load %ptrs : tensor<8x!tt.ptr<i32>>
    %idx1 = arith.constant dense<[4, 5, 6, 7, 0, 0, 0, 0]> : tensor<8xi32>
    %shuf1 = tt.gather %v[%idx1] {axis = 0 : i32} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
    %rdx1 = arith.addi %v, %shuf1 overflow<nsw> : tensor<8xi32>
    %idx2 = arith.constant dense<[2, 3, 0, 0, 0, 0, 0, 0]> : tensor<8xi32>
    %shuf2 = tt.gather %rdx1[%idx2] {axis = 0 : i32} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
    %rdx2 = arith.addi %rdx1, %shuf2 overflow<nsw> : tensor<8xi32>
    %idx3 = arith.constant dense<[1, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi32>
    %shuf3 = tt.gather %rdx2[%idx3] {axis = 0 : i32} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
    %rdx3 = arith.addi %rdx2, %shuf3 overflow<nsw> : tensor<8xi32>
    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %rt = tt.gather %rdx3[%i0] {axis = 0 : i32} : (tensor<8xi32>, tensor<1xi32>) -> tensor<1xi32>
    %r = tt.unsplat %rt : tensor<1xi32>
    tt.return %r : i32
  }
}
