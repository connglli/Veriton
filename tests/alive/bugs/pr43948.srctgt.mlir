// Ported from Alive2: alive-tv/bugs/pr43948.srctgt.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%arr: !tt.ptr<i32>, %var: !tt.ptr<i32>) -> i32 {
    %o1 = arith.constant 1 : i64
    %o2 = arith.constant 2 : i64
    %o3 = arith.constant 3 : i64
    %o4 = arith.constant 4 : i64
    %o5 = arith.constant 5 : i64
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %t0 = tt.load %arr : !tt.ptr<i32>
    %p1 = tt.addptr %arr, %o1 : !tt.ptr<i32>, i64
    %t1 = tt.load %p1 : !tt.ptr<i32>
    %p2 = tt.addptr %arr, %o2 : !tt.ptr<i32>, i64
    %t2 = tt.load %p2 : !tt.ptr<i32>
    %p3 = tt.addptr %arr, %o3 : !tt.ptr<i32>, i64
    %t3 = tt.load %p3 : !tt.ptr<i32>
    %p4 = tt.addptr %arr, %o4 : !tt.ptr<i32>, i64
    %t4 = tt.load %p4 : !tt.ptr<i32>
    %p5 = tt.addptr %arr, %o5 : !tt.ptr<i32>, i64
    %t5 = tt.load %p5 : !tt.ptr<i32>
    %c01 = arith.cmpi sgt, %t0, %t1 : i32
    %s5 = arith.select %c01, %t0, %t1 : i32
    %c012 = arith.cmpi sgt, %s5, %t2 : i32
    %t8 = arith.select %c012, %s5, %t2 : i32
    %c0123 = arith.cmpi sgt, %t8, %t3 : i32
    %t11 = arith.select %c0123, %t8, %t3 : i32
    %extra = arith.cmpi sgt, %t11, %t4 : i32
    %t14 = arith.select %extra, %t11, %t4 : i32
    %c012345 = arith.cmpi sgt, %t14, %t5 : i32
    %t17 = arith.select %c012345, %t14, %t5 : i32
    %three_or_four = arith.select %extra, %c3, %c4 : i32
    tt.store %var, %three_or_four : !tt.ptr<i32>
    tt.return %t17 : i32
  }
  tt.func public @tgt(%arr: !tt.ptr<i32>, %var: !tt.ptr<i32>) -> i32 {
    %o4 = arith.constant 4 : i64
    %o5 = arith.constant 5 : i64
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %rng = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %base = tt.splat %arr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %base, %rng : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v1 = tt.load %ptrs : tensor<4x!tt.ptr<i32>>
    %p4 = tt.addptr %arr, %o4 : !tt.ptr<i32>, i64
    %t4 = tt.load %p4 : !tt.ptr<i32>
    %p5 = tt.addptr %arr, %o5 : !tt.ptr<i32>, i64
    %t5 = tt.load %p5 : !tt.ptr<i32>
    %idx1 = arith.constant dense<[2, 3, 0, 1]> : tensor<4xi32>
    %shuf1 = tt.gather %v1[%idx1] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    %cmp1 = arith.cmpi sgt, %v1, %shuf1 : tensor<4xi32>
    %sel1 = arith.select %cmp1, %v1, %shuf1 : tensor<4xi1>, tensor<4xi32>
    %idx2 = arith.constant dense<[1, 0, 0, 0]> : tensor<4xi32>
    %shuf2 = tt.gather %sel1[%idx2] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    %cmp2 = arith.cmpi sgt, %sel1, %shuf2 : tensor<4xi32>
    %sel2 = arith.select %cmp2, %sel1, %shuf2 : tensor<4xi1>, tensor<4xi32>
    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %v2t = tt.gather %sel2[%i0] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %v2 = tt.unsplat %v2t : tensor<1xi32>
    %v3 = arith.cmpi sgt, %v2, %t4 : i32
    %v4 = arith.select %v3, %v2, %t4 : i32
    %c012345 = arith.cmpi sgt, %v4, %t5 : i32
    %t17 = arith.select %c012345, %v4, %t5 : i32
    %poison_cond = ub.poison : i1
    %three_or_four = arith.select %poison_cond, %c3, %c4 : i32
    tt.store %var, %three_or_four : !tt.ptr<i32>
    tt.return %t17 : i32
  }
}
