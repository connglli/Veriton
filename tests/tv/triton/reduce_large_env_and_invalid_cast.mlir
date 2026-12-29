// Verifies DenseMap growth safety in tt.reduce/tt.scan/scf.for, clean rejection
// of incompatible builtin.unrealized_conversion_cast, and zero-sized tensor guards.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c 'out=$(%veriton-tv --passes=canonicalize --func=bad_cast %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported\|cannot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=bad_cast %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-tv --passes=canonicalize --func=zero_reduce %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported\|zero\|cannot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=zero_reduce %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
module {
  tt.func public @src(%x: tensor<4xi32>, %lb: i32, %ub: i32) -> (i32, tensor<4xi32>, i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %v00 = arith.addi %lb, %c1 : i32
    %v01 = arith.addi %v00, %c1 : i32
    %v02 = arith.addi %v01, %c1 : i32
    %v03 = arith.addi %v02, %c1 : i32
    %v04 = arith.addi %v03, %c1 : i32
    %v05 = arith.addi %v04, %c1 : i32
    %v06 = arith.addi %v05, %c1 : i32
    %v07 = arith.addi %v06, %c1 : i32
    %v08 = arith.addi %v07, %c1 : i32
    %v09 = arith.addi %v08, %c1 : i32
    %v10 = arith.addi %v09, %c1 : i32
    %v11 = arith.addi %v10, %c1 : i32
    %v12 = arith.addi %v11, %c1 : i32
    %v13 = arith.addi %v12, %c1 : i32
    %v14 = arith.addi %v13, %c1 : i32
    %v15 = arith.addi %v14, %c1 : i32
    %v16 = arith.addi %v15, %c1 : i32
    %v17 = arith.addi %v16, %c1 : i32
    %v18 = arith.addi %v17, %c1 : i32
    %v19 = arith.addi %v18, %c1 : i32
    %v20 = arith.addi %v19, %c1 : i32
    %v21 = arith.addi %v20, %c1 : i32
    %v22 = arith.addi %v21, %c1 : i32
    %v23 = arith.addi %v22, %c1 : i32
    %v24 = arith.addi %v23, %c1 : i32
    %v25 = arith.addi %v24, %c1 : i32
    %v26 = arith.addi %v25, %c1 : i32
    %v27 = arith.addi %v26, %c1 : i32
    %v28 = arith.addi %v27, %c1 : i32
    %v29 = arith.addi %v28, %c1 : i32
    %v30 = arith.addi %v29, %c1 : i32
    %v31 = arith.addi %v30, %c1 : i32
    %v32 = arith.addi %v31, %c1 : i32
    %v33 = arith.addi %v32, %c1 : i32
    %v34 = arith.addi %v33, %c1 : i32
    %v35 = arith.addi %v34, %c1 : i32
    %v36 = arith.addi %v35, %c1 : i32
    %v37 = arith.addi %v36, %c1 : i32
    %v38 = arith.addi %v37, %c1 : i32
    %v39 = arith.addi %v38, %c1 : i32
    %red = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s0 = arith.addi %a, %b : i32
      %s1 = arith.addi %s0, %c0 : i32
      %s2 = arith.addi %s1, %c0 : i32
      %s3 = arith.addi %s2, %c0 : i32
      %s4 = arith.addi %s3, %c0 : i32
      %s5 = arith.addi %s4, %c0 : i32
      %s6 = arith.addi %s5, %c0 : i32
      %s7 = arith.addi %s6, %c0 : i32
      %s8 = arith.addi %s7, %c0 : i32
      %s9 = arith.addi %s8, %c0 : i32
      tt.reduce.return %s9 : i32
    }) : (tensor<4xi32>) -> i32
    %scn = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s0 = arith.addi %a, %b : i32
      %s1 = arith.addi %s0, %c0 : i32
      %s2 = arith.addi %s1, %c0 : i32
      %s3 = arith.addi %s2, %c0 : i32
      %s4 = arith.addi %s3, %c0 : i32
      tt.scan.return %s4 : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %lim = arith.minui %ub, %c2 : i32
    %loop = scf.for %iv = %c0 to %lim step %c1 iter_args(%acc = %v39) -> (i32) : i32 {
      %t0 = arith.addi %acc, %iv : i32
      %t1 = arith.addi %t0, %c0 : i32
      %t2 = arith.addi %t1, %c0 : i32
      %t3 = arith.addi %t2, %c0 : i32
      %t4 = arith.addi %t3, %c0 : i32
      %t5 = arith.addi %t4, %c0 : i32
      %t6 = arith.addi %t5, %c0 : i32
      %t7 = arith.addi %t6, %c0 : i32
      scf.yield %t7 : i32
    }
    tt.return %red, %scn, %loop : i32, tensor<4xi32>, i32
  }

  tt.func public @tgt(%x: tensor<4xi32>, %lb: i32, %ub: i32) -> (i32, tensor<4xi32>, i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c40 = arith.constant 40 : i32
    %v39 = arith.addi %lb, %c40 : i32
    %red = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<4xi32>) -> i32
    %scn = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %lim = arith.minui %ub, %c2 : i32
    %loop = scf.for %iv = %c0 to %lim step %c1 iter_args(%acc = %v39) -> (i32) : i32 {
      %nxt = arith.addi %acc, %iv : i32
      scf.yield %nxt : i32
    }
    tt.return %red, %scn, %loop : i32, tensor<4xi32>, i32
  }

  tt.func public @bad_cast(%x: i32) -> !tt.tensordesc<4xf32> {
    %d = builtin.unrealized_conversion_cast %x : i32 to !tt.tensordesc<4xf32>
    tt.return %d : !tt.tensordesc<4xf32>
  }

  tt.func public @zero_reduce(%x: tensor<4x0xi32>) -> tensor<4xi32> {
    %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<4x0xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
