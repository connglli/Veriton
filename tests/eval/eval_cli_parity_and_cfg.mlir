// Verify concrete evaluator and CLI parity fixes:
// 1. Extra tokens inside (fp ...) and mid-list '...' / overflowing hex --arg literals
//    are rejected consistently by both veriton-eval and veriton-exec.
// 2. arith.cmpf fastmath<fast> evaluates without spurious EVAL_APPROX.
// 3. Acyclic CFGs with many blocks do not hit EVAL_BOUND_HIT even with --unroll=1.
// 4. tt.extern_elementwise mixes operand/result types so widths do not collide.
// 5. --concrete-precheck prints program_id/num_programs when used.
// 6. Empty module under --check-axis-info exits 0 in both veriton-tv and veriton-eval.
// 7. veriton-eval --eval prioritizes UB (exit 1) over later EVAL_APPROX (exit 2).
// RUN: bash -c 'set -o pipefail; ! %veriton-eval --eval --func=f32_id --arg=0="(fp #b0 #x7f #b00000000000000000000000 extra)" %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; ! %veriton-exec --func=f32_id --arg=0="(fp #b0 #x7f #b00000000000000000000000 extra)" %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; ! %veriton-eval --eval --func=vec_id --arg=0="[1, ..., 2]" %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; ! %veriton-exec --func=vec_id --arg=0="[1, ..., 2]" %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; ! %veriton-eval --eval --func=i32_id --arg=0=0x10000000000000000 %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; ! %veriton-exec --func=i32_id --arg=0=0x10000000000000000 %s 2>/dev/null'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --eval --func=cmpf_fast --arg=0=1.0 --arg=1=2.0 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Outcome: OK" && echo "$out" | grep -q "ret_0 = 0x1"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --eval --unroll=1 --func=long_acyclic_cfg --arg=0=5 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Outcome: OK"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --eval --func=extern_width_distinct --arg=0=7 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "ret_0 = 0x1"'
// RUN: bash -c 'set -o pipefail; out=$(printf "%%s\n" "module { tt.func @src() -> i32 { %%p = tt.get_program_id x : i32 tt.return %%p : i32 } tt.func @tgt() -> i32 { %%c = arith.constant 1 : i32 tt.return %%c : i32 } }" | %veriton-tv --concrete-precheck --smt-stats -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "program_id.x" && echo "$out" | grep -q "num_programs.x"'
// RUN: bash -c 'set -o pipefail; out=$(printf "%%s\n" "module {}" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "All checked AxisInfo facts are sound!"'
// RUN: bash -c 'set -o pipefail; out=$(printf "%%s\n" "module {}" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "AXISINFO_CONCRETE_OK"'
// RUN: bash -c 'set -o pipefail; out=$(printf "%%s\n" "module { tt.func @f1(%%x: i32) -> i32 { %%z = arith.constant 0 : i32 %%q = arith.divsi %%x, %%z : i32 tt.return %%q : i32 } tt.func @f2(%%x: f32) -> f32 { %%y = arith.addf %%x, %%x fastmath<fast> : f32 tt.return %%y : f32 } }" | %veriton-eval --eval -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Outcome: UB" && echo "$out" | grep -q "EVAL_APPROX"'

module {
  tt.func public @f32_id(%x: f32) -> f32 {
    tt.return %x : f32
  }

  tt.func public @i32_id(%x: i32) -> i32 {
    tt.return %x : i32
  }

  tt.func public @vec_id(%x: tensor<4xi32>) -> tensor<4xi32> {
    tt.return %x : tensor<4xi32>
  }

  tt.func public @cmpf_fast(%a: f32, %b: f32) -> i1 {
    %c = arith.cmpf olt, %a, %b fastmath<fast> : f32
    tt.return %c : i1
  }

  tt.func public @long_acyclic_cfg(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    cf.br ^b1(%x : i32)
  ^b1(%v1: i32): %n1 = arith.addi %v1, %c1 : i32 cf.br ^b2(%n1 : i32)
  ^b2(%v2: i32): %n2 = arith.addi %v2, %c1 : i32 cf.br ^b3(%n2 : i32)
  ^b3(%v3: i32): %n3 = arith.addi %v3, %c1 : i32 cf.br ^b4(%n3 : i32)
  ^b4(%v4: i32): %n4 = arith.addi %v4, %c1 : i32 cf.br ^b5(%n4 : i32)
  ^b5(%v5: i32): %n5 = arith.addi %v5, %c1 : i32 cf.br ^b6(%n5 : i32)
  ^b6(%v6: i32): %n6 = arith.addi %v6, %c1 : i32 cf.br ^b7(%n6 : i32)
  ^b7(%v7: i32): %n7 = arith.addi %v7, %c1 : i32 cf.br ^b8(%n7 : i32)
  ^b8(%v8: i32): %n8 = arith.addi %v8, %c1 : i32 cf.br ^b9(%n8 : i32)
  ^b9(%v9: i32): %n9 = arith.addi %v9, %c1 : i32 cf.br ^b10(%n9 : i32)
  ^b10(%v10: i32): %n10 = arith.addi %v10, %c1 : i32 cf.br ^b11(%n10 : i32)
  ^b11(%v11: i32): %n11 = arith.addi %v11, %c1 : i32 cf.br ^b12(%n11 : i32)
  ^b12(%v12: i32): %n12 = arith.addi %v12, %c1 : i32 cf.br ^b13(%n12 : i32)
  ^b13(%v13: i32): %n13 = arith.addi %v13, %c1 : i32 cf.br ^b14(%n13 : i32)
  ^b14(%v14: i32): %n14 = arith.addi %v14, %c1 : i32 cf.br ^b15(%n14 : i32)
  ^b15(%v15: i32): %n15 = arith.addi %v15, %c1 : i32 cf.br ^b16(%n15 : i32)
  ^b16(%v16: i32): %n16 = arith.addi %v16, %c1 : i32 cf.br ^b17(%n16 : i32)
  ^b17(%v17: i32): %n17 = arith.addi %v17, %c1 : i32 cf.br ^b18(%n17 : i32)
  ^b18(%v18: i32): %n18 = arith.addi %v18, %c1 : i32 cf.br ^b19(%n18 : i32)
  ^b19(%v19: i32): %n19 = arith.addi %v19, %c1 : i32 cf.br ^b20(%n19 : i32)
  ^b20(%v20: i32): %n20 = arith.addi %v20, %c1 : i32 cf.br ^b21(%n20 : i32)
  ^b21(%v21: i32): %n21 = arith.addi %v21, %c1 : i32 cf.br ^b22(%n21 : i32)
  ^b22(%v22: i32): %n22 = arith.addi %v22, %c1 : i32 cf.br ^b23(%n22 : i32)
  ^b23(%v23: i32): %n23 = arith.addi %v23, %c1 : i32 cf.br ^b24(%n23 : i32)
  ^b24(%v24: i32): %n24 = arith.addi %v24, %c1 : i32 cf.br ^b25(%n24 : i32)
  ^b25(%v25: i32): %n25 = arith.addi %v25, %c1 : i32 cf.br ^b26(%n25 : i32)
  ^b26(%v26: i32): %n26 = arith.addi %v26, %c1 : i32 cf.br ^b27(%n26 : i32)
  ^b27(%v27: i32): %n27 = arith.addi %v27, %c1 : i32 cf.br ^b28(%n27 : i32)
  ^b28(%v28: i32): %n28 = arith.addi %v28, %c1 : i32 cf.br ^b29(%n28 : i32)
  ^b29(%v29: i32): %n29 = arith.addi %v29, %c1 : i32 cf.br ^b30(%n29 : i32)
  ^b30(%v30: i32): %n30 = arith.addi %v30, %c1 : i32 cf.br ^b31(%n30 : i32)
  ^b31(%v31: i32): %n31 = arith.addi %v31, %c1 : i32 cf.br ^b32(%n31 : i32)
  ^b32(%v32: i32): %n32 = arith.addi %v32, %c1 : i32 cf.br ^b33(%n32 : i32)
  ^b33(%v33: i32): %n33 = arith.addi %v33, %c1 : i32 cf.br ^b34(%n33 : i32)
  ^b34(%v34: i32): %n34 = arith.addi %v34, %c1 : i32 cf.br ^b35(%n34 : i32)
  ^b35(%v35: i32): %n35 = arith.addi %v35, %c1 : i32 cf.br ^b36(%n35 : i32)
  ^b36(%v36: i32): %n36 = arith.addi %v36, %c1 : i32 cf.br ^b37(%n36 : i32)
  ^b37(%v37: i32): %n37 = arith.addi %v37, %c1 : i32 cf.br ^b38(%n37 : i32)
  ^b38(%v38: i32): %n38 = arith.addi %v38, %c1 : i32 cf.br ^b39(%n38 : i32)
  ^b39(%v39: i32): %n39 = arith.addi %v39, %c1 : i32 cf.br ^b40(%n39 : i32)
  ^b40(%v40: i32): tt.return %v40 : i32
  }

  tt.func public @extern_width_distinct(%x: i32) -> i1 {
    %x64 = arith.extui %x : i32 to i64
    %a = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "poly_op"} : (i32) -> i32
    %b = tt.extern_elementwise %x64 {libname = "", libpath = "", pure = true, symbol = "poly_op"} : (i64) -> i64
    %b32 = arith.trunci %b : i64 to i32
    %ne = arith.cmpi ne, %a, %b32 : i32
    tt.return %ne : i1
  }
}
