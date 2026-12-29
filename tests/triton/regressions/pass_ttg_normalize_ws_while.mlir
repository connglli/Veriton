// Upstream Triton compiler pass test: test/TritonGPU/normalize-ws-while-loops.mlir (chunks 2,3,4)
// Verifies --passes=tritongpu-normalize-ws-while-loops preserves semantics on transforming loops.
// PASSES: tritongpu-normalize-ws-while-loops
// TEST-ARGS: --unroll=4
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @normalize_computed_result(%initial: i32, %run: i1,
                                     %limit: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %loop = scf.while (%state = %initial, %active = %run) : (i32, i1) -> i32 {
      %result = arith.addi %state, %c1 : i32
      scf.condition(%active) %result : i32
    } do {
    ^bb0(%result: i32):
      %next_active = arith.cmpi slt, %result, %limit : i32
      scf.yield %result, %next_active : i32, i1
    } attributes {tt.warp_specialize}
    tt.return %loop : i32
  }

  tt.func @normalize_nested_computed_results(%initial: i32, %run: i1,
                                              %limit: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %outer = scf.while (%state = %initial, %active = %run) : (i32, i1) -> i32 {
      %result = arith.addi %state, %c1 : i32
      scf.condition(%active) %result : i32
    } do {
    ^bb0(%result: i32):
      %inner = scf.while (%inner_state = %result, %inner_active = %run) : (i32, i1) -> i32 {
        %inner_result = arith.addi %inner_state, %c1 : i32
        scf.condition(%inner_active) %inner_result : i32
      } do {
      ^bb0(%inner_result: i32):
        %inner_next_active = arith.cmpi slt, %inner_result, %limit : i32
        scf.yield %inner_result, %inner_next_active : i32, i1
      }
      %next_active = arith.cmpi slt, %inner, %limit : i32
      scf.yield %inner, %next_active : i32, i1
    } attributes {tt.warp_specialize}
    tt.return %outer : i32
  }

  tt.func @normalize_while(%initial: i32, %run: i1) {
    %false = arith.constant false
    %while = scf.while (%state = %initial, %active = %run) : (i32, i1) -> i1 {
      scf.condition(%active) %active : i1
    } do {
    ^bb0(%active: i1):
      %next = arith.xori %active, %false : i1
      scf.yield %initial, %next : i32, i1
    } attributes {tt.warp_specialize}
    %used = arith.extui %while : i1 to i32
    tt.return
  }
}
