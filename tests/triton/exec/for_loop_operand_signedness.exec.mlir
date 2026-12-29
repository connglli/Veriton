// Upstream Triton executable test: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// Verifies uint8/uint16/bool zero-extended loop bounds and steps across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0=200 --arg=1=205 --arg=2=128 --arg=3=1
// CHECK: Status: UB-free
// CHECK: ret_0 = #x00000005
// CHECK: ret_1 = #x000003f2
// CHECK: ret_2 = #x00000002
// CHECK: ret_3 = #x00000003
module {
  tt.func public @for_signedness(%lo_u8: i8, %hi_u8: i8, %step_u8: i8, %step_b: i1) -> (i32, i32, i32, i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c256 = arith.constant 256 : i32
    %lo = arith.extui %lo_u8 : i8 to i32
    %hi = arith.extui %hi_u8 : i8 to i32
    %r0:2 = scf.for %i = %lo to %hi step %c1 iter_args(%cnt = %c0, %tot = %c0) -> (i32, i32) : i32 {
      %nc = arith.addi %cnt, %c1 : i32
      %nt = arith.addi %tot, %i : i32
      scf.yield %nc, %nt : i32, i32
    }
    %st = arith.extui %step_u8 : i8 to i32
    %r1 = scf.for %i = %c0 to %c256 step %st iter_args(%cnt = %c0) -> (i32) : i32 {
      %nc = arith.addi %cnt, %c1 : i32
      scf.yield %nc : i32
    }
    %sb = arith.extui %step_b : i1 to i32
    %r2 = scf.for %i = %c0 to %c3 step %sb iter_args(%cnt = %c0) -> (i32) : i32 {
      %nc = arith.addi %cnt, %c1 : i32
      scf.yield %nc : i32
    }
    tt.return %r0#0, %r0#1, %r1, %r2 : i32, i32, i32, i32
  }
}
