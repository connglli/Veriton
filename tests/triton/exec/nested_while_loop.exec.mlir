// Upstream Triton executable test: python/test/unit/language/test_core.py (nested_while)
// Outer scf.while decrements counter by 2 from 8 (4 outer trips), inner scf.while adds 1
// for 10 trips -> total 40, verified across veriton-exec and automatic veriton-eval cross-check.
// TEST-ARGS: --unroll=12 --arg=0=8
// CHECK: Status: UB-free
// CHECK: ret_0 = (fp #b0 #x84 #b01000000000000000000000)
module {
  tt.func public @nested_while(%init_cnt: i32) -> f32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c10 = arith.constant 10 : i32
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %res:2 = scf.while (%cnt = %init_cnt, %acc = %f0) : (i32, f32) -> (i32, f32) {
      %cond = arith.cmpi sgt, %cnt, %c0 : i32
      scf.condition(%cond) %cnt, %acc : i32, f32
    } do {
    ^bb0(%cnt: i32, %acc: f32):
      %inner:2 = scf.while (%j = %c0, %a = %acc) : (i32, f32) -> (i32, f32) {
        %jc = arith.cmpi slt, %j, %c10 : i32
        scf.condition(%jc) %j, %a : i32, f32
      } do {
      ^bb0(%j: i32, %a: f32):
        %na = arith.addf %a, %f1 : f32
        %nj = arith.addi %j, %c1 : i32
        scf.yield %nj, %na : i32, f32
      }
      %ncnt = arith.subi %cnt, %c2 : i32
      scf.yield %ncnt, %inner#1 : i32, f32
    }
    tt.return %res#1 : f32
  }
}
