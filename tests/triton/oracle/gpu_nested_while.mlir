// Upstream Triton executable test: python/test/unit/language/test_core.py (nested_while)
// Live GPU vs veriton-eval bit-exact cross-check on nested scf.while loops.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:[0.0] --arg=1=buf:i32:[8] %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_nested_while(%data: !tt.ptr<f32>, %counter: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c6 = arith.constant 6 : i32
    %f1 = arith.constant 1.0 : f32
    %init_cnt = tt.load %counter : !tt.ptr<i32>
    %init_acc = tt.load %data : !tt.ptr<f32>
    %res:2 = scf.while (%cnt = %init_cnt, %acc = %init_acc) : (i32, f32) -> (i32, f32) {
      %cond = arith.cmpi sgt, %cnt, %c0 : i32
      scf.condition(%cond) %cnt, %acc : i32, f32
    } do {
    ^bb0(%cnt: i32, %acc: f32):
      %inner:2 = scf.while (%j = %c0, %a = %acc) : (i32, f32) -> (i32, f32) {
        %jc = arith.cmpi slt, %j, %c6 : i32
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
    tt.store %data, %res#1 : !tt.ptr<f32>
    tt.return
  }
}
