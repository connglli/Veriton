// Ported from Alive2: alive-tv/loops/simple-phi-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.br ^for_cond(%c0, %c0 : i32, i32)
  ^for_cond(%i: i32, %r: i32):
    %cmp = arith.cmpi slt, %i, %c2 : i32
    cf.cond_br %cmp, ^for_body, ^for_end(%r : i32)
  ^for_body:
    %inc = arith.addi %r, %c2 : i32
    %inc1 = arith.addi %i, %c1 : i32
    cf.br ^for_cond(%inc1, %inc : i32, i32)
  ^for_end(%v0: i32):
    tt.return %v0 : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 2 : i32
    tt.return %c : i32
  }
}
