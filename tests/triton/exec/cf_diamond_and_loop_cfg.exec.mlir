// Upstream Triton executable test: unstructured CFG (cf.br / cf.cond_br) loop and diamond
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0=4 --arg=1=1
// CHECK: Status: UB-free
// CHECK: ret_0 = #x00000014
module {
  tt.func public @cfg_loop(%n: i32, %flag: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    cf.br ^header(%c0, %c0 : i32, i32)
  ^header(%i: i32, %acc: i32):
    %cond = arith.cmpi slt, %i, %n : i32
    cf.cond_br %cond, ^body, ^exit
  ^body:
    %ni = arith.addi %i, %c1 : i32
    %na = arith.addi %acc, %ni : i32
    cf.br ^header(%ni, %na : i32, i32)
  ^exit:
    cf.cond_br %flag, ^dbl, ^done(%acc : i32)
  ^dbl:
    %d = arith.muli %acc, %c2 : i32
    cf.br ^done(%d : i32)
  ^done(%res: i32):
    tt.return %res : i32
  }
}
