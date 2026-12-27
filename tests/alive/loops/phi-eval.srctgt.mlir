// Ported from Alive2: alive-tv/loops/phi-eval.srctgt.ll
// TEST-ARGS: --unroll=1
module {
  tt.func public @src(%c: !tt.ptr<i16>) {
    %c0 = arith.constant 0 : i16
    %false = arith.constant false
    %ci64 = tt.ptr_to_int %c : !tt.ptr<i16> -> i64
    %ci = arith.trunci %ci64 : i64 to i16
    cf.br ^for_cond(%c0 : i16)
  ^for_cond(%v0: i16):
    cf.cond_br %false, ^for_cond1, ^for_end8
  ^for_cond1:
    cf.cond_br %false, ^for_cond(%c0 : i16), ^if_end
  ^if_end:
    cf.cond_br %false, ^for_cond(%ci : i16), ^for_cond1
  ^for_end8:
    tt.return
  }
  tt.func public @tgt(%c: !tt.ptr<i16>) {
    tt.return
  }
}
