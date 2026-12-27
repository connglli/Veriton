// Ported from Alive2: alive-tv/ptrcmp/ptr-cmp.tgt.ll
module {
  tt.func public @f(%a: !tt.ptr<i64>) -> i1 {
    %load = tt.load %a : !tt.ptr<i64>
    %c0 = arith.constant 0 : i64
    %cmp = arith.cmpi slt, %load, %c0 : i64
    tt.return %cmp : i1
  }
}
