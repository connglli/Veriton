// Ported from Alive2: alive-tv/attrs/null_is_valid3.srctgt.ll
module {
  tt.func public @src(%desc: !tt.ptr<i64>) -> !tt.ptr<i64> {
    %id = tt.ptr_to_int %desc : !tt.ptr<i64> -> i64
    %c0 = arith.constant 0 : i64
    %tobool = arith.cmpi eq, %id, %c0 : i64
    scf.if %tobool {
      scf.yield
    } else {
      %pi = tt.load %desc : !tt.ptr<i64>
      %p = tt.int_to_ptr %pi : i64 -> !tt.ptr<i64>
      %v = tt.load %p : !tt.ptr<i64>
      scf.yield
    }
    %node2 = tt.addptr %desc, %c0 : !tt.ptr<i64>, i64
    %li = tt.load %node2 : !tt.ptr<i64>
    %l = tt.int_to_ptr %li : i64 -> !tt.ptr<i64>
    tt.return %l : !tt.ptr<i64>
  }
  tt.func public @tgt(%desc: !tt.ptr<i64>) -> !tt.ptr<i64> {
    %id = tt.ptr_to_int %desc : !tt.ptr<i64> -> i64
    %c0 = arith.constant 0 : i64
    %tobool = arith.cmpi eq, %id, %c0 : i64
    %phi = scf.if %tobool -> (!tt.ptr<i64>) {
      %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i64>
      %prei = tt.load %null : !tt.ptr<i64>
      %pre = tt.int_to_ptr %prei : i64 -> !tt.ptr<i64>
      scf.yield %pre : !tt.ptr<i64>
    } else {
      %pi = tt.load %desc : !tt.ptr<i64>
      %p = tt.int_to_ptr %pi : i64 -> !tt.ptr<i64>
      scf.yield %p : !tt.ptr<i64>
    }
    tt.return %phi : !tt.ptr<i64>
  }
}
