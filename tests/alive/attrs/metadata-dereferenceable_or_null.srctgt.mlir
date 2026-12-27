// Ported from Alive2: alive-tv/attrs/metadata-dereferenceable_or_null.srctgt.ll
module {
  tt.func public @src(%pp: !tt.ptr<i64>) {
    %raw = tt.load %pp : !tt.ptr<i64>
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %raw, %c0 : i64
    scf.if %nn {
      %p = tt.int_to_ptr %raw : i64 -> !tt.ptr<i32>
      %_d = tt.load %p : !tt.ptr<i32>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%pp: !tt.ptr<i64>) {
    %raw = tt.load %pp : !tt.ptr<i64>
    %c0 = arith.constant 0 : i64
    %is_null = arith.cmpi eq, %raw, %c0 : i64
    scf.if %is_null {
      scf.yield
    } else {
      %p = tt.int_to_ptr %raw : i64 -> !tt.ptr<i32>
      %v = tt.load %p : !tt.ptr<i32>
      scf.yield
    }
    tt.return
  }
}
