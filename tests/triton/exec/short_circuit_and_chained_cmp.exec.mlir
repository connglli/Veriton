// Upstream Triton executable test: python/test/unit/language/test_core.py
// (test_chained_comparison & test_short_circuiting).
// Short-circuiting (d != 0) && (x / d > 2) avoids div-by-zero UB across veriton-exec + veriton-eval.
// CHECK: Status: UB-free
module {
  tt.func public @short_circuit_div(%x: i32, %d: i32) -> i1 {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c_min = arith.constant -2147483648 : i32
    %c_m1 = arith.constant -1 : i32
    %f = arith.constant false
    %nz = arith.cmpi ne, %d, %c0 : i32
    %is_min = arith.cmpi eq, %x, %c_min : i32
    %is_m1 = arith.cmpi eq, %d, %c_m1 : i32
    %ov = arith.andi %is_min, %is_m1 : i1
    %c1 = arith.constant true
    %not_ov = arith.xori %ov, %c1 : i1
    %safe = arith.andi %nz, %not_ov : i1
    %res = scf.if %safe -> (i1) {
      %q = arith.divsi %x, %d : i32
      %gt = arith.cmpi sgt, %q, %c2 : i32
      scf.yield %gt : i1
    } else {
      scf.yield %f : i1
    }
    tt.return %res : i1
  }
}
