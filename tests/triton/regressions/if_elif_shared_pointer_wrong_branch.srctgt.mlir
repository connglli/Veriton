// Upstream Triton regression: python/test/unit/language/test_core.py (test_if_elif_shared_pointer_body)
// Mis-propagating the selected pointer in an if/elif chain loads from the wrong input buffer.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p0: !tt.ptr<i32>, %p1: !tt.ptr<i32>, %p2: !tt.ptr<i32>, %sel: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %is0 = arith.cmpi eq, %sel, %c0 : i32
    %p = scf.if %is0 -> (!tt.ptr<i32>) {
      scf.yield %p0 : !tt.ptr<i32>
    } else {
      %is1 = arith.cmpi eq, %sel, %c1 : i32
      %q = scf.if %is1 -> (!tt.ptr<i32>) {
        scf.yield %p1 : !tt.ptr<i32>
      } else {
        scf.yield %p2 : !tt.ptr<i32>
      }
      scf.yield %q : !tt.ptr<i32>
    }
    %v = tt.load %p : !tt.ptr<i32>
    tt.return %v : i32
  }

  tt.func public @tgt(%p0: !tt.ptr<i32>, %p1: !tt.ptr<i32>, %p2: !tt.ptr<i32>, %sel: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %is0 = arith.cmpi eq, %sel, %c0 : i32
    %p = scf.if %is0 -> (!tt.ptr<i32>) {
      scf.yield %p0 : !tt.ptr<i32>
    } else {
      %is1 = arith.cmpi eq, %sel, %c1 : i32
      %q = scf.if %is1 -> (!tt.ptr<i32>) {
        scf.yield %p2 : !tt.ptr<i32>
      } else {
        scf.yield %p2 : !tt.ptr<i32>
      }
      scf.yield %q : !tt.ptr<i32>
    }
    %v = tt.load %p : !tt.ptr<i32>
    tt.return %v : i32
  }
}
