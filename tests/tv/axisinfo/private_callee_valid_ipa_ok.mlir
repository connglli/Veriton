// Verify private callees with valid IPA facts propagated from callers are
// verified in-context (no false positive in veriton-tv or veriton-eval).
// RUN: %veriton-tv --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
// RUN: %veriton-eval --check-axis-info %s | grep -q "AXISINFO_CONCRETE_OK"
module {
  tt.func private @helper(%x: i32) -> i32 {
    %c16 = arith.constant 16 : i32
    %r = arith.addi %x, %c16 : i32
    tt.return %r : i32
  }
  tt.func public @caller() -> i32 {
    %c16 = arith.constant 16 : i32
    %r = tt.call @helper(%c16) : (i32) -> i32
    tt.return %r : i32
  }
}
