// Verify AxisInfo checking records and checks values inside scf.if and scf.for
// in both veriton-tv --check-axis-info and veriton-eval --check-axis-info.
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo claimed"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --arg=1=1 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO"'
module {
  tt.func public @f(%p: !tt.ptr<i32>, %cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.if %cond -> (i32) {
      %bad = tt.load %p {tt.divisibility = 16 : i32} : !tt.ptr<i32>
      %s = arith.addi %bad, %c1 : i32
      scf.yield %s : i32
    } else {
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }
}
