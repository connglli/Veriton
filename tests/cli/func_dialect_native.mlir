// Verify all three native CLI tools register the MLIR func dialect and handle
// func.func / func.call / func.return end-to-end.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Transformation seems to be correct!"'
// RUN: bash -c 'out=$(%veriton-tv --passes=inline --func=src %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Transformation seems to be correct!"'
// RUN: bash -c 'out=$(%veriton-exec --check-ub --check-poison --func=src --arg=0=7 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free" && echo "$out" | grep -q "Return poison: unreachable"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=src --arg=0=7 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Outcome: OK" && echo "$out" | grep -q "Return poison: no"'
module {
  func.func private @add1(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    func.return %r : i32
  }

  func.func @src(%x: i32) -> i32 {
    %a = func.call @add1(%x) : (i32) -> i32
    %b = func.call @add1(%a) : (i32) -> i32
    func.return %b : i32
  }

  func.func @tgt(%x: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %r = arith.addi %x, %c2 : i32
    func.return %r : i32
  }
}
