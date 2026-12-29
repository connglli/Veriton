// Upstream Triton executable test: nsw/nuw/exact poison reachability and witness replay
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @poison_flags(%x: i32, %y: i32) -> (i32, i32, i32) {
    %c2 = arith.constant 2 : i32
    %a = arith.addi %x, %y overflow<nsw> : i32
    %b = arith.divsi %x, %c2 exact : i32
    %c = arith.shli %y, %c2 overflow<nuw> : i32
    tt.return %a, %b, %c : i32, i32, i32
  }
}
