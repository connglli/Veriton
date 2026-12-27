// RUN: not %veriton-eval --arg=0=#x1000 --arg=1=7 %s | grep -q "CONFIRMED_MEM"
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) {
    %c1 = arith.constant 1 : i32
    %w = arith.addi %v, %c1 : i32
    tt.store %p, %w : !tt.ptr<i32>
    tt.return
  }
}
