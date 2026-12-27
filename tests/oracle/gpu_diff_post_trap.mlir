// Verify triton-exec --diff reports GPU_DIFF (exit 1) when pre succeeds on GPU
// and post traps at runtime (e.g., tt.assert false -> CUDA_ERROR_ILLEGAL_INSTRUCTION).
// REQUIRES: triton-gpu
// RUN: bash -c 'sed "s/arith.constant true/arith.constant false/" %s > %t.post.mlir; out=$(%triton-exec --diff %s %t.post.mlir --arg=0=buf:i32:1 2>&1); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "GPU_DIFF: pre=OK != post=CUDA_ERROR_"'
module {
  tt.func public @trap_diff(%out: !tt.ptr<i32>) {
    %ok = arith.constant true
    tt.assert %ok, "trap" : i1
    %c1 = arith.constant 1 : i32
    tt.store %out, %c1 : !tt.ptr<i32>
    tt.return
  }
}
