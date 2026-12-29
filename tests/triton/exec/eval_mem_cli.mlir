// Verify veriton-eval --mem, --program-id, and --num-programs CLI behavior and error handling.
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=0x0a00000014000000 --program-id=2,3 --num-programs=5,4 %s | grep -q "ret_0 = \[0xa, 0x14\]"
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=0x0a00000014000000 --program-id=2,3 --num-programs=5,4 %s | grep -q "ret_1 = 0x11"
// RUN: bash -c '%veriton-eval --eval --mem=bad %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --mem=0x10000=abc %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --mem=0x10000=zz %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --mem=-1=00 %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --mem=0xffffffffffffffff=0102 %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --program-id=5 --num-programs=4 %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --num-programs=0 %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --program-id=1,2,3,4 %s >/dev/null 2>&1; test $? -eq 2'
module {
  tt.func public @load_and_grid(%base: !tt.ptr<i32>) -> (tensor<2xi32>, i32) {
    %offs = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %offs : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %vals = tt.load %ptrs : tensor<2x!tt.ptr<i32>>
    %px = tt.get_program_id x : i32
    %py = tt.get_program_id y : i32
    %nx = tt.get_num_programs x : i32
    %row = arith.muli %py, %nx : i32
    %lin = arith.addi %row, %px : i32
    tt.return %vals, %lin : tensor<2xi32>, i32
  }
}
