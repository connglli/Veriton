function L(t){let e=[],n="",i=!1,l=null;for(let s=0;s<t.length;s++){let o=t[s];if(l==="'"){if(o==="'")l=null;else n+=o;continue}if(l==='"'){if(o==='"')l=null;else if(o==="\\"&&s+1<t.length){let c=t[s+1];if(c==='"'||c==="\\"||c==="$"||c==="`")n+=c,s++;else n+=o}else n+=o;continue}if(/\s/.test(o)){if(i)e.push(n),n="",i=!1;continue}if(i=!0,o==="'"||o==='"')l=o;else if(o==="\\"&&s+1<t.length)n+=t[++s];else n+=o}if(l!==null)return{tokens:[],error:`Unterminated ${l} quote in arguments.`};if(i)e.push(n);return{tokens:e}}var p=[{id:"tv-add-comm",label:"TV: Tensor add commutativity (Verified)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %x, %y : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %y, %x : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
`},{id:"tv-shift-bug",label:"TV: Signed vs unsigned shift (Refuted)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: i32, %s: i32) -> i32 {
    %r = arith.shrsi %x, %s : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %s: i32) -> i32 {
    %r = arith.shrui %x, %s : i32
    tt.return %r : i32
  }
}
`},{id:"tv-nsw-poison",label:"TV: Unsound nsw flag addition (Refuted)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y overflow<nsw> : i32
    tt.return %r : i32
  }
}
`},{id:"tv-passes-combine",label:"TV: Verify --passes=triton-combine",tool:"veriton-tv",args:"--passes=triton-combine --smt-stats",src:`module {
  tt.func @addptr_combine(%p: !tt.ptr<f32>, %a: i32, %b: i32) -> !tt.ptr<f32> {
    %p1 = tt.addptr %p, %a : !tt.ptr<f32>, i32
    %p2 = tt.addptr %p1, %b : !tt.ptr<f32>, i32
    tt.return %p2 : !tt.ptr<f32>
  }
}
`},{id:"tv-axis-info",label:"TV: AxisInfo soundness (--check-axis-info)",tool:"veriton-tv",args:"--check-axis-info",src:`module {
  tt.func @aligned_range(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4x!tt.ptr<f32>> {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %splat = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %splat, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %ptrs : tensor<4x!tt.ptr<f32>>
  }
}
`},{id:"tv-fp8-roundtrip",label:"TV: Bit-exact OCP FP8 E4M3FN cast (Verified)",tool:"veriton-tv",args:"",src:`module {
  tt.func @src(%x: f8E4M3FN) -> f8E4M3FN {
    %w = arith.extf %x : f8E4M3FN to f16
    %n = arith.truncf %w : f16 to f8E4M3FN
    tt.return %n : f8E4M3FN
  }

  tt.func @tgt(%x: f8E4M3FN) -> f8E4M3FN {
    tt.return %x : f8E4M3FN
  }
}
`},{id:"exec-div-ub",label:"Exec: Find divsi UB witness (--check-ub)",tool:"veriton-exec",args:"--check-ub",src:`module {
  tt.func @signed_div(%a: i32, %b: i32) -> i32 {
    %q = arith.divsi %a, %b : i32
    tt.return %q : i32
  }
}
`},{id:"eval-concrete",label:"Eval: Concrete evaluation (--eval --arg=...)",tool:"veriton-eval",args:"--eval --arg=0=42 --arg=1=7",src:`module {
  tt.func @compute(%a: i32, %b: i32) -> i32 {
    %sum = arith.addi %a, %b : i32
    %prod = arith.muli %sum, %b : i32
    tt.return %prod : i32
  }
}
`}];var F={"&":"&amp;","<":"&lt;",">":"&gt;"};function b(t){return t.replace(/[&<>]/g,(e)=>F[e]??e)}var D=new Set(["module","attributes","loc","dense","sparse","true","false","to","step","iter_args","else","private","public","nested","fastmath","overflow","none","nsw","nuw","exact"]),V=/^(?:index|bf16|f16|f32|f64|f8E4M3FN|f8E5M2|f8E4M3FNUZ|f8E5M2FNUZ|i\d+|si\d+|ui\d+|tensor|memref|vector)$/,P=/(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|(@[A-Za-z_$.-][A-Za-z0-9_$.-]*)|(%[A-Za-z0-9_$.#-]+)|(\^[A-Za-z0-9_$.-]+)|(![A-Za-z_][A-Za-z0-9_$.]*)|(\#[A-Za-z_][A-Za-z0-9_$.]*)|(\b[a-z][a-z0-9_]*\.[a-zA-Z0-9_.]+)|(\b0[xX][0-9a-fA-F]+\b|\b-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;function N(t){let e="",n=0;for(let i of t.matchAll(P)){let l=i.index??0;if(l>n)e+=b(t.slice(n,l));let s=i[0],o=b(s);if(i[1])e+=`<span class="tok-comment">${o}</span>`;else if(i[2])e+=`<span class="tok-string">${o}</span>`;else if(i[3])e+=`<span class="tok-symbol">${o}</span>`;else if(i[4])e+=`<span class="tok-ssa">${o}</span>`;else if(i[5])e+=`<span class="tok-block">${o}</span>`;else if(i[6])e+=`<span class="tok-type">${o}</span>`;else if(i[7])e+=`<span class="tok-attr">${o}</span>`;else if(i[8])e+=`<span class="tok-op">${o}</span>`;else if(i[9])e+=`<span class="tok-number">${o}</span>`;else if(i[10])if(V.test(s))e+=`<span class="tok-type">${o}</span>`;else if(D.has(s))e+=`<span class="tok-kw">${o}</span>`;else e+=o;else e+=o;n=l+s.length}if(n<t.length)e+=b(t.slice(n));if(t.endsWith(`
`))e+=" ";return e}var k="veriton.web.split",U=`// Ready.
//
// Write or paste Triton MLIR on the left, choose a tool and arguments above,
// and press Run (or Ctrl/Cmd + Enter).
//
// Runs locally in your browser via WebAssembly.`;function a(t){let e=document.getElementById(t);if(!e)throw Error(`Missing element #${t}`);return e}var r={wasmBadge:a("wasm-badge"),workspace:a("workspace"),splitter:a("splitter"),examples:a("examples"),lines:a("lines"),highlight:a("highlight"),editor:a("ir"),editorHint:a("editor-hint"),editorMetrics:a("editor-metrics"),toolSelect:a("tool"),argsInput:a("args"),timeoutSelect:a("timeout"),runBtn:a("run"),stopBtn:a("stop"),statusBar:a("status"),verdictBadge:a("verdict"),cmdPreview:a("cmd-preview"),elapsed:a("elapsed"),output:a("output")},K=0,w=null,E=!1,u=null,m=null,v=null;function I(){return r.toolSelect.value}function R(){let t=r.editor.value;r.highlight.innerHTML=N(t);let e=Math.max(1,t.split(`
`).length),n=[];for(let i=1;i<=e;i++)n.push(String(i));r.lines.textContent=n.join(`
`),h(),O()}function h(){let t=r.editor.value,e=r.editor.selectionStart??0,n=t.slice(0,e),i=n.split(`
`).length,l=e-n.lastIndexOf(`
`),s=t.length===0?0:t.split(`
`).length;r.editorMetrics.textContent=`Ln ${i}, Col ${l} · ${s} lines`}function O(){r.highlight.scrollTop=r.editor.scrollTop,r.highlight.scrollLeft=r.editor.scrollLeft,r.lines.scrollTop=r.editor.scrollTop}function A(){let t=I();if(t==="veriton-tv")r.editorHint.textContent="Define @src/@tgt, or enter a single function (runs Triton's default TTIR pipeline without --passes).";else if(t==="veriton-exec")r.editorHint.textContent="Symbolically execute Triton MLIR with Z3 (use --arg=<idx>=<val> to pin inputs).";else r.editorHint.textContent="Zero-Z3 evaluator: check @src/@tgt, optimize a single program, or pass --eval with --arg=<idx>=<val>."}function W(t){return t.some((e)=>e==="-h"||e==="--help"||e==="-help"||e==="--version"||e==="--list-ops")}function B(t){let e=I(),n=L(t);if(n.error)return{tool:e,tokens:[],argv:[],display:"",files:{},error:n.error};let i=n.tokens,l={},s=[];if(!W(i))l["/work/input.mlir"]=r.editor.value,s.push("/work/input.mlir");let o=[e,...i,...s],c=[e,...i,...s.map(($)=>$.replace("/work/",""))].join(" ");return{tool:e,tokens:i,argv:o,display:c,files:l}}function M(){let t=B(r.argsInput.value);r.cmdPreview.textContent=t.error?t.error:t.display}function d(t,e,n){if(r.statusBar.dataset.kind=t,r.verdictBadge.textContent=e,n!==void 0)r.elapsed.textContent=n}function f(t,e){r.wasmBadge.dataset.state=t,r.wasmBadge.textContent=e}function S(t){return t<1000?`${Math.round(t)} ms`:`${(t/1000).toFixed(2)} s`}function g(t,e){let n=[];if(t)n.push(t);if(e){if(n.length>0)n.push("","--- stderr ---");n.push(e)}let i=n.join(`
`)||"(no output)",l=(s)=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");r.output.innerHTML=i.split(`
`).map((s)=>{let o=l(s);if(s.includes("Transformation seems to be correct!")||s.includes("All checked AxisInfo facts are sound!")||s.includes("EVAL_OK")||s.includes("AXISINFO_CONCRETE_OK")||s.startsWith("Status: UB-free"))return`<span class="out-pass">${o}</span>`;if(s.includes("Transformation doesn't verify!")||s.startsWith("ERROR:")||s.startsWith("VERITON_ERROR:")||s.startsWith("EVAL_ERROR:")||s.startsWith("CONFIRMED_")||s.startsWith("Status: Always UB"))return`<span class="out-fail">${o}</span>`;if(s.startsWith("UNKNOWN:")||s.startsWith("Status: UB reachable")||s.startsWith("Return poison: reachable"))return`<span class="out-warn">${o}</span>`;if(s.startsWith("----------------------------------------")||s.startsWith("; === SMT query:")||s==="--- stderr ---")return`<span class="out-dim">${o}</span>`;return o}).join(`
`)}function _(t,e,n){if(W(e))return n.exit===0?["ok","OK"]:["error",`EXIT ${n.exit}`];if(t==="veriton-tv"){if(n.exit===0)return["verified","VERIFIED"];if(n.exit===1)return["refuted","REFUTED"];if(n.stdout.includes("UNKNOWN:"))return["unknown","UNKNOWN"];return["error","ERROR"]}if(t==="veriton-exec"){if(n.exit===0)return["ok","DONE"];if(n.exit===1)return["refuted","UB / POISON"];if(n.stdout.includes("UNKNOWN:"))return["unknown","UNKNOWN"];return["error","ERROR"]}if(n.exit===0)return["verified","OK"];if(n.exit===1)return["refuted","MISMATCH"];if(n.exit===3)return["unknown","UB"];return["error","ERROR"]}function G(){if(m!==null)window.clearTimeout(m),m=null;if(v!==null)window.clearInterval(v),v=null}function C(){if(!u)return;u.terminate(),u=null,E=!1,f("idle","WASM Idle")}function T(){G(),w=null,r.runBtn.disabled=!1,r.stopBtn.disabled=!0}function X(){if(u)return u;return u=new Worker(new URL("./veriton.worker.6f675980020758ed.js",window.location.href),{type:"module"}),u.addEventListener("message",(t)=>{let e=t.data;if(!e)return;if(e.type==="status"){if(e.phase==="loading")f("loading","Downloading WASM…"),d("running","LOADING","Fetching veriton.wasm…");else if(e.phase==="compiling"){let i=((e.downloadBytes??0)/1048576).toFixed(1);f("loading",`Compiling (${i} MB)…`),d("running","COMPILING",`Decompressing ${i} MB…`)}else if(e.phase==="ready"){E=!0;let i=((e.downloadBytes??0)/1048576).toFixed(1);f("ready",`WASM Ready (${i} MB gz)`)}else if(e.phase==="running")d("running","RUNNING");return}let n=w;if(!n||e.id!==n.id)return;if(T(),e.type==="error"){f("error","WASM Error"),d("error","ERROR",S(performance.now()-n.startedAt)),g("",e.message);return}if(e.type==="result"){let i=e,[l,s]=_(n.tool,n.tokens,i);d(l,s,`${S(i.runMs)} · exit ${i.exit}`),g(i.stdout,i.stderr)}}),u.addEventListener("error",(t)=>{T(),f("error","Worker Crashed"),d("error","ERROR","Worker error"),g("",t.message||"Unexpected Web Worker failure."),C()}),u}function x(t){if(!w)return;if(T(),C(),t)d("stopped","STOPPED",t),g("",`Execution terminated: ${t}`)}function y(){x();let t=B(r.argsInput.value);if(t.error){d("error","ARGS ERROR","Invalid quotes"),g("",t.error);return}let e={id:++K,tool:t.tool,tokens:t.tokens,startedAt:performance.now()};w=e,r.runBtn.disabled=!0,r.stopBtn.disabled=!1,r.cmdPreview.textContent=t.display,d("running",E?"RUNNING":"LOADING","0.0 s"),r.output.textContent=E?"Running inside WebAssembly worker…":"Downloading and compiling veriton.wasm (cached for subsequent runs)…",v=window.setInterval(()=>{let i=(performance.now()-e.startedAt)/1000;r.elapsed.textContent=`${i.toFixed(1)} s`},100);let n=Number(r.timeoutSelect.value);if(n>0)m=window.setTimeout(()=>{x(`Wall timeout (${n}s)`)},n*1000);X().postMessage({type:"run",id:e.id,args:t.argv,files:t.files})}function H(t){let e=p.find((n)=>n.id===t);if(!e)return;x(),r.toolSelect.value=e.tool,r.editor.value=e.src,r.argsInput.value=e.args,R(),A(),M(),d("ready","READY","Ctrl/⌘ + Enter"),r.output.textContent=U}function j(){try{let i=Number(localStorage.getItem(k));if(i>=25&&i<=75)r.workspace.style.setProperty("--left",`${i}%`)}catch{}let t=!1,e=(i)=>{let l=Math.min(75,Math.max(25,Math.round(i*10)/10));r.workspace.style.setProperty("--left",`${l}%`),r.splitter.setAttribute("aria-valuenow",String(Math.round(l)));try{localStorage.setItem(k,String(l))}catch{}};r.splitter.addEventListener("pointerdown",(i)=>{t=!0,r.splitter.setPointerCapture(i.pointerId),document.body.classList.add("resizing")}),r.splitter.addEventListener("pointermove",(i)=>{if(!t)return;let l=r.workspace.getBoundingClientRect();if(l.width>0)e((i.clientX-l.left)/l.width*100)});let n=()=>{if(!t)return;t=!1,document.body.classList.remove("resizing")};r.splitter.addEventListener("pointerup",n),r.splitter.addEventListener("pointercancel",n),r.splitter.addEventListener("keydown",(i)=>{let l=Number(r.splitter.getAttribute("aria-valuenow")||"50");if(i.key==="ArrowLeft")i.preventDefault(),e(l-3);else if(i.key==="ArrowRight")i.preventDefault(),e(l+3)})}function z(){for(let t of p){let e=document.createElement("option");e.value=t.id,e.textContent=t.label,r.examples.appendChild(e)}r.examples.addEventListener("change",()=>{if(r.examples.value)H(r.examples.value)}),r.toolSelect.addEventListener("change",()=>{r.examples.value="",A(),M()}),r.editor.addEventListener("input",()=>{r.examples.value="",R()}),r.editor.addEventListener("scroll",O),r.editor.addEventListener("keyup",h),r.editor.addEventListener("click",h),r.editor.addEventListener("keydown",(t)=>{if(t.key==="Tab"){t.preventDefault();let e=r.editor.selectionStart,n=r.editor.selectionEnd,i=r.editor.value;r.editor.value=`${i.slice(0,e)}  ${i.slice(n)}`,r.editor.selectionStart=r.editor.selectionEnd=e+2,r.examples.value="",R()}}),r.argsInput.addEventListener("input",M),r.argsInput.addEventListener("keydown",(t)=>{if(t.key==="Enter"&&!t.ctrlKey&&!t.metaKey)t.preventDefault(),y()}),window.addEventListener("keydown",(t)=>{if((t.ctrlKey||t.metaKey)&&t.key==="Enter")t.preventDefault(),y()}),r.runBtn.addEventListener("click",y),r.stopBtn.addEventListener("click",()=>x("Stopped by user"))}j();z();r.examples.value=p[0].id;H(p[0].id);
