/**
 * Ordinal Grounding Mini-Challenge — Powered by 100% Clean Unboxed Raw Frames + Crisp Vector SVG Overlays
 */
(function () {
  function svgBox(rect, attrs) {
    if (!rect) return "";
    const [x, y, w, h] = rect;
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="0.5" ${attrs} />`;
  }

  window.initOrdinalQuiz = async function (rootId) {
    const root = document.getElementById(rootId);
    if (!root) return;

    let items = [];
    try {
      const res = await fetch("data/ordinal_quiz.json");
      items = await res.json();
    } catch (e) {
      root.innerHTML = `<p style="color:var(--neg)">Failed to load ordinal_quiz.json</p>`;
      return;
    }

    const state = { idx: 0, answers: {} };

    if (window.preloadSOIImages) {
      window.preloadSOIImages(items.map((it) => it.img).filter(Boolean));
    }

    function render() {
      const isZh = (window.getSOILang ? window.getSOILang() : "en") === "zh";
      const item = items[state.idx];
      const ans = state.answers[state.idx];
      const answeredCount = Object.keys(state.answers).length;
      const correctCount = Object.values(state.answers).filter((a) => a.isCorrect).length;
      const gtOpt = item.options.find((o) => o.is_gt);
      const mllmOpt = item.options.find((o) => !o.is_gt);

      const revealSVG = ans
        ? `
          <svg class="vector-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            ${svgBox(item.boxes.gt, `fill="none" stroke="#22c55e" stroke-width="2.0" vector-effect="non-scaling-stroke"`)}
            ${svgBox(item.boxes.human, `fill="none" stroke="#38bdf8" stroke-width="1.6" vector-effect="non-scaling-stroke"`)}
            ${svgBox(item.boxes.qwen3_32b, `fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5 3" vector-effect="non-scaling-stroke"`)}
            ${svgBox(item.boxes.qwen36_flash, `fill="none" stroke="#ec4899" stroke-width="1.8" stroke-dasharray="2 2" vector-effect="non-scaling-stroke"`)}
          </svg>`
        : "";

      root.innerHTML = `
        <div class="quiz-topbar">
          <div class="quiz-dots">
            ${items
              .map((_, i) => {
                const a = state.answers[i];
                const cls = i === state.idx ? "current" : a ? (a.isCorrect ? "correct" : "wrong") : "";
                return `<button type="button" class="quiz-dot ${cls}" data-qidx="${i}">${i + 1}</button>`;
              })
              .join("")}
          </div>

          <div class="quiz-score-pill">
            ${
              isZh
                ? `你的战绩：<span style="color:var(--pos)">${correctCount}/${answeredCount || items.length}</span> · 两款顶级 MLLM：<span style="color:var(--lvl-l4)">0/${items.length}</span>`
                : `Your Score: <span style="color:var(--pos)">${correctCount}/${answeredCount || items.length}</span> · Top MLLMs: <span style="color:var(--lvl-l4)">0/${items.length}</span>`
            }
          </div>
        </div>

        <div class="quiz-grid">
          <div>
            <div class="quiz-canvas-wrap">
              <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(item.img) : item.img}" data-orig-src="${item.img}" alt="${item.seq}" />
              <span class="raw-seq-badge">${item.seq}</span>
              ${revealSVG}
              ${
                !ans
                  ? item.options
                      .map(
                        (opt) => `
                <button type="button" class="quiz-hotspot" data-pick="${opt.key}"
                  style="left:${opt.rect[0]}%;top:${opt.rect[1]}%;width:${opt.rect[2]}%;height:${opt.rect[3]}%;"
                  aria-label="Select Candidate ${opt.key}">
                  <span class="hotspot-badge">${opt.key}</span>
                </button>`
                      )
                      .join("")
                  : ""
              }
            </div>
            <div class="legend-strip" style="margin-top:10px;">
              ${
                ans
                  ? `
                <span class="legend-item"><span class="legend-swatch" style="background:#22c55e;"></span>${isZh ? "真值 GT" : "GT"}</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#38bdf8;"></span>${isZh ? "人类盲标" : "Human"}</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#f59e0b;"></span>Qwen3-VL-32B</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#ec4899;"></span>Qwen3.6-Flash</span>`
                  : `<span>${isZh ? "高清无框原图 · 点击细白框 [A] / [B] 或右侧按钮作答。" : "Unboxed original HD frame · Click thin white frame [A] / [B] or pick on the right."}</span>`
              }
            </div>
          </div>

          <div class="quiz-right">
            <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:0.75rem;color:var(--ink-muted);">
              <span>${isZh ? `第 ${state.idx + 1} / ${items.length} 题` : `Case ${state.idx + 1} / ${items.length}`} · ${item.seq}</span>
              <span>${item.source}</span>
            </div>

            <div class="quiz-l4-text">“${isZh ? item.l4_zh : item.l4_en}”</div>

            ${
              !ans
                ? `
              <div class="quiz-btn-row">
                <button type="button" class="quiz-choice-btn" data-pick="A">${isZh ? "选择框 [A]" : "Pick Box [A]"}</button>
                <button type="button" class="quiz-choice-btn" data-pick="B">${isZh ? "选择框 [B]" : "Pick Box [B]"}</button>
              </div>
              <p style="margin:0;font-size:0.83rem;color:var(--ink-secondary);">
                ${isZh ? "Qwen3-VL-32B 与 Qwen3.6-Flash 在此帧均选中了同一个错误近邻，人类盲标精准命中。" : "Both Qwen3-VL-32B and Qwen3.6-Flash picked the wrong neighbor here, whereas humans succeeded."}
              </p>`
                : `
              <div class="quiz-reveal-box ${ans.isCorrect ? "correct" : "wrong"}">
                <strong>${
                  ans.isCorrect
                    ? isZh
                      ? `✓ 命中目标框 [${gtOpt.key}]，轻松击败两款顶级 MLLM！`
                      : `✓ Correct! Box [${gtOpt.key}] — you beat both top MLLMs!`
                    : isZh
                    ? `× 你和两款 MLLM 选了同一个干扰物 [${mllmOpt.key}]，正确答案是 [${gtOpt.key}]。`
                    : `× Same trap as both MLLMs (Box [${mllmOpt.key}]) — target is Box [${gtOpt.key}].`
                }</strong>
                <div class="iou-compare-row">
                  <div class="iou-mini-card"><span>${isZh ? "人类 IoU" : "Human"}</span><strong style="color:var(--pos)">${item.iou.human.toFixed(2)}</strong></div>
                  <div class="iou-mini-card"><span>Qwen3-VL</span><strong style="color:var(--lvl-l4)">${item.iou.qwen3_32b.toFixed(2)}</strong></div>
                  <div class="iou-mini-card"><span>Qwen3.6</span><strong style="color:var(--lvl-l4)">${item.iou.qwen36_flash.toFixed(2)}</strong></div>
                </div>
                <div style="font-size:0.82rem;color:var(--ink-primary);">${isZh ? item.note_zh : item.note_en}</div>
              </div>
              <div style="display:flex;justify-content:space-between;gap:10px;">
                <button type="button" class="btn" id="quiz-reset-btn" style="padding:7px 14px;font-size:0.8rem;">${isZh ? "重置" : "Reset"}</button>
                <button type="button" class="btn btn-primary" id="quiz-next-btn" style="padding:7px 16px;font-size:0.82rem;">
                  ${state.idx < items.length - 1 ? (isZh ? "下一题 →" : "Next →") : isZh ? "重看第 1 题 ↺" : "Case 1 ↺"}
                </button>
              </div>`
            }
          </div>
        </div>
      `;

      root.querySelectorAll("[data-qidx]").forEach((b) =>
        b.addEventListener("click", () => {
          state.idx = Number(b.getAttribute("data-qidx"));
          render();
        })
      );
      root.querySelectorAll("[data-pick]").forEach((b) =>
        b.addEventListener("click", () => {
          const chosenKey = b.getAttribute("data-pick");
          const opt = item.options.find((o) => o.key === chosenKey);
          state.answers[state.idx] = { chosenKey, isCorrect: Boolean(opt && opt.is_gt) };
          render();
        })
      );
      const nb = root.querySelector("#quiz-next-btn");
      if (nb) nb.addEventListener("click", () => { state.idx = (state.idx + 1) % items.length; render(); });
      const rb = root.querySelector("#quiz-reset-btn");
      if (rb) rb.addEventListener("click", () => { state.answers = {}; state.idx = 0; render(); });
      if (window.wireResilientImages) window.wireResilientImages(root);
    }

    render();
    document.addEventListener("soibench:langchange", render);
  };
})();
