/* ADM-Cube research console SPA — no build step, no dependencies. */

const $main = document.getElementById("main");
const $topbarRight = document.getElementById("topbar-right");
const $modalRoot = document.getElementById("modal-root");
const $toastRoot = document.getElementById("toast-root");

const STATE_LABELS = {
  launching: "启动中",
  preparing: "准备中",
  initializing: "初始化中",
  running_session: "运行中",
  paused: "已暂停",
  stopped: "已停止",
  failed: "失败",
  interrupted: "已中断",
  terminated: "已强制终止",
  created: "未启动",
  unreadable: "不可解析",
  unknown: "未知",
};
// How the research session ended (pipelines/config.py SESSION_OUTCOMES). A
// session that ended the experiment says it in the experiment's own ending word below.
const OUTCOME_LABELS = {
  completed: "验证期完成",
  deadline: "预算耗尽",
  environment_blocked: "环境阻断",
};
// How an experiment ended (webui/registry.py ENDING_STATES). The server classifies
// the ending and writes its one-line reason; the console only words it, and
// words it the same way on the card, the page header, the process list, the
// 读出 view and the best-experiment panel. A registered strategy with its readout
// is worded by the server's pass reading (`forward.pass_reading.passed`,
// ledger.pass_reading) rather than by its stored state (endingKey).
const ENDING_LABELS = {
  passed: "通过",
  failed: "未通过",
  budget_exhausted: "预算耗尽",
  environment_blocked: "环境阻断",
  broken: "失败",
};
// What that pass reading requires, as one clause the badge's tooltip and the
// readout's rule both say; the periods it reads, and each condition as its
// failure reads (`conditions`, in the server's order).
const PASS_RULE = "前推年与 Held-out 段各自扣费后盈利、跑赢基准指数，且回撤与主动回撤都不超过模拟账户的终止上限";
const PASS_PERIODS = { forward: "前推年", heldout: "Held-out 段" };
const PASS_FAILURES = {
  profit: "未盈利",
  beats_index: "未跑赢基准指数",
  drawdown: "回撤超过终止上限",
  active_drawdown: "主动回撤超过终止上限",
};
// Where a Paper account's verdict stands (paper/verdict.py): the status as
// [badge state, label], and the reason a terminal row or an unmeasured reading
// carries. A value not listed renders as written.
const VERDICT_STATUS = {
  observing: ["stopped", "观察中"],
  confirmed: ["completed", "已确认"],
  killed: ["failed", "已终止"],
};
// Where a Paper account's consistency check with a replay of it stands
// (paper/consistency.py): the status as [badge state, label], then the words
// for the level and the cause of its first difference. The order sheet words
// them the same way (paper/orders.py).
const CONSISTENCY_STATUS = {
  consistent: ["completed", "一致"],
  differs: ["failed", "不一致"],
  partial: ["waiting_user", "部分一致"],
  failed: ["unknown", "未能检查"],
  unreadable: ["unreadable", "无法读取"],
};
const CONSISTENCY_LEVELS = { opening: "开盘除权除息", orders: "到期订单", fills: "成交", close: "收盘账户" };
const CONSISTENCY_CAUSES = {
  data_revised: "数据修订",
  rule: "结算规则",
  ex_date_timing: "除权日决策时序（已知差异）",
  nondeterministic: "策略结果不确定",
  paper_decision_path: "模拟账户的决策路径",
  unresolved: "原因未判明",
};
// How the code an account ran differs from the check's (cause code_changed),
// worded beside the cause the check found otherwise: either may explain it.
const CODE_DIFFERENCES = {
  other_commit: "模拟账户运行时的代码与检查时不同",
  unrecorded: "模拟账户运行时未记录代码版本",
  dirty: "运行或检查时代码有未提交的改动",
  check_unknown: "检查读不出自己的代码版本",
};
const VERDICT_REASON_LABELS = {
  account_drawdown_exceeded: "账户回撤超限",
  active_drawdown_exceeded: "主动回撤超限",
  kill_upper_bound_below_zero: "主动超额的终止上界低于 0",
  confirm_lower_bound_above_zero: "主动超额的确认下界高于 0",
};
// The conditions of the registration check (pipelines/verdict.py
// ConditionReason), keyed by the token the pipeline records when one fails,
// worded as the criterion so a checklist reads them with a pass or fail mark.
// A token not listed renders as written.
const REASON_LABELS = {
  non_finite_total_return: "研究期总收益可算",
  non_finite_max_drawdown: "研究期回撤可算",
  non_finite_sharpe: "研究期夏普可算",
  max_drawdown_above_limit: "研究期回撤",
  registration_needs_full_span_validation: "候选为全区间验证",
  registration_nominee_is_control: "候选不是对照",
  registration_tracking_error_above_cap: "研究期对基准指数跟踪误差",
  registration_beta_outside_band: "研究期市场 β",
  registration_unmeasurable: "研究期统计可算",
  registration_seed_replicate_invalid: "种子复现只改种子一行",
};
// The figures whose name does not already say what they are, each worded once
// so every tile, column and criterion row that draws one says the same thing.
// A gloss states no threshold: the registration check's own limits are carried by the
// gate record, and the checklist draws both the measured value and the limit
// from there.
// The three figures every gate reads off the active series, as
// pipelines/verdict.py measures them: the series as it is, with no regression.
const EXCESS_TITLE = "主动序列（账户日收益 − 随机对照组合日收益，不做回归）的年化均值";
const TRACKING_ERROR_TITLE = "主动序列日收益的年化标准差";
const IR_TITLE = "主动超额 ÷ 主动跟踪误差";
const RECORD_IR_TITLE = "验证记录各步的主动序列拼接后，对市场、规模、价值与低换手因子腿回归的残差 IR（低换手腿 2026-11-15 加入，此前存下的读数只有前三条）；门槛 z(1−α)/√年数，达标还要主动超额为正";
// Whether a reading meets the bar, as the host flags it (verdict.py
// `significance_flag`); the console never recomputes it. A reading stored
// before the flag existed, or one not measured, carries none and reads "—".
const SIGNIFICANT_TITLE = "残差 IR 达到门槛且同一序列的主动超额为正；只报告，不作判定；这条规则加入之前存下的读数没有这一项";
const P_VALUE_TITLE = "零技能原假设下读到至少这么高的残差 IR 的单侧概率；只报告，不作判定";
// The holder's money, which no active figure is: the account's own return
// after every cost minus the benchmark index's price return over the same days.
const RAW_EXCESS_TITLE = "账户自身扣费收益减基准指数（价格指数）同期收益，整段累计";
// The cost-stress reading (verdict.py `excess_at_cost_stress`) at the
// experiment's multiplier: every research validation and the Forward slice
// report it, and nothing is judged on it.
const STRESS_TITLE = "滑点按成本压力倍数加价后的年化主动超额；研究期每次验证与前推切片报告的是同一个数，只报告，不作判定";
const BASELINE_RETURN_TITLE = "随机对照组合（同一成交骨架随机换名）自身扣费后的整段收益";
// The Forward lower bound the readout reports beside the record and gates
// nothing on (verdict.py `forward_lower_bound`): the lower bound of one
// daily series' mean. The mean itself is the slice's `plain_excess`, or with
// seed replicates `seed_mean.plain_excess`.
const LOWER_BOUND_TITLE = "主动序列（登记了种子复现时为定版产物与各复现逐日平均）年化均值的移动块自助法单侧下界";
// A replay slice as the holder reads it (verdict.py `holder_readings`): his
// own account against the benchmark first, then against the random baseline,
// then the active figures the gate grades.
const HOLDER_TITLE = "定版产物扣费后的账户收益与基准指数（价格指数）同期收益，切片内复利";
const PLAIN_SELECTION_TITLE = "账户收益减随机对照组合收益，各自复利：选的名字是否赢了同一骨架上的随机名字";
// A period's mean cash share beside the account against its index
// (registry._cash_shares): an account can beat a falling index by holding cash.
const CASH_SHARE_TITLE = "切片内各交易日收盘时现金占总资产的比例取平均，读自前推回放存下的逐日资金：账户可能只因拿着现金而跑赢下跌的指数；回放结果缺这段的现金记录时写不可用";
const ACTIVE_BETA_TITLE = "主动序列（账户 − 随机对照）对基准指数的回归载荷，只作诊断；为负表示相对随机对照的市场暴露较低，涨市中可能因此落后";
// A model-training candidate read on its training seeds together (verdict.py
// `seed_mean` and `forward_lower_bound`): a seed replicate is the same strategy
// with only its seed line changed.
const SEED_MEAN_TITLE = "定版产物与它的种子复现各自读数的平均；只有登记了种子复现的候选才有";

function reasonLabel(reason) {
  return REASON_LABELS[reason] || String(reason);
}

const ENVIRONMENT_STAGE_LABELS = {
  preparing_session: "准备会话",
  pit_snapshot: "准备 PIT 快照",
  sandbox_layout: "准备 Sandbox 工作区",
  pit_view: "装载 PIT 可见视图",
  sandbox_start: "启动 Sandbox",
  llm_call: "Agent 推理",
  tool_call: "执行工具",
  subagent_wait: "等待子代理",
  backtest: "执行验证回测",
  test: "执行 test 回放",
  agent_complete: "Agent 推理完成",
  registering: "定版策略",
  completing_record: "宿主补完验证记录",
  forward_replay: "前推与 Held-out 连续回测",
  readout: "读出记录",
  publishing: "结果落盘",
  session_retry: "会话失败重试",
};
// One glyph per stage family, so a card's activity line reads at a glance.
const ENVIRONMENT_STAGE_ICONS = {
  llm_call: "🤖",
  tool_call: "🛠",
  subagent_wait: "🧩",
  backtest: "📊",
  test: "🧪",
  agent_complete: "🤖",
  registering: "❄",
  completing_record: "▶",
  forward_replay: "▶",
  readout: "📖",
  publishing: "💾",
};
// Stages with no Agent session to watch: no live Trace is offered for them.
// The forward replay runs with no Agent at all.
const PREP_ENVIRONMENT_STAGES = new Set([
  "preparing_session",
  "pit_snapshot",
  "sandbox_layout",
  "pit_view",
  "sandbox_start",
  "completing_record",
  "forward_replay",
  "readout",
  "session_retry",
]);
// Whether a resume relaunches the worker, and whether a live worker runs an
// Agent session, come from the server with every experiment state
// (`resumable`, `injectable`: registry.experiment_state).
const INJECT_MESSAGE_MAX_CHARS = 8192;
const INJECT_MESSAGE_QUEUED_NOTE = "已排队，将在 Agent 下一安全点生效";
const TERMINAL_INJECT_STATES = new Set([
  "completed",
  "stopped",
  "failed",
  "interrupted",
  "terminated",
]);

let pollTimer = null;
let liveTimers = [];
let liveSources = [];
const injectDrafts = new Map();

/* ---------------- theme ----------------
   preferences.js put the theme on the root before the first paint: the stored
   choice, else the system's. The toggle stores a choice; without one the page
   follows the system as it changes. The palette itself lives in style.css. */

function currentTheme() {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function storedTheme() {
  try {
    const stored = localStorage.getItem("ch_theme");
    return stored === "dark" || stored === "light" ? stored : null;
  } catch {
    return null; // private mode
  }
}

function showTheme(theme) {
  document.documentElement.dataset.theme = theme;
  refreshCharts();
}

/* Theme switches repaint charts in place without rebuilding the page. */
function refreshCharts() {
  document.querySelectorAll(".svg-chart").forEach((node) => {
    if (typeof node.__rerender === "function")
      node.replaceWith(node.__rerender());
  });
}

(function initTheme() {
  const button = document.getElementById("theme-toggle");
  if (button)
    button.addEventListener("click", () => {
      const theme = currentTheme() === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("ch_theme", theme);
      } catch {
        /* private mode: this page only */
      }
      showTheme(theme);
    });
  if (window.matchMedia)
    window
      .matchMedia("(prefers-color-scheme: dark)")
      .addEventListener("change", (event) => {
        if (!storedTheme()) showTheme(event.matches ? "dark" : "light");
      });
})();

/* Per-device UI scale: port-forwarded browsers and embedded webviews disagree
   wildly about effective size; the choice persists per browser profile.
   preferences.js applied the stored scale before the first paint; this only
   keeps the selector in step, and drops a stored value it does not offer. */
(function initZoom() {
  const select = document.getElementById("ui-zoom");
  if (!select) return;
  let stored = null;
  try {
    stored = localStorage.getItem("ch_zoom");
  } catch {
    /* private mode */
  }
  const apply = (value) => {
    document.documentElement.style.setProperty("--ui-zoom", value);
    try {
      localStorage.setItem("ch_zoom", value);
    } catch {
      /* private mode */
    }
  };
  if ([...select.options].some((option) => option.value === stored))
    select.value = stored;
  else document.documentElement.style.removeProperty("--ui-zoom");
  select.addEventListener("change", () => apply(select.value));
})();

(function pinTopbarHeight() {
  const bar = document.querySelector(".topbar");
  if (!bar || typeof ResizeObserver !== "function") return;
  const sync = () => {
    const height = Math.ceil(bar.getBoundingClientRect().height);
    if (height > 0)
      document.documentElement.style.setProperty("--topbar-h", `${height}px`);
  };
  sync();
  new ResizeObserver(sync).observe(bar);
})();

/* Pipeline step keys (research, registered, forward, heldout, readout) travel in
   the hash as they are. */
function stepKeyToUrl(key) {
  return encodeURIComponent(String(key));
}

function stepKeyFromUrl(segment) {
  return decodeURIComponent(segment);
}

/* Display names of the pipeline's steps. The session keys themselves, the
   ledgers, the trace files and every Agent-facing label stay as written; this
   map is the console's vocabulary only. */
const STEP_LABELS = {
  research: "研究",
  registered: "定版",
  forward: "前推回测",
  heldout: "Held-out",
  readout: "读出",
};

function sessionLabel(key) {
  return STEP_LABELS[key] || String(key);
}

/* Ledger period ranges are serialized as "YYYYMMDD..YYYYMMDD"; render them
   as human dates without touching the stored format. */
function fmtPeriodRange(value) {
  const match = /^(\d{4})(\d{2})(\d{2})\.\.(\d{4})(\d{2})(\d{2})$/.exec(
    String(value || ""),
  );
  if (!match) return value || "—";
  return `${match[1]}-${match[2]}-${match[3]} ～ ${match[4]}-${match[5]}-${match[6]}`;
}

function fmtDate(value) {
  const match = /^(\d{4})(\d{2})(\d{2})$/.exec(String(value || ""));
  return match ? `${match[1]}-${match[2]}-${match[3]}` : String(value || "—");
}

/* All backend timestamps are ISO-UTC; the console displays UTC+8 (Asia/Shanghai)
   regardless of the browser's locale. */
const TS_FMT = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  hour12: false,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
});
const TS_TIME_FMT = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  hour12: false,
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});

function fmtTs(iso) {
  const ms = Date.parse(iso || "");
  if (Number.isNaN(ms)) return "—";
  return TS_FMT.format(ms).replaceAll("/", "-");
}

function fmtTsTime(iso) {
  const ms = Date.parse(iso || "");
  if (Number.isNaN(ms)) return "";
  return TS_TIME_FMT.format(ms).replaceAll("/", "-");
}

function fmtDuration(totalSeconds) {
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(seconds / 3600),
    m = Math.floor((seconds % 3600) / 60),
    s = seconds % 60;
  const mm = String(m).padStart(2, "0"),
    ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${m}:${ss}`;
}

/* How long ago, in the largest whole unit: seconds, minutes, hours or days. */
function fmtAge(totalSeconds) {
  const seconds = Math.max(0, Math.round(totalSeconds));
  if (seconds < 60) return `${seconds} 秒`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} 小时`;
  return `${Math.floor(seconds / 86400)} 天`;
}

function sessionDurationNode(detail, session, prefix = "", className = "") {
  const node = el("span", { class: className });
  const fixedValue = (session.record || {}).run_wall_seconds;
  const fixed = Number(fixedValue);
  const isFixed =
    fixedValue !== null &&
    fixedValue !== undefined &&
    Number.isFinite(fixed) &&
    fixed >= 0;
  const status = detail.status || {};
  const startedAt =
    status.session_key === session.key
      ? Date.parse(status.session_started_at || "")
      : NaN;
  const isLive = !isFixed && detail.injectable && Number.isFinite(startedAt);
  const update = () => {
    const seconds = isFixed
      ? fixed
      : isLive
        ? Math.max(0, (Date.now() - startedAt) / 1000)
        : null;
    node.textContent = [prefix, seconds === null ? "" : fmtDuration(seconds)]
      .filter(Boolean)
      .join(" · ");
  };
  update();
  if (isLive)
    liveTimers.push(
      setInterval(() => {
        if (node.isConnected) update();
      }, 1000),
    );
  return node;
}

/* ---------------- utilities ---------------- */

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  // Behind the public site's login gate an expired session is a redirect to its
  // login page, which fetch follows; only a reload can sign in again.
  if (
    response.status === 401 ||
    (response.redirected && new URL(response.url).pathname === "/login")
  ) {
    const error = new Error("登录已失效，请重新加载页面");
    error.reload = true;
    throw error;
  }
  if (!response.ok) {
    let detail = `${response.status}`;
    try {
      detail = (await response.json()).detail || detail;
    } catch {
      /* keep status */
    }
    throw new Error(detail);
  }
  return response.json();
}

/* setInterval for a tick that awaits the server. A tick that lands while the
   previous one is still unanswered is skipped, so a slow endpoint cannot pile
   requests up on the server and starve every other page's reads. */
function setPollInterval(tick, ms) {
  let busy = false;
  return setInterval(async () => {
    if (busy) return;
    busy = true;
    try {
      await tick();
    } finally {
      busy = false;
    }
  }, ms);
}

/* When the page on screen last read the server: its render, then every poll
   that succeeded. */
let pageReadAt = Date.now();

/* The poll of a whole page (the home list, an experiment page, the Paper
   page). A failed read keeps the last view, and one quiet marker in the corner
   says when the view was last updated and that updating failed -- or, once the
   login session has expired, that the page needs a reload -- until a read
   succeeds again, so a dead tab never passes for a quiet one. Its caller
   keeps the timer in pollTimer, which route() clears: a read still in flight
   when the page changes leaves the marker to the next page. */
function pagePoll(tick, ms) {
  const timer = setPollInterval(async () => {
    let error = null;
    try {
      await tick();
    } catch (failure) {
      error = failure;
    }
    if (pollTimer === timer) pollMarker(error);
  }, ms);
  return timer;
}

function pollMarker(error) {
  const marker = document.getElementById("poll-status");
  if (!error) {
    pageReadAt = Date.now();
    marker.hidden = true;
    return;
  }
  marker.textContent = `更新于 ${fmtTsTime(new Date(pageReadAt).toISOString())} · ${
    error.reload ? error.message : "之后的更新失败，仍显示当时的内容"
  }`;
  marker.hidden = false;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    // Through the CSSOM, never as an attribute: the public site is served
    // under a CSP whose style-src has no 'unsafe-inline', which refuses every
    // inline style attribute. A CSSOM write is outside that check, so the
    // same declaration applies locally and on the deployed site.
    else if (key === "style") node.style.cssText = value;
    else if (key.startsWith("on") && typeof value === "function")
      node.addEventListener(key.slice(2), value);
    else if (value !== null && value !== undefined)
      node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.append(
      child.nodeType ? child : document.createTextNode(String(child)),
    );
  }
  return node;
}

function toast(message, isError = false) {
  const node = el("div", { class: `toast${isError ? " error" : ""}` }, message);
  $toastRoot.append(node);
  setTimeout(() => node.remove(), isError ? 7000 : 3500);
}

/* A page before its first read answers: the shapes it is about to fill, in
   the theme's own surfaces — a grid of cards, two panes, or a stack of
   panels. */
function pageSkeleton(layout) {
  const bar = (cls) => el("span", { class: `skeleton ${cls}` });
  const card = () => el("div", { class: "card" }, bar("line short"), bar("line"), bar("block"));
  const body =
    layout === "grid"
      ? el("div", { class: "grid" }, ...Array.from({ length: 6 }, card))
      : layout === "split"
        ? el("div", { class: "detail" }, card(), card())
        : el("div", { class: "session-detail" }, card(), card(), card());
  return el(
    "div",
    { class: "page-skeleton", role: "status", "aria-label": "加载中" },
    bar("line title"),
    body,
  );
}

/* A table cell its column cuts short names its whole value on hover. */
document.addEventListener("mouseover", (event) => {
  const cell = event.target instanceof Element ? event.target.closest("table.data td") : null;
  if (cell && !cell.title && cell.scrollWidth > cell.clientWidth) cell.title = cell.textContent;
});

function fmtPct(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

/* A period's mean cash share as the server read it off the forward replay's
   equity curve (registry._cash_shares), or 不可用 when the stored result
   cannot state it: a missing share never reads as a number. */
function cashShare(forward, name) {
  return ((forward || {}).cash_share || {})[name];
}

function fmtCashShare(value) {
  return Number.isFinite(value) ? fmtPct(value) : "不可用";
}

/* Any two-decimal figure: a Sharpe, an IR, a probability, a beta. */
function fmtSharpe(value) {
  return value === null || value === undefined || Number.isNaN(value)
    ? "—"
    : Number(value).toFixed(2);
}

/* What the worker is doing right now: a stage glyph, the stage, its progress
   and the tool or call it is on, then a clock since the stage began. The clock
   is an elapsed node, so whoever holds the line ticks it with
   tickElapsedClocks; a caller that has its own duration passes elapsed: false.
   `fraction: false` leaves out the progress, which only reads as done over
   total: the home card's line carries no such fraction. Null when the status
   carries no stage. */
function activityNode(status, { elapsed = true, className = "activity", fraction = true } = {}) {
  const stage = status && status.environment_stage;
  if (!stage) return null;
  const progress = (status && status.environment_progress) || {};
  const done = Number(progress.completed ?? progress.day_index);
  const total = Number(progress.total ?? progress.total_days);
  const measured =
    fraction && Number.isFinite(done) && Number.isFinite(total) && total > 0
      ? ` ${done}/${total}`
      : "";
  const action = progress.tool
    ? ` · ${progress.tool}`
    : progress.call_index
      ? ` · 第 ${progress.call_index} 次调用`
      : "";
  const node = el(
    "span",
    { class: className },
    el("span", { class: "activity-icon", "aria-hidden": "true" }, ENVIRONMENT_STAGE_ICONS[stage] || "⏳"),
    `${ENVIRONMENT_STAGE_LABELS[stage] || stage}${measured}${action}`,
  );
  if (elapsed) {
    const clock = elapsedClockNode(
      status.environment_stage_started_at || status.session_started_at,
      "",
      "activity-clock",
    );
    if (clock) node.append(" ", clock);
  }
  return node;
}

function isPrepEnvironment(status, state) {
  const stage = (status && status.environment_stage) || "";
  if (PREP_ENVIRONMENT_STAGES.has(stage)) return true;
  return (
    !stage &&
    (state === "running_session" ||
      state === "initializing" ||
      state === "launching")
  );
}

function signCls(value) {
  if (value === null || value === undefined) return "";
  return value >= 0 ? "pos" : "neg";
}

function stateBadge(state) {
  return el(
    "span",
    { class: `badge state-${state}` },
    STATE_LABELS[state] || state,
  );
}

function escapeHtml(text) {
  return String(text).replace(
    /[&<>"']/g,
    (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        ch
      ],
  );
}

/* ---------------- charts ----------------
   Specs: thin marks (bars ≤24px, 2px surface gap, 4px rounded data-end,
   square baseline; 2px lines; ≥8px markers with 2px surface ring), hairline
   solid gridlines, muted-ink labels, legend, hover tooltips. One categorical
   slot (the accent) against a neutral dashed benchmark. The inks are the
   stylesheet's tokens for the theme on screen, read when a chart is drawn, so
   a chart never carries a palette of its own. */
function themeInk() {
  const css = getComputedStyle(document.documentElement);
  const token = (name) => css.getPropertyValue(name).trim();
  return {
    strategyColor: token("--accent"),
    grid: token("--chart-grid"),
    baseline: token("--chart-axis"),
    muted: token("--muted"),
    ring: token("--panel"),
  };
}

let $chartTip = null;
function chartTipNode() {
  if (!$chartTip) {
    $chartTip = el("div", { class: "chart-tip" });
    document.body.append($chartTip);
  }
  return $chartTip;
}

function bindChartTips(wrap) {
  const tip = chartTipNode();
  wrap.addEventListener("mousemove", (event) => {
    const target = event.target.closest("[data-tip]");
    if (!target) {
      tip.style.display = "none";
      return;
    }
    tip.textContent = target.getAttribute("data-tip");
    tip.style.display = "block";
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let x = event.clientX + pad,
      y = event.clientY + pad;
    if (x + rect.width > window.innerWidth - 8)
      x = event.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8)
      y = event.clientY - rect.height - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  });
  wrap.addEventListener("mouseleave", () => {
    tip.style.display = "none";
  });
  return wrap;
}

/* One row of {color, label}. An item without a color is a note about how a
   pane is drawn rather than a series, so it carries no swatch. */
function chartLegend(items) {
  return el(
    "div",
    { class: "chart-legend" },
    ...items.map((item) =>
      el(
        "span",
        { class: "legend-item" },
        item.color
          ? el("span", {
              class: "legend-swatch",
              style: `background:${item.color}`,
            })
          : null,
        item.label,
      ),
    ),
  );
}

/* ---- daily equity line + drawdown and position panes (vs the benchmark) ----
   One ledger-named replay result per payload (equity.result_equity_payload),
   compounded on the server; the experiment's own benchmark index is served on
   the strategy's own days, so both lines start at 0 together. A marker is a
   dashed vertical line, a band a labelled wash over a date range. `points`
   asks for that many evenly spaced days instead of every day: a card's
   miniature has no use for more. */
const RESULT_EQUITY_CACHE = new Map(); // `${experiment_id}/${result}/${points}` -> promise
const CARD_CURVE_POINTS = 200;

function resultEquity(expId, result, points = null) {
  const key = `${expId}/${result}/${points || "all"}`;
  const query = points ? `?points=${points}` : "";
  if (!RESULT_EQUITY_CACHE.has(key))
    RESULT_EQUITY_CACHE.set(
      key,
      api(
        `/api/experiments/${encodeURIComponent(expId)}/results/${encodeURIComponent(result)}/equity${query}`,
      ).catch((error) => {
        RESULT_EQUITY_CACHE.delete(key);
        throw error;
      }),
    );
  return RESULT_EQUITY_CACHE.get(key);
}

/* Two consecutive periods of one strategy as one line: the second period's
   returns compound onto the first's final wealth, the drawdown is re-measured
   over the joined line. A missing half leaves the other as it is. */
function chainSeries(first, second) {
  if (!first || !(first.dates || []).length) return second || null;
  if (!second || !(second.dates || []).length) return first;
  const base = 1 + first.cum[first.cum.length - 1];
  const cum = [...first.cum, ...second.cum.map((value) => base * (1 + value) - 1)];
  let peak = 1;
  const drawdown = cum.map((value) => {
    peak = Math.max(peak, 1 + value);
    return (1 + value) / peak - 1;
  });
  return { ...first, dates: [...first.dates, ...second.dates], cum, drawdown, final: cum[cum.length - 1] };
}

function chainEquity(research, forward) {
  if (!research) return forward;
  if (!forward) return research;
  const after = (key) => (forward.series || []).find((entry) => entry.key === key);
  const exposure = [research, forward].map((payload) => (payload.exposure || {}).strategy);
  return {
    series: (research.series || []).map((entry) => chainSeries(entry, after(entry.key))),
    benchmark: chainSeries(research.benchmark, forward.benchmark),
    baseline: chainSeries(research.baseline, forward.baseline),
    exposure:
      exposure[0] && exposure[1]
        ? {
            strategy: {
              dates: [...exposure[0].dates, ...exposure[1].dates],
              long: [...exposure[0].long, ...exposure[1].long],
            },
          }
        : research.exposure || forward.exposure || {},
  };
}

/* One curve per experiment: the research-period validation of the candidate the
   tiles name, in-sample and drawn under a band that says so, and once the
   ledger names the replay the forward and Held-out slices compounded on after
   a 定版 divider, the Held-out divider where that slice begins. Null until the
   experiment has a curve at all. `lazy` fetches the curve only when its box comes
   near the screen; a `mini` curve is drawn on a sample of its days. */
function experimentEquityHost(item, opts = {}) {
  const research = item.research_result || null;
  const forward = (item.forward || {}).result || null;
  if (!research && !forward) return null;
  const replay = (item.forward || {}).replay || {};
  const points = opts.mini ? CARD_CURVE_POINTS : null;
  const host = el("div", {}, chartSkeleton(opts));
  const load = () =>
    Promise.all([
      research ? resultEquity(item.experiment_id, research, points) : null,
      forward ? resultEquity(item.experiment_id, forward, points) : null,
    ])
      .then(([before, after]) => {
        const strategy = before && (before.series || [])[0];
        const bands =
          strategy && strategy.dates.length
            ? [{ from: strategy.dates[0], to: strategy.dates[strategy.dates.length - 1], label: "研究期 · 样本内" }]
            : [];
        const markers = [];
        if (after && before && replay.start) markers.push({ date: replay.start, label: "定版" });
        if (after && replay.heldout_start) markers.push({ date: replay.heldout_start, label: "Held-out" });
        host.replaceChildren(equityChart(chainEquity(before, after), { ...opts, markers, bands }));
      })
      .catch((error) => {
        host.replaceChildren(el("div", { class: "hint" }, `收益曲线加载失败：${error.message}`));
      });
  if (opts.lazy) whenNearScreen(host, load);
  else load();
  return host;
}

/* A chart's place while its data is on the way: a quiet block of about the
   chart's own height, so the page does not jump when it lands. */
function chartSkeleton({ width = 680, height = 240, ddH = 90, mini = false } = {}) {
  return el("div", {
    class: "chart-skeleton",
    role: "status",
    "aria-label": "收益曲线加载中",
    style: `aspect-ratio:${fitChartWidth(width)}/${height + (mini ? 0 : ddH)}`,
  });
}

/* Runs `load` once `node` comes within a screen of the visible part of the
   page (the #app scroller). The home grid lists every experiment ever run, and
   fetching each card's curve up front made the first view wait on hundreds of
   replays it never shows. One observer serves the page; route() drops what it
   still watches when the page goes. */
let nearScreen = null;
function whenNearScreen(node, load) {
  if (!nearScreen)
    nearScreen = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          nearScreen.unobserve(entry.target);
          entry.target.__nearScreen();
        }
      },
      { root: document.getElementById("app"), rootMargin: "100% 0px" },
    );
  node.__nearScreen = load;
  nearScreen.observe(node);
}

function fmtDateTick(date, withYear) {
  return withYear
    ? `${date.slice(2, 4)}/${date.slice(4, 6)}-${date.slice(6, 8)}`
    : `${date.slice(4, 6)}-${date.slice(6, 8)}`;
}

/* A chart draws into a fixed viewBox that scales to its box, so a viewBox far
   wider than a phone shrinks its text below legibility; on a narrow viewport
   the chart is drawn about as wide as the box it lands in — the screen less
   the page gutter and the panel's own padding — so its ticks keep the size
   they were drawn at. */
function fitChartWidth(width) {
  return Math.min(width, Math.max(320, window.innerWidth - 48));
}

function equityChart(payload, opts = {}) {
  const { height = 240, mini = false, markers = [], bands = [] } = opts;
  const width = fitChartWidth(opts.width || 680);
  let { ddH = 90 } = opts;
  const INK = themeInk();
  // A Paper account that follows real fills also draws its simulated track: the
  // same strategy, so the same ink, dotted as what did not happen. A replay's
  // random baseline (random names on the book's own trades) is a reference
  // like the benchmark, in the same quiet ink, finely dotted.
  const colorOf = {
    strategy: INK.strategyColor,
    simulated: INK.strategyColor,
    benchmark: INK.muted,
    baseline: INK.muted,
  };
  const dashOf = { benchmark: "6 4", simulated: "2 3", baseline: "1 3" };
  const reference = new Set(["benchmark", "baseline"]);
  const shown = (payload.series || []).filter((s) => (s.dates || []).length);
  if (!shown.length) return el("div", { class: "hint" }, "暂无日度收益数据");
  for (const line of [payload.benchmark, payload.baseline]) {
    if (line && (line.dates || []).length) shown.push(line);
  }
  const seriesList = shown.map((s) => ({
    key: s.key,
    label: s.label,
    final: s.final,
    dates: s.dates,
    cum: new Map(s.dates.map((d, i) => [d, s.cum[i]])),
    dd: new Map(s.dates.map((d, i) => [d, s.drawdown[i]])),
    color: colorOf[s.key] || INK.strategyColor,
    dash: dashOf[s.key] || null,
  }));
  const dates = [...new Set(seriesList.flatMap((s) => s.dates))].sort();
  // Position-weight pane (EOD gross market value / equity), keyed like the
  // return series so identity carries across the linked panes.
  const exposureBy = payload.exposure || {};
  const expList = mini
    ? []
    : seriesList
        .filter(
          (s) =>
            !reference.has(s.key) &&
            exposureBy[s.key] &&
            (exposureBy[s.key].dates || []).length,
        )
        .map((s) => {
          const e = exposureBy[s.key];
          return {
            key: s.key,
            color: s.color,
            long: new Map(e.dates.map((d, i) => [d, e.long[i]])),
          };
        });
  if (mini) ddH = 0;
  const showDD = ddH > 0;
  const showExp = expList.length > 0;
  const expH = showExp ? 64 : 0;
  // Account pane (a Paper account): end-of-day equity and cash from one journal
  // row per day, drawn on this chart's x-scale so a day's cash bar and equity
  // point sit directly under its return.
  const account = mini ? null : payload.account;
  const equityBy = new Map();
  const cashBy = new Map();
  (account ? account.dates : []).forEach((d, i) => {
    if (Number.isFinite(account.equity[i])) equityBy.set(d, account.equity[i]);
    if (Number.isFinite(account.cash[i])) cashBy.set(d, account.cash[i]);
  });
  const showAccount = equityBy.size > 0 || cashBy.size > 0;
  const accountH = showAccount ? 80 : 0;
  const hasPanes = showDD || showExp || showAccount;
  const padL = mini ? 44 : 52,
    padR = 12,
    padT = 8,
    gap = hasPanes ? 16 : 0;
  // With subplots the shared date labels sit BELOW them, so the main plot
  // needs only a slim bottom pad; standalone charts keep the label band.
  const padB = hasPanes ? 12 : mini ? 26 : 32;
  const labelBand = hasPanes ? 24 : 0;
  const panesBottom =
    height +
    (showDD ? gap + ddH : 0) +
    (showExp ? gap + expH : 0) +
    (showAccount ? gap + accountH : 0);
  const totalH = panesBottom + labelBand;
  const plotW = width - padL - padR,
    mainH = height - padT - padB;
  const xOf = (i) =>
    padL + (dates.length === 1 ? plotW / 2 : (i / (dates.length - 1)) * plotW);
  const cums = seriesList.flatMap((s) => [...s.cum.values()]);
  let lo = Math.min(0, ...cums),
    hi = Math.max(0, ...cums);
  const pad = Math.max((hi - lo) * 0.08, 0.002);
  lo -= pad;
  hi += pad;
  const yOf = (v) => padT + ((hi - v) / (hi - lo)) * mainH;
  const svg = [];
  // bands: a labelled wash over a date range, under everything else — the
  // research period, which is in-sample and must read as such
  for (const band of bands) {
    const first = dates.findIndex((d) => d >= String(band.from));
    let last = dates.length - 1;
    while (last > 0 && dates[last] > String(band.to)) last -= 1;
    if (first < 0 || last < first) continue;
    const x1 = xOf(first).toFixed(1);
    const x2 = xOf(last).toFixed(1);
    svg.push(
      `<rect x="${x1}" y="${padT}" width="${(Number(x2) - Number(x1)).toFixed(1)}" height="${(hasPanes ? panesBottom : padT + mainH) - padT}" fill="${INK.grid}" fill-opacity="0.45"/>`,
    );
    svg.push(
      `<text x="${Number(x1) + 4}" y="${padT + 11}" font-size="${mini ? 10 : 11}" fill="${INK.muted}">${escapeHtml(band.label)}</text>`,
    );
  }
  // main gridlines: 4 evenly spaced levels + emphasized zero line
  for (let t = 0; t <= 4; t += 1) {
    const v = lo + ((hi - lo) * t) / 4;
    const y = yOf(v);
    svg.push(
      `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="${INK.grid}" stroke-width="1"/>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${y + 3.5}" text-anchor="end" font-size="${mini ? 10 : 11}" fill="${INK.muted}">${(v * 100).toFixed(1)}%</text>`,
    );
  }
  if (lo < 0 && hi > 0) {
    svg.push(
      `<line x1="${padL}" y1="${yOf(0)}" x2="${width - padR}" y2="${yOf(0)}" stroke="${INK.baseline}" stroke-width="1"/>`,
    );
  }
  // x ticks: at most 7 (4 when mini) and no more than fit at about 80 units a
  // label; year shown on the first tick and on year changes
  const tickSlots = Math.max(2, Math.min(mini ? 4 : 7, Math.floor(plotW / 80)));
  const tickEvery = Math.max(1, Math.ceil(dates.length / tickSlots));
  let prevYear = null;
  // Date labels: below the lowest subplot when present (shared axis at the
  // figure bottom), otherwise a clear step below the main axis line.
  const tickY = hasPanes ? panesBottom + 10 : padT + mainH + (mini ? 17 : 20);
  const lastTick = dates.length - 1;
  dates.forEach((d, i) => {
    // Render modulo ticks plus the final date; drop a modulo tick that would
    // overlap the end-anchored final label.
    if (
      i !== lastTick &&
      (i % tickEvery !== 0 || xOf(lastTick) - xOf(i) < 80)
    )
      return;
    const withYear = prevYear !== d.slice(0, 4);
    prevYear = d.slice(0, 4);
    // The final tick sits at the plot's right edge (padR is slim): end-anchor
    // it so the label stays inside the SVG instead of overflowing the border.
    const anchor = i === lastTick ? "end" : "middle";
    svg.push(
      `<text x="${xOf(i)}" y="${tickY}" text-anchor="${anchor}" font-size="${mini ? 10 : 11}" fill="${INK.muted}">${fmtDateTick(d, withYear)}</text>`,
    );
  });
  // markers: a dashed vertical line through every pane at the first day on or
  // after the marker date
  for (const marker of markers) {
    const index = dates.findIndex((d) => d >= String(marker.date));
    if (index < 0) continue;
    const x = xOf(index).toFixed(1);
    svg.push(
      `<line x1="${x}" y1="${padT}" x2="${x}" y2="${hasPanes ? panesBottom : padT + mainH}" stroke="${INK.baseline}" stroke-width="1" stroke-dasharray="3 3"/>`,
    );
    // At card scale two dividers can fall within a few pixels of each other
    // and their labels run together, so the mini chart keeps the lines alone;
    // the page-size chart has the room to name them. A divider close to the
    // right edge carries its label on its left, where the plot still has room:
    // at the edge it was cut off mid-word.
    if (mini) continue;
    const nearEnd = Number(x) > width - padR - 72;
    svg.push(
      `<text x="${Number(x) + (nearEnd ? -4 : 4)}" y="${padT + 11}"${nearEnd ? ' text-anchor="end"' : ""} font-size="11" fill="${INK.muted}">${escapeHtml(marker.label)}</text>`,
    );
  }
  // drawdown subplot
  if (showDD) {
    const ddTop = height + gap;
    const ddLo = Math.min(
      -0.001,
      ...seriesList.flatMap((s) => [...s.dd.values()]),
    );
    const ddY = (v) => ddTop + (v / ddLo) * (ddH - 14);
    svg.push(
      `<line x1="${padL}" y1="${ddY(0)}" x2="${width - padR}" y2="${ddY(0)}" stroke="${INK.baseline}" stroke-width="1"/>`,
    );
    svg.push(
      `<line x1="${padL}" y1="${ddY(ddLo)}" x2="${width - padR}" y2="${ddY(ddLo)}" stroke="${INK.grid}" stroke-width="1"/>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${ddY(ddLo) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">${(ddLo * 100).toFixed(1)}%</text>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${ddY(0) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">回撤</text>`,
    );
    for (const s of seriesList) {
      const pts = dates.filter((d) => s.dd.has(d));
      if (!pts.length) continue;
      const line = pts
        .map(
          (d, j) =>
            `${j ? "L" : "M"}${xOf(dates.indexOf(d)).toFixed(1)},${ddY(s.dd.get(d)).toFixed(1)}`,
        )
        .join(" ");
      if (!reference.has(s.key) && s.key !== "simulated") {
        const first = xOf(dates.indexOf(pts[0])).toFixed(1);
        const last = xOf(dates.indexOf(pts[pts.length - 1])).toFixed(1);
        svg.push(
          `<path d="M${first},${ddY(0).toFixed(1)} ${line.slice(1)} L${last},${ddY(0).toFixed(1)} Z" fill="${s.color}" fill-opacity="0.16" stroke="none"/>`,
        );
      }
      svg.push(
        `<path d="${line}" fill="none" stroke="${s.color}" stroke-width="1.5"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`,
      );
    }
  }
  // position-weight subplot: 0..max(100%, observed) with 100% as reference line
  if (showExp) {
    const expTop = height + (showDD ? gap + ddH : 0) + gap;
    const expMax = Math.max(1, ...expList.flatMap((s) => [...s.long.values()]));
    const yExp = (v) => expTop + (1 - v / expMax) * (expH - 14);
    svg.push(
      `<line x1="${padL}" y1="${yExp(0)}" x2="${width - padR}" y2="${yExp(0)}" stroke="${INK.baseline}" stroke-width="1"/>`,
    );
    svg.push(
      `<line x1="${padL}" y1="${yExp(1)}" x2="${width - padR}" y2="${yExp(1)}" stroke="${INK.grid}" stroke-width="1"/>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${yExp(1) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">100%</text>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${yExp(0) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">仓位</text>`,
    );
    for (const s of expList) {
      const pts = dates.filter((d) => s.long.has(d));
      if (!pts.length) continue;
      const line = pts
        .map(
          (d, j) =>
            `${j ? "L" : "M"}${xOf(dates.indexOf(d)).toFixed(1)},${yExp(s.long.get(d)).toFixed(1)}`,
        )
        .join(" ");
      svg.push(
        `<path d="M${xOf(dates.indexOf(pts[0])).toFixed(1)},${yExp(0).toFixed(1)} ${line.slice(1)} L${xOf(dates.indexOf(pts[pts.length - 1])).toFixed(1)},${yExp(0).toFixed(1)} Z" fill="${s.color}" fill-opacity="0.16" stroke="none"/>`,
      );
      svg.push(
        `<path d="${line}" fill="none" stroke="${s.color}" stroke-width="1.5"/>`,
      );
    }
  }
  // One date column's width on the shared x-scale.
  const step = dates.length > 1 ? plotW / (dates.length - 1) : plotW;
  // account subplot: one ¥ scale from zero, cash as a bar per day and equity
  // as a line above it, so the gap between them is the invested value
  if (showAccount) {
    const top = panesBottom - accountH;
    const amountMax = niceCeil(Math.max(1, ...equityBy.values(), ...cashBy.values()));
    const yAmount = (v) => top + (1 - Math.max(v, 0) / amountMax) * (accountH - 14);
    svg.push(
      `<line x1="${padL}" y1="${yAmount(0)}" x2="${width - padR}" y2="${yAmount(0)}" stroke="${INK.baseline}" stroke-width="1"/>`,
    );
    svg.push(
      `<line x1="${padL}" y1="${yAmount(amountMax)}" x2="${width - padR}" y2="${yAmount(amountMax)}" stroke="${INK.grid}" stroke-width="1"/>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${yAmount(amountMax) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">${escapeHtml(fmtAmount(amountMax))}</text>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${yAmount(0) + 3.5}" text-anchor="end" font-size="10" fill="${INK.muted}">资金</text>`,
    );
    const barW = Math.max(2, Math.min(16, step * 0.6));
    dates.forEach((d, i) => {
      if (!cashBy.has(d)) return;
      svg.push(
        `<path d="${barPath(xOf(i) - barW / 2, yAmount(0), yAmount(cashBy.get(d)), barW)}" fill="${INK.strategyColor}" fill-opacity="0.35"/>`,
      );
    });
    const pts = dates.filter((d) => equityBy.has(d));
    if (pts.length) {
      svg.push(
        `<path d="${pts.map((d, j) => `${j ? "L" : "M"}${xOf(dates.indexOf(d)).toFixed(1)},${yAmount(equityBy.get(d)).toFixed(1)}`).join(" ")}" fill="none" stroke="${INK.strategyColor}" stroke-width="1.5"/>`,
      );
      const last = pts[pts.length - 1];
      svg.push(
        `<circle cx="${xOf(dates.indexOf(last)).toFixed(1)}" cy="${yAmount(equityBy.get(last)).toFixed(1)}" r="3" fill="${INK.strategyColor}" stroke="${INK.ring}" stroke-width="1.5"/>`,
      );
    }
  }
  // main lines (benchmark first so the strategy line sits on top) + endpoint dot
  for (const s of [...seriesList].reverse()) {
    const pts = dates.filter((d) => s.cum.has(d));
    if (!pts.length) continue;
    const line = pts
      .map(
        (d, j) =>
          `${j ? "L" : "M"}${xOf(dates.indexOf(d)).toFixed(1)},${yOf(s.cum.get(d)).toFixed(1)}`,
      )
      .join(" ");
    svg.push(
      `<path d="${line}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`,
    );
    if (!reference.has(s.key)) {
      const lastDate = pts[pts.length - 1];
      svg.push(
        `<circle cx="${xOf(dates.indexOf(lastDate)).toFixed(1)}" cy="${yOf(s.cum.get(lastDate)).toFixed(1)}" r="3.5" fill="${s.color}" stroke="${INK.ring}" stroke-width="2"/>`,
      );
    }
  }
  // hover columns: one hit target per date spanning every pane, rich tooltip
  dates.forEach((d, i) => {
    const lines = [fmtDate(d)];
    for (const s of seriesList) {
      if (!s.cum.has(d)) continue;
      const exposure = expList.find((entry) => entry.key === s.key);
      const expText =
        exposure && exposure.long.has(d)
          ? ` ｜ 仓位 ${(exposure.long.get(d) * 100).toFixed(1)}%`
          : "";
      lines.push(
        `${s.label} 累计 ${(s.cum.get(d) * 100).toFixed(2)}% ｜ 回撤 ${(s.dd.get(d) * 100).toFixed(2)}%${expText}`,
      );
    }
    if (equityBy.has(d) || cashBy.has(d))
      lines.push(
        `权益 ${equityBy.has(d) ? fmtAmount(equityBy.get(d)) : "—"} ｜ 现金 ${cashBy.has(d) ? fmtAmount(cashBy.get(d)) : "—"}`,
      );
    const x = i === 0 ? padL : xOf(i) - step / 2;
    const w =
      dates.length === 1
        ? plotW
        : i === 0 || i === dates.length - 1
          ? step / 2
          : step;
    svg.push(
      `<rect class="xcol" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(w, 1).toFixed(1)}" height="${totalH - padT - 4}" data-tip="${escapeHtml(lines.join("\n"))}"/>`,
    );
  });
  // The account pane's own encoding belongs in the legend row: drawn inside
  // the plot it collided with the pane's own ¥ ceiling tick.
  const legend = seriesList.map((s) => ({
    color: s.color,
    label: `${s.label} ${fmtPct(s.final)}`,
  }));
  if (showAccount) legend.push({ color: null, label: "资金：权益（线）· 现金（柱）" });
  const wrap = el("div", { class: "svg-chart" }, chartLegend(legend));
  const svgHost = el("div", {});
  svgHost.innerHTML = `<svg viewBox="0 0 ${width} ${totalH}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`;
  wrap.append(svgHost);
  wrap.__rerender = () => equityChart(payload, opts);
  return bindChartTips(wrap);
}

function niceCeil(value) {
  const mag = 10 ** Math.floor(Math.log10(value));
  for (const mult of [1, 2, 2.5, 5, 10]) {
    if (mult * mag >= value) return mult * mag;
  }
  return 10 * mag;
}

/* Rounded data-end bar: square at the baseline, 4px radius at the value end. */
function barPath(x, zeroY, valueY, w) {
  const up = valueY < zeroY;
  const h = Math.max(Math.abs(zeroY - valueY), 1);
  const r = Math.min(4, w / 2, h);
  if (up) {
    const y = zeroY - h;
    return `M${x},${zeroY} L${x},${y + r} Q${x},${y} ${x + r},${y} L${x + w - r},${y} Q${x + w},${y} ${x + w},${y + r} L${x + w},${zeroY} Z`;
  }
  const y = zeroY + h;
  return `M${x},${zeroY} L${x + w},${zeroY} L${x + w},${y - r} Q${x + w},${y} ${x + w - r},${y} L${x + r},${y} Q${x},${y} ${x},${y - r} Z`;
}

/* Two decimals with thousands separators: the cent resolution the Paper orders
   sheet prints (paper/orders.py `_money`, `_price`). */
const CENTS_FMT = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

/* A money amount: 万 and 亿 abbreviate the large ones, anything below ¥10,000
   keeps its cents. Never used for a per-share price, which is fmtPrice. */
function fmtAmount(value) {
  const n = Number(value) || 0;
  if (Math.abs(n) >= 1e8) return `¥${(n / 1e8).toFixed(2)}亿`;
  if (Math.abs(n) >= 1e4) return `¥${(n / 1e4).toFixed(1)}万`;
  return `¥${CENTS_FMT.format(n)}`;
}

/* A per-share price, whatever its size; "—" when the value is missing. */
function fmtPrice(value) {
  const number = Number(value);
  return value === null || value === undefined || !Number.isFinite(number)
    ? "—"
    : CENTS_FMT.format(number);
}

/* Single-series bar chart (no legend needed for one series); direct value
   labels when the set is small, tooltips always. */
function singleSeriesBarChart(
  rows,
  { width: requestedWidth = 640, height = 200, fmt = fmtPct } = {},
) {
  const width = fitChartWidth(requestedWidth);
  const INK = themeInk();
  const color = INK.strategyColor; // categorical slot 1
  const values = rows
    .map((row) => row.value)
    .filter((v) => v !== null && v !== undefined);
  if (!rows.length || !values.length)
    return el("div", { class: "hint" }, "暂无数据");
  const signed = values.some((v) => v < 0);
  const maxAbs = niceCeil(Math.max(1e-9, ...values.map(Math.abs)));
  const gridFracs = signed ? [-1, -0.5, 0.5, 1] : [0.5, 1];
  // The left pad fits the widest axis label (11px text, about 6.5px a glyph).
  const padL = Math.max(
      56,
      12 + 6.5 * Math.max(...gridFracs.map((frac) => fmt(frac * maxAbs).length)),
    ),
    padR = 10,
    padB = 30,
    padT = signed ? 8 : 18;
  const plotW = width - padL - padR,
    plotH = height - padT - padB;
  const zeroY = signed ? padT + plotH / 2 : padT + plotH;
  const scale = signed ? plotH / 2 : plotH;
  const yOf = (v) => zeroY - (v / maxAbs) * scale;
  const svg = [];
  for (const frac of gridFracs) {
    const y = yOf(frac * maxAbs);
    svg.push(
      `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="${INK.grid}" stroke-width="1"/>`,
    );
    svg.push(
      `<text x="${padL - 6}" y="${y + 3.5}" text-anchor="end" font-size="11" fill="${INK.muted}">${escapeHtml(fmt(frac * maxAbs))}</text>`,
    );
  }
  svg.push(
    `<line x1="${padL}" y1="${zeroY}" x2="${width - padR}" y2="${zeroY}" stroke="${INK.baseline}" stroke-width="1"/>`,
  );
  const groupW = plotW / rows.length;
  const barW = Math.max(4, Math.min(24, groupW - 6));
  const showTipLabels = rows.length <= 8;
  // No more x labels than fit side by side (11px text, about 6.5px a glyph).
  const labelChars = Math.max(...rows.map((row) => String(row.label).length));
  const labelSlots = Math.max(1, Math.floor(plotW / (6.5 * labelChars + 12)));
  const labelEvery = Math.max(
    1,
    Math.ceil(rows.length / Math.min(12, labelSlots)),
  );
  rows.forEach((row, index) => {
    const cx = padL + groupW * index + groupW / 2;
    const value = row.value;
    if (value === null || value === undefined) return;
    const tip = `${row.label} ${fmt(value)}`;
    svg.push(
      `<path d="${barPath(cx - barW / 2, zeroY, yOf(value), barW)}" fill="${color}" data-tip="${escapeHtml(tip)}"/>`,
    );
    if (showTipLabels) {
      const labelY = value >= 0 ? yOf(value) - 5 : yOf(value) + 13;
      svg.push(
        `<text x="${cx}" y="${labelY}" text-anchor="middle" font-size="11" fill="${INK.muted}">${escapeHtml(fmt(value))}</text>`,
      );
    }
    if (index % labelEvery === 0) {
      svg.push(
        `<text x="${cx}" y="${height - 8}" text-anchor="middle" font-size="11" fill="${INK.muted}">${escapeHtml(String(row.label))}</text>`,
      );
    }
  });
  const wrap = el("div", { class: "svg-chart" });
  const svgHost = el("div", {});
  svgHost.innerHTML = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`;
  wrap.append(svgHost);
  wrap.__rerender = () =>
    singleSeriesBarChart(rows, { width: requestedWidth, height, fmt });
  return bindChartTips(wrap);
}

/* Tiles for the figures that exist. A figure the ledger does not carry has no
   tile at all, so a card never draws a dash where no measurement was made. */
function presentTiles(specs) {
  return specs
    .filter((spec) => spec.value !== null && spec.value !== undefined)
    .map((spec) => ({
      label: spec.label,
      value: spec.fmt(spec.value),
      cls: spec.signed ? signCls(spec.value) : "",
      title: spec.title || null,
    }));
}

/* Stat tiles: label + semibold value (proportional figures). */
function statTilesRow(tiles) {
  return el(
    "div",
    { class: "tiles" },
    ...tiles.map((tile) =>
      el(
        "div",
        { class: "tile", title: tile.title || null },
        el("div", { class: "tile-label" }, tile.label),
        el("div", { class: `tile-value ${tile.cls || ""}` }, tile.value),
      ),
    ),
  );
}

/* A panel's title row: the title, then its badges, notes and actions. */
function panelHead(title, ...extras) {
  return el("div", { class: "panel-head" }, el("h4", {}, title), ...extras);
}

/* ---------------- graphical primitives ----------------
   Small, shared drawings the pages use instead of sentences: a ratio as a
   thin bar, a ratio as a ring, a date span as a bar, criteria as a checklist,
   a weight as a bar in its table cell. Each takes the numbers a page already
   has and answers nothing when it has none, so el() drops it. */

/* A ratio as a thin bar with its percentage: attention past three quarters,
   alarm past nine tenths. */
function ratioClass(ratio) {
  return ratio >= 0.9 ? "bad" : ratio >= 0.75 ? "warn" : "";
}

function ratioBar(ratio, { cls = "", tone = true } = {}) {
  const pct = Math.max(0, Math.min(100, Math.round(ratio * 100)));
  return el(
    "span",
    { class: `bar ${cls}`.trim() },
    el("span", {
      class: `bar-fill ${tone ? ratioClass(ratio) : ""}`.trim(),
      style: `width:${pct}%`,
    }),
  );
}

// The research budgets, keyed as the trace's budget_used block and the
// listing's budget totals carry them. The home card leaves out the random
// baselines (null_controls); the experiment page shows every row.
const BUDGET_ROWS = [
  ["inference_seconds", "时间", fmtDuration],
  ["llm_calls", "模型调用", String],
  ["null_controls", "随机对照", String],
  ["api_spend_usd", "API 花费", (usd) => `$${usd.toFixed(2)}`],
  ["subagent_calls", "子代理调用", String],
];

/* The research budget as one block per limit — its name and used percentage on
   one line, its bar across the block underneath — so the budgets read as
   separate figures instead of one run-on line. `mini` is the home card's block:
   it leaves out the random baselines, says what was spent, never against its
   limit, and leaves the share used to the bar alone. A budget the experiment
   has a limit for but never metered keeps its block with a dash and an empty
   bar, so the grid keeps its shape. Null while nothing was spent or no limit
   is known. */
function budgetBars(used, total, { mini = false } = {}) {
  if (!used || !total) return null;
  const shown = BUDGET_ROWS.filter(([key]) => !(mini && key === "null_controls"));
  const rows = shown.map(([key, label, fmt]) => {
    const limit = Number(total[key]);
    const spent = Number(used[key]);
    if (!(limit > 0)) return null;
    if (!Number.isFinite(spent)) return { key, label, ratio: 0, spent: null, limit: fmt(limit) };
    return { key, label, ratio: spent / limit, spent: fmt(spent), limit: fmt(limit) };
  }).filter(Boolean);
  if (!rows.length) return null;
  return el(
    "div",
    { class: `budget-bars${mini ? " mini" : ""}` },
    ...rows.map((row) =>
      el(
        "div",
        {
          class: "budget-row",
          title:
            row.spent === null
              ? `${row.label}未计量（上限 ${row.limit}）`
              : mini
                ? `${row.label}已用 ${row.spent}`
                : `${row.label} ${row.spent} / ${row.limit}`,
        },
        el("span", { class: "budget-label" }, row.label),
        el(
          "span",
          { class: `budget-pct ${row.spent === null ? "muted" : mini ? "" : ratioClass(row.ratio)}`.trim() },
          row.spent === null ? "—" : mini ? row.spent : `${Math.round(row.ratio * 100)}%`,
        ),
        ratioBar(row.ratio),
      ),
    ),
  );
}

/* A ratio as a ring, the percentage beside it. */
function ringGauge(ratio, label, title) {
  const r = 8,
    c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(1, ratio));
  const svg = el("span", { class: `ring ${ratioClass(ratio)}`.trim(), "aria-hidden": "true" });
  svg.innerHTML =
    `<svg viewBox="0 0 22 22"><circle class="ring-track" cx="11" cy="11" r="${r}"/>` +
    `<circle class="ring-value" cx="11" cy="11" r="${r}" stroke-dasharray="${c.toFixed(2)}" stroke-dashoffset="${(c * (1 - clamped)).toFixed(2)}"/></svg>`;
  return el(
    "span",
    { class: "gauge", title: title || null },
    svg,
    el("span", { class: "gauge-value" }, `${Math.round(ratio * 100)}%`),
    label ? el("span", { class: "gauge-label" }, label) : null,
  );
}

function dayIndex(yyyymmdd) {
  const match = /^(\d{4})(\d{2})(\d{2})$/.exec(String(yyyymmdd || ""));
  return match ? Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])) / 86_400_000 : NaN;
}

function fmtMonth(yyyymmdd) {
  const text = String(yyyymmdd || "");
  return text.length >= 6 ? `${text.slice(0, 4)}-${text.slice(4, 6)}` : text;
}

/* A calendar range as a bar, with segments filled inside it and tick labels
   under it. Null when the range has no two dates. */
function spanBar(start, end, segments, ticks, { mini = false, pending = false, progress = null } = {}) {
  const from = dayIndex(start),
    to = dayIndex(end);
  if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) return null;
  const at = (date) => Math.max(0, Math.min(100, ((dayIndex(date) - from) / (to - from)) * 100));
  return el(
    "span",
    { class: `span-bar${mini ? " mini" : ""}${pending ? " pending" : ""}` },
    el(
      "span",
      { class: "span-track" },
      ...segments.map((segment) =>
        el("span", {
          class: `span-fill ${segment.cls || ""}`.trim(),
          style: `left:${at(segment.from).toFixed(1)}%;width:${(at(segment.to) - at(segment.from)).toFixed(1)}%`,
          title: segment.title || null,
        }),
      ),
      // How far a running replay has got, over the whole range.
      Number.isFinite(progress)
        ? el("span", {
            class: "span-progress",
            style: `width:${(Math.max(0, Math.min(1, progress)) * 100).toFixed(1)}%`,
            title: `回测进度 ${Math.round(Math.max(0, Math.min(1, progress)) * 100)}%`,
          })
        : null,
    ),
    el(
      "span",
      { class: "span-ticks" },
      ...ticks.map((tick) =>
        el(
          "span",
          { class: `span-tick${tick.mid ? " mid" : ""}`, style: `left:${at(tick.at).toFixed(1)}%` },
          tick.label,
        ),
      ),
    ),
  );
}

/* The one continuous replay: the forward slice, then Held-out. `focus` fills
   only that slice, for the process row that stands for it; `pending` draws
   the slices as outlines until the replay has actually run. */
function replaySpanBar(replay, focus, opts) {
  if (!replay || !replay.start || !replay.replay_end) return null;
  const segments = [
    { from: replay.start, to: replay.forward_end, cls: focus === "heldout" ? "dim" : "", title: `前推 ${fmtDate(replay.start)} ～ ${fmtDate(replay.forward_end)}` },
    { from: replay.heldout_start, to: replay.replay_end, cls: focus === "forward" ? "dim" : "alt", title: `Held-out ${fmtDate(replay.heldout_start)} ～ ${fmtDate(replay.replay_end)}` },
  ].filter((segment) => segment.from && segment.to);
  const ticks = [
    { at: replay.start, label: fmtMonth(replay.start) },
    { at: replay.heldout_start, label: `Held-out ${fmtMonth(replay.heldout_start)}`, mid: true },
    { at: replay.replay_end, label: fmtMonth(replay.replay_end) },
  ].filter((tick) => tick.at);
  return spanBar(replay.start, replay.replay_end, segments, ticks, opts);
}

/* A labelled fact as a chip, and a row of the chips that exist: a figure the
   record does not carry is not a chip at all. */
function chip(text, title) {
  return el("span", { class: "stat-chip", title: title || null }, text);
}

function chipsRow(chips) {
  const present = chips.filter(Boolean);
  return present.length ? el("div", { class: "stats-chips section-gap" }, ...present) : null;
}

/* Criteria as one line each: a pass or fail mark, the criterion, the measured
   value and the threshold it is held to. `ok: null` is an unmeasured one. A
   row whose rule is not readable from its own three cells carries it in
   `title`, the same hover the tiles use. */
function checklist(items) {
  return el(
    "div",
    { class: "checklist" },
    ...items.map((item) =>
      el(
        "div",
        {
          class: `check-row ${item.ok === null ? "na" : item.ok ? "ok" : "fail"}`,
          title: item.title || null,
        },
        el("span", { class: "check-mark", "aria-hidden": "true" }, item.ok === null ? "–" : item.ok ? "✓" : "✕"),
        el("span", { class: "check-label" }, item.label),
        item.value === null || item.value === undefined
          ? null
          : el("span", { class: "check-value" }, item.value),
        item.threshold ? el("span", { class: "check-threshold" }, item.threshold) : null,
      ),
    ),
  );
}

/* A portfolio weight as a bar behind its figure, scaled to the table's
   largest weight so the holdings compare at a glance. */
function weightCell(weight, largest) {
  if (weight === null || weight === undefined || !Number.isFinite(Number(weight))) return "—";
  return {
    value: el(
      "span",
      { class: "wcell" },
      ratioBar(largest > 0 ? Number(weight) / largest : 0, { cls: "wbar", tone: false }),
      fmtPct(weight, 1),
    ),
  };
}

/* Every data table. A column marked `num` aligns its header and cells right in
   tabular digits and every other column reads left, so alignment is decided
   once per column. The box scrolls sideways instead of the page; `box` adds
   classes to it ("limit" caps a long list's height). A cell is a value, a node
   or an array of them, or {value, cls, title} to add a class or a tooltip. */
function dataTable(columns, rows, { fit = false, box = "" } = {}) {
  const align = (column) => (column.num ? "num" : "");
  return el(
    "div",
    { class: `table-box ${box}`.trim() },
    el(
      "table",
      { class: fit ? "data fit" : "data" },
      el(
        "tr",
        {},
        ...columns.map((column) =>
          el(
            "th",
            { class: align(column), title: column.title || null },
            column.label,
          ),
        ),
      ),
      ...rows.map((cells) =>
        el(
          "tr",
          {},
          ...cells.map((cell, index) => {
            const spec =
              cell !== null &&
              typeof cell === "object" &&
              !cell.nodeType &&
              !Array.isArray(cell)
                ? cell
                : { value: cell };
            return el(
              "td",
              {
                class: `${align(columns[index])} ${spec.cls || ""}`.trim(),
                title: spec.title || null,
              },
              spec.value ?? "—",
            );
          }),
        ),
      ),
    ),
  );
}

/* ---------------- router ---------------- */

window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", route);

function setActiveNav(tab) {
  document.querySelectorAll("#topnav a").forEach((node) => {
    node.classList.toggle("active", node.dataset.nav === tab);
  });
}

function route(forceRefresh = false) {
  const force = forceRefresh === true; // hashchange passes an Event, not a force flag.
  const hash = location.hash || "#/";
  // Trading console pages are matched BEFORE the #/exp/... regex.
  const tradingMatch = hash.match(/^#\/trading\/(paper)(?:\/([^/]+))?$/);
  const qmtMatch = hash === "#/qmt";
  const memoryMatch = hash === "#/memory";
  const archivedMatch = hash === "#/archived";
  const expMatch =
    tradingMatch || qmtMatch || memoryMatch || archivedMatch
      ? null
      : hash.match(/^#\/exp\/([^/]+)(?:\/(.*))?$/);
  const expId = expMatch ? decodeURIComponent(expMatch[1]) : null;
  const key = expMatch && expMatch[2] ? stepKeyFromUrl(expMatch[2]) : null;
  // A step switch within an already-rendered experiment swaps the two panes of
  // the process grid only: no page rebuild, no scroll jump, no refetch.
  if (
    !force &&
    expMatch &&
    key &&
    detailView &&
    detailView.experimentId === expId &&
    document.body.contains(detailView.listHost)
  ) {
    selectStep(key);
    return;
  }
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  pollMarker(null);
  for (const timer of liveTimers) clearInterval(timer);
  liveTimers = [];
  for (const source of liveSources) source.close();
  liveSources = [];
  if (nearScreen) nearScreen.disconnect();
  closeModal();
  setActiveNav(
    qmtMatch
      ? "qmt"
      : memoryMatch
        ? "memory"
        : tradingMatch
          ? tradingMatch[1]
          : "research",
  );
  if (!tradingMatch) tradingView = null;
  if (tradingMatch) {
    detailView = null;
    renderTradingPage(
      tradingMatch[1],
      tradingMatch[2] ? decodeURIComponent(tradingMatch[2]) : null,
    );
  } else if (qmtMatch) {
    detailView = null;
    renderQmtPage();
  } else if (memoryMatch) {
    detailView = null;
    renderMemoryPage();
  } else if (expMatch) renderDetailPage(expId, key);
  else if (archivedMatch) {
    detailView = null;
    renderArchivedPage();
  } else {
    detailView = null;
    renderHomePage();
  }
}

function selectStep(key) {
  // In-experiment switches bypass route(): stop the previous step's live timers
  // (GPU refresh, elapsed clocks) or they accumulate per visit. The process
  // list is rebuilt with them, so its own clocks keep running.
  for (const timer of liveTimers) clearInterval(timer);
  liveTimers = [];
  for (const source of liveSources) source.close();
  liveSources = [];
  detailView.selectedKey = key;
  const list = processListPanel(detailView.detail, key);
  detailView.listHost.replaceWith(list);
  detailView.listHost = list;
  const fresh = sessionDetailPanel(detailView.detail, key);
  detailView.rightHost.replaceWith(fresh);
  detailView.rightHost = fresh;
  // The control panel is not rebuilt here, so its activity clock is re-armed.
  if (detailView.barHost)
    liveTimers.push(setInterval(() => tickElapsedClocks(detailView.barHost), 1000));
}

/* ---------------- the experiment's pipeline, as one list of steps ----------------

   The research session, the registration, the one continuous forward/Held-out
   replay and the verdict, in the order the pipeline runs them. The listing
   summary and the experiment detail both carry the fields read here, so the
   experiment card's miniature stepper and the experiment page's process list
   are one list at two densities, and the console answers "where are we" in
   one vocabulary: `state` draws the node, `status` says it in words. */
const STEP_STATUS_LABELS = {
  pending: "待运行",
  running: "运行中",
  paused: "已暂停",
  // Research has not registered yet: the registration and the replay wait on it.
  awaiting_registration: "待定版",
  registered: "已定版",
  not_registered: "未定版",
  unrecorded: "待记录",
  replayed: "已回放",
  // The registered strategy's own code raised during the replay: recorded, with no reading.
  strategy_error: "策略报错",
  not_replayed: "不回放",
};

/* How an ending draws the 读出 node: a registered strategy with its record is
   the step done; an ending nothing judged is a terminus, and a broken worker
   wears its cross on the step that broke (researchStep, pipelineTailSteps). */
const ENDING_STEP_STATES = {
  registered_with_record: "done",
  budget_exhausted: "ended",
  environment_blocked: "ended",
  broken: "ended",
};

/* The research step: its recorded outcome once the session ended — a
   registration is the step done, anything else ended the experiment — else where the worker is,
   else how a session that ran stopped before it recorded anything. */
function researchStep(item) {
  const status = item.status || {};
  const step = { key: "research", label: STEP_LABELS.research };
  if (item.research_outcome)
    return {
      ...step,
      // The session did its work even when it delivered nothing, so an experiment it
      // ended is a terminus here rather than a failed step.
      state: item.registered_session ? "done" : "ended",
      status: OUTCOME_LABELS[item.research_outcome] || item.research_outcome,
    };
  // The worker broke before the session could record an outcome at all: this
  // is the step that broke, and the only one that wears the cross.
  if (item.ending) return { ...step, state: "failed", status: endingLabel(item) };
  if (item.worker_alive && status.session_key === "research")
    return item.state === "paused"
      ? { ...step, state: "waiting", status: STEP_STATUS_LABELS.paused }
      : { ...step, state: "running", status: STEP_STATUS_LABELS.running };
  // Terminated, or its worker lost: the session has no record and can resume,
  // so the step waits, worded in the experiment's own state.
  if (status.session_key === "research" && status.run_ref)
    return { ...step, state: "waiting", status: STATE_LABELS[item.state] || item.state };
  return { ...step, state: "pending", status: STEP_STATUS_LABELS.pending };
}

/* The registration, the continuous replay and the readout. `registered_session`
   is the listing's own fact, so neither page infers a registration from stage
   and verdict. */
function pipelineTailSteps(item) {
  const status = item.status || {};
  const researchOver = item.stage !== "research";
  const registered = item.registered_session;
  const registration = registered
    ? { state: "done", status: STEP_STATUS_LABELS.registered }
    : researchOver
      ? { state: "skipped", status: STEP_STATUS_LABELS.not_registered }
      : { state: "pending", status: STEP_STATUS_LABELS.awaiting_registration };
  // A replay the strategy's own error stopped is recorded without a reading,
  // and one the worker broke on has no record: neither is a replay done.
  const replay = item.forward
    ? item.forward.error
      ? { state: "failed", status: STEP_STATUS_LABELS.strategy_error }
      : { state: "done", status: STEP_STATUS_LABELS.replayed }
    : registered
      ? (item.ending || {}).state === "broken"
        ? { state: "failed", status: endingLabel(item) }
        : {
            state:
              item.worker_alive && status.session_key === "forward"
                ? "running"
                : "pending",
            status: STEP_STATUS_LABELS.unrecorded,
          }
      : researchOver
        ? { state: "skipped", status: STEP_STATUS_LABELS.not_replayed }
        : { state: "pending", status: STEP_STATUS_LABELS.awaiting_registration };
  // The last step is the experiment's ending, whatever ended it: the readout for
  // an experiment that got that far, the way research ended for one that did not.
  const decided = item.ending
    ? {
        state: ENDING_STEP_STATES[item.ending.state] || "ended",
        status: endingLabel(item),
      }
    : { state: "pending", status: STEP_STATUS_LABELS.unrecorded };
  return [
    { key: "registered", label: STEP_LABELS.registered, ...registration },
    { key: "forward", label: STEP_LABELS.forward, ...replay },
    { key: "heldout", label: STEP_LABELS.heldout, ...replay },
    { key: "readout", label: STEP_LABELS.readout, ...decided },
  ];
}

function pipelineSteps(item) {
  return [researchStep(item), ...pipelineTailSteps(item)];
}

/* One stepper node: the dot whose drawing is the state (a tick when done, a
   cross when failed, a dash when skipped, a pulse while running) and its
   label. The word for the state rides in the tooltip. */
function stepNode(step, ...children) {
  return el(
    "span",
    { class: `stepper-node ${step.state}`, title: `${step.label} · ${step.status}` },
    el("span", { class: "stepper-dot", "aria-hidden": "true" }),
    el("span", { class: "stepper-label" }, step.label),
    ...children,
  );
}

/* The experiment card's miniature stepper: five nodes on one rail, the step
   the experiment is on in full weight. */
function pipelineStepper(item) {
  return el(
    "div",
    { class: "stepper mini" },
    ...pipelineSteps(item).map((step) => stepNode(step)),
  );
}

/* ---------------- home page ---------------- */

/* A page render that outlives the reader's stay on that page must not
   write $main or install its poll: by then the newer page owns both. Every
   render captures the hash it was started for and stops after its fetch when
   the hash has moved. */
function navigatedAway(hash) {
  return location.hash !== hash;
}

/* The listing the home page holds: every row by id, and the digest of the
   rows that change only with their files (registry.experiment_listing). A
   poll hands the digest back and, while it still matches, receives only the
   live rows and the order, and fills in the rest from what it holds. */
let homeListing = null;

async function fetchListing() {
  const held = homeListing;
  const payload = await api(
    held ? `/api/experiments?kept=${encodeURIComponent(held.kept)}` : "/api/experiments",
  );
  if (payload.order) {
    const fresh = new Map(payload.experiments.map((row) => [row.experiment_id, row]));
    const rows = payload.order.map((id) => fresh.get(id) || held.rows.get(id));
    if (rows.some((row) => !row)) {
      homeListing = null; // out of step: the next read asks for every row
      throw new Error("listing out of step");
    }
    payload.experiments = rows;
  }
  homeListing = {
    kept: payload.kept,
    rows: new Map(payload.experiments.map((row) => [row.experiment_id, row])),
  };
  return payload;
}

async function renderHomePage() {
  const hash = location.hash;
  $main.replaceChildren(pageSkeleton("grid"));
  $topbarRight.innerHTML = "";
  homeListing = null;
  let payload;
  try {
    payload = await fetchListing();
  } catch (error) {
    if (navigatedAway(hash)) return;
    $main.innerHTML = `<div class="empty">加载失败：${escapeHtml(error.message)}</div>`;
    return;
  }
  if (navigatedAway(hash)) return;
  $topbarRight.append(
    el(
      "span",
      { class: "mode-note" },
      `并行运行 ${payload.running.length}/${payload.max_running_experiments}` +
        `（本机模型 ${payload.running_local.length}/${payload.max_running_local_experiments}）`,
    ),
    el(
      "button",
      { class: "btn primary", onclick: openCreateModal },
      "＋ 新建实验",
    ),
  );
  $main.replaceChildren(homeView(payload));
  pollTimer = pagePoll(async () => {
    if (location.hash && location.hash !== "#/" && location.hash !== "#")
      return;
    await refreshHomePage();
  }, 5000);
}

/* The server names a best experiment only when a listed strategy is labelled
   passed (registry.best_experiment). */
function bestRow(payload) {
  const best = payload.best;
  if (!best) return null;
  return (
    (payload.experiments || []).find(
      (row) => row.experiment_id === best.experiment_id,
    ) || null
  );
}

/* The best-experiment panel: the strategy the server named or, when it named
   none, one plain line saying so; nothing before the first experiment. */
function bestPanel(payload) {
  const best = bestRow(payload);
  if (best) return heroPanel(best);
  if (!(payload.experiments || []).length) return null;
  const panel = el(
    "div",
    { class: "panel", id: "hero-panel" },
    el("div", { class: "hint" }, `没有一个定版策略${ENDING_LABELS.passed}。`),
  );
  panel.__signature = "";
  return panel;
}

function homeView(payload) {
  const container = el("div", { id: "home" });
  const panel = bestPanel(payload);
  if (panel) container.append(panel, el("div", { class: "section-gap" }));
  const rows = payload.experiments || [];
  container.append(
    listHead(payload),
    el("div", { id: "remote-host" }, remoteStrip(payload.remote)),
    rows.length
      ? experimentGrid(rows)
      : el("div", { class: "empty" }, "还没有实验 —— 点右上角「新建实验」开始。"),
  );
  return container;
}

/* The experiments on the ZGCA instance that are not back here yet, as the last
   sync pass found them (webui/remote.py): read-only, one line each and no link,
   since an experiment opens here only once the sync has copied it back. Stamped
   with when the pass asked, and marked stale with the reason when the latest
   pass failed or passes have stopped; while a pass copies an ended experiment
   back, which holds off every newer pass, it says since when. Null when the
   server sends none. */
const REMOTE_STATES = {
  running: ["running_session", "运行中"],
  ended: ["completed", "已结束，正在取回"],
  interrupted: ["interrupted", "已中断"],
  pending: ["created", "待建"],
  failed: ["failed", "同步出错"],
};

function remoteStrip(remote) {
  if (!remote) return null;
  const stale =
    remote.stale === "failed"
      ? `已过时：上一遍同步（${fmtTs(remote.pass_at)}）失败：${remote.error}`
      : remote.stale === "old"
        ? "已过时：此后没有新的同步结果"
        : null;
  return el(
    "div",
    { class: "panel remote-strip" },
    panelHead(
      "在 ZGCA 实例上",
      el("span", { class: "meta-line" }, `尚未同步回本机 · 截至 ${fmtTs(remote.checked_at)}`),
    ),
    stale ? el("div", { class: "hint warn flush" }, stale) : null,
    remote.copying_since
      ? el(
          "div",
          { class: "hint flush" },
          `${fmtTs(remote.copying_since)} 起正在取回已结束的实验，取回完成之前同步不会更新这一栏`,
        )
      : null,
    ...remote.experiments.map((row) => {
      const [badge, label] = REMOTE_STATES[row.state] || ["unknown", row.state];
      return el(
        "div",
        { class: "remote-row" },
        experimentName(row.experiment_id, { link: false }),
        el("span", { class: `badge state-${badge}` }, label),
        el("span", { class: "meta-line" }, remoteFacts(row, remote.checked_at).join(" · ")),
      );
    }),
  );
}

/* What the pass learned of one experiment: the error it met, or that the
   instance has not created it yet, or its stage, the test steps of the
   validation period, the counted validate calls since the last test, the
   model calls and the spend against their limits, and how old its heartbeat
   was when the pass asked. */
function remoteFacts(row, checkedAt) {
  if (row.state === "failed") return [row.error];
  if (row.state === "pending") return ["实例上还没有建这个实验"];
  const r = row.remote || {};
  const limit = (value, fmt = String) => (Number.isFinite(value) ? fmt(value) : "—");
  const usd = (value) => `$${value.toFixed(2)}`;
  const facts = [];
  if (r.environment_stage) facts.push(ENVIRONMENT_STAGE_LABELS[r.environment_stage] || r.environment_stage);
  if (Number.isFinite(r.tests_done)) facts.push(`已测步数 ${fmtSteps(r.tests_done, limit(r.tests_total))}`);
  if (Number.isFinite(r.validates_in_step))
    facts.push(`本步 validate ${r.validates_in_step} / ${limit(r.validates_per_step)}`);
  if (Number.isFinite(r.llm_calls)) facts.push(`模型调用 ${r.llm_calls} / ${limit(r.max_llm_calls)}`);
  if (Number.isFinite(r.api_spend_usd))
    facts.push(`API 花费 ${usd(r.api_spend_usd)} / ${limit(r.max_api_spend_usd, usd)}`);
  const beat = (Date.parse(checkedAt || "") - Date.parse(r.heartbeat_at || "")) / 1000;
  if (Number.isFinite(beat)) facts.push(`同步时心跳 ${fmtAge(beat)}前`);
  return facts;
}

/* The list's heading, with a quiet way to the experiments the operator archived
   (scripts/experiments/archive_experiment.py), which the list leaves out. */
function listHead(payload) {
  const archived = payload.archived || 0;
  return el(
    "div",
    { class: "page-head" },
    el("h2", {}, "实验列表"),
    archived
      ? el("a", { class: "archived-link", href: "#/archived" }, `已归档 ${archived} 条`)
      : null,
  );
}

/* The grid is rebuilt on every poll; the hero only when what it shows
   changed, so its curve and its Paper roster are not re-fetched and redrawn
   every five seconds. */
async function refreshHomePage() {
  const payload = await fetchListing();
  const home = document.getElementById("home");
  const grid = home && home.querySelector(".grid");
  const hero = document.getElementById("hero-panel");
  const best = bestRow(payload);
  const signature = best ? heroSignature(best) : "";
  if (!home || !grid || (hero ? hero.__signature : "") !== signature) {
    if (home) home.replaceWith(homeView(payload));
    return;
  }
  home.querySelector(".page-head").replaceWith(listHead(payload));
  const strip = remoteStrip(payload.remote);
  home.querySelector("#remote-host").replaceChildren(...(strip ? [strip] : []));
  grid.replaceWith(experimentGrid(payload.experiments || []));
}

/* The archived experiments, read once: none of them runs, so nothing here moves
   until the operator archives or restores one. */
async function renderArchivedPage() {
  const hash = location.hash;
  $main.replaceChildren(pageSkeleton("grid"));
  $topbarRight.innerHTML = "";
  let payload;
  try {
    payload = await api("/api/experiments?archived=1");
  } catch (error) {
    if (navigatedAway(hash)) return;
    $main.innerHTML = `<div class="empty">加载失败：${escapeHtml(error.message)}</div>`;
    return;
  }
  if (navigatedAway(hash)) return;
  const rows = payload.experiments || [];
  $main.replaceChildren(
    el(
      "div",
      {},
      el(
        "div",
        { class: "page-head" },
        el("h2", {}, el("a", { class: "exp-back", href: "#/" }, "← 实验"), "已归档实验"),
      ),
      rows.length
        ? experimentGrid(rows, { archived: true })
        : el("div", { class: "empty" }, "没有已归档的实验。"),
    ),
  );
}

function heroSignature(item) {
  return [
    item.experiment_id,
    item.state,
    (item.ending || {}).state,
    item.research_result,
    (item.forward || {}).result,
  ].join("|");
}

function experimentGrid(rows, options = {}) {
  return el("div", { class: "grid" }, ...rows.map((row) => experimentCard(row, options)));
}

/* The ending as the console words it: its state, except that a registered
   strategy with its readout reads as passed or failed by the server's pass
   reading; one the server did not find passed (or read at all) is failed. */
function endingKey(item) {
  const state = ((item || {}).ending || {}).state || "";
  if (state !== "registered_with_record") return state;
  return ((item.forward || {}).pass_reading || {}).passed === true ? "passed" : "failed";
}

function endingLabel(item) {
  const key = endingKey(item);
  return ENDING_LABELS[key] || key;
}

/* What a registered strategy's label read, one line each: the rule, then per
   period the account's and the index's return, the period's mean cash share
   and the two drawdowns against their limits, with the first condition that
   period failed. A figure the record does not carry is a dash. */
function passLabelLines(item) {
  const forward = item.forward || {};
  const periods = (forward.pass_reading || {}).periods || {};
  const signed = (value) => `${value > 0 ? "+" : ""}${fmtPct(value)}`;
  return [
    `${PASS_RULE}写作${ENDING_LABELS.passed}，否则${ENDING_LABELS.failed}`,
    ...Object.entries(periods).map(([name, p]) => {
      const conditions = p.conditions || {};
      const failed = Object.keys(conditions).find((key) => conditions[key] !== true);
      return (
        `${PASS_PERIODS[name] || name}：账户 ${signed(p.account_return)}，基准指数 ${signed(p.index_return)}，` +
        `平均现金占比 ${fmtCashShare(cashShare(forward, name))}，` +
        `回撤 ${fmtPct(p.max_drawdown)}（上限 ${fmtPct(p.max_drawdown_limit)}），主动回撤 ${fmtPct(p.active_max_drawdown)}（上限 ${fmtPct(p.active_max_drawdown_limit)}）` +
        (failed ? `；未过：${PASS_FAILURES[failed] || failed}` : "")
      );
    }),
  ].join("\n");
}

/* The ending as one badge; null while the experiment can still run. A
   registered strategy's tooltip says first what its label read. */
function endingBadge(item) {
  const ending = item.ending;
  if (!ending || !ending.state) return null;
  const key = endingKey(item);
  const reads = ending.state === "registered_with_record" ? passLabelLines(item) : null;
  return el(
    "span",
    { class: `badge ending-${key}`, title: [reads, ending.reason].filter(Boolean).join("\n") || null },
    endingLabel(item),
  );
}

/* The one badge an experiment wears: how it ended once it has, else where it is. */
function experimentBadge(item) {
  return item.ending ? endingBadge(item) : stateBadge(item.state);
}

/* The ending's reason, one quiet line. The homepage cards wear the badge alone
   and keep the reason in its tooltip, so the grid stays scannable; the sentence
   itself belongs to the experiment page — its header and 读出. */
function endingReason(item) {
  const reason = (item.ending || {}).reason;
  return reason ? el("div", { class: "ending-reason" }, reason) : null;
}

/* What the operator has to look at on this experiment (webui/registry.py
   experiment_attention): an experiment the host ended on the environment, or an unresolved
   issue report of an experiment that can still run. One flagged line on the card. */
function attentionLine(item) {
  const reason = (item.attention || {}).reason;
  return reason ? el("div", { class: "attention" }, `需关注 · ${reason}`) : null;
}

/* A long experiment id must not reflow the heading: the name takes one
   elastic column and truncates, the badges keep their own column, so every
   card's badges line up on the same edge. The full id stays in the tooltip. */
function experimentName(experimentId, { link = true } = {}) {
  const attrs = { class: "exp-name", title: experimentId };
  return link
    ? el("a", { ...attrs, href: `#/exp/${encodeURIComponent(experimentId)}` }, experimentId)
    : el("span", attrs, experimentId);
}

function experimentBadges(...badges) {
  return el("span", { class: "exp-badges" }, ...badges.filter(Boolean));
}

/* A slice's account and its benchmark as two tiles, each one figure, and
   beside them the period's mean cash share (不可用 when the stored result
   cannot state it); none when the slice carries no reading. */
function accountTiles(name, slice, cash) {
  const raw = (slice || {}).raw_readings || {};
  const tiles = presentTiles([
    { label: `${name}账户`, value: raw.strategy_return, fmt: fmtPct, signed: true, title: HOLDER_TITLE },
    { label: `${name}基准`, value: raw.benchmark_return, fmt: fmtPct, signed: true, title: HOLDER_TITLE },
  ]);
  return tiles.length
    ? [...tiles, { label: `${name}平均现金占比`, value: fmtCashShare(cash), cls: "", title: CASH_SHARE_TITLE }]
    : tiles;
}

function fmtPValue(value) {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

function fmtSignificant(value) {
  return value === true ? "是" : value === false ? "否" : "—";
}

/* An annualised share with its unit; a dash alone where the record states none. */
function fmtPctPerYear(value) {
  const text = fmtPct(value);
  return text === "—" ? text : `${text}/年`;
}

/* How far the experiment has walked through its validation period: the steps
   its validation record holds (none before the first test) out of the steps
   the period tiles into (`validation_steps`). The one figure the card shows as
   done over total, because the progress is the figure. */
function fmtSteps(steps, total) {
  return `${steps ?? 0} / ${total}`;
}

/* The experiment's progress and whatever evidence it already has, six figures
   in one block: the validation record so far -- its steps out of the
   validation period's, the residual IR over them, its p-value and the
   candidate changes -- then the forward lower bound and the Held-out slice's
   residual IR. A figure not read yet (the replay still to come, or a record
   the test could not read) is a dash, so every card holds the same six; the
   steps read 0 of the total before the first test. Never a research-period
   number: nothing in sample ranks or reads as evidence here. */
function evidenceTiles(item) {
  const record = item.record || {};
  const forward = item.forward || {};
  const lower = ((forward.readout || {}).forward || {}).lower_bound;
  const heldout = ((forward.slices || {}).heldout || {}).residual_reading || {};
  const tiles = [
    {
      label: "已测步数",
      value: fmtSteps(record.steps, item.validation_steps),
      fmt: String,
      title: "验证期进度：验证记录里已记入的步数 / 验证期按步长切成的总步数",
    },
    { label: "记录残差 IR", value: record.residual_information_ratio, fmt: fmtSharpe, signed: true, title: RECORD_IR_TITLE },
    { label: "p 值", value: record.p_value, fmt: fmtPValue, title: P_VALUE_TITLE },
    { label: "换候选", value: record.candidate_changes, fmt: String, title: "相邻两步候选不同的次数；只记录，不作目标" },
    { label: "前推下界", value: lower, fmt: fmtPct, signed: true, title: LOWER_BOUND_TITLE },
    {
      label: "Held-out 残差 IR",
      value: heldout.residual_information_ratio,
      fmt: fmtSharpe,
      signed: true,
      title: "Held-out 段主动序列对市场、规模、价值与低换手因子腿回归的残差 IR（此前存下的读数只有前三条）；只报告，不作判定",
    },
  ];
  return statTilesRow(
    tiles.map((spec) => ({
      label: spec.label,
      value: spec.value === null || spec.value === undefined ? "—" : spec.fmt(spec.value),
      cls: spec.signed ? signCls(spec.value) : "",
      title: spec.title,
    })),
  );
}

/* The Forward and Held-out slices the forward record holds, as the holder
   reads them: his account and the benchmark first, then the account against
   the random baseline, then the active IR. Every tile is one figure: the
   account and its benchmark sit side by side, never joined into one value.
   Null for a replay the strategy's own error stopped before any slice. */
function forwardTiles(item) {
  const forward = item.forward || {};
  const slices = forward.slices || {};
  const f = slices.forward || {};
  const tiles = [
    ...accountTiles("前推", f, cashShare(forward, "forward")),
    ...presentTiles([
      {
        label: "前推对随机对照",
        value: (f.raw_readings || {}).plain_selection,
        fmt: fmtPct,
        signed: true,
        title: PLAIN_SELECTION_TITLE,
      },
      {
        label: "前推主动 IR",
        value: f.information_ratio,
        fmt: fmtSharpe,
        signed: true,
        title: IR_TITLE,
      },
    ]),
    ...accountTiles("Held-out ", slices.heldout, cashShare(forward, "heldout")),
  ];
  return tiles.length ? statTilesRow(tiles) : null;
}

/* The experiment's curve on its card, fetched when the card comes near the screen.
   The node is kept by id across the five-second grid rebuild, so the curve is
   neither refetched nor redrawn while the page sits open; it is rebuilt when
   the results it joins change. */
function cardEquityNode(item) {
  const key = [item.research_result, (item.forward || {}).result].filter(Boolean).join("|");
  if (!key) return null;
  const id = `equity-card-${item.experiment_id}`;
  const existing = document.getElementById(id);
  if (existing && existing.dataset.result === key) return existing;
  const host = experimentEquityHost(item, { width: 420, height: 130, mini: true, lazy: true });
  host.id = id;
  host.dataset.result = key;
  return host;
}

/* Name and badges, then the stepper, the live activity, the budget, the
   evidence and the curve — each only when the experiment has it. A card shows every
   figure as one labelled value: no fraction, no figure against its limit or
   threshold (those are the experiment page's). The grid is rebuilt every
   poll, so the activity clock needs no ticker. An archived experiment (the archived
   page's cards) offers no 恢复运行: the console never starts it again. */
function experimentCard(item, { archived = false } = {}) {
  const readable = item.state !== "unreadable";
  const card = el(
    "div",
    {
      class: "card clickable",
      onclick: () => {
        location.hash = `#/exp/${encodeURIComponent(item.experiment_id)}`;
      },
    },
    el(
      "h3",
      { title: `创建 ${fmtTs(item.created_at)}` },
      experimentName(item.experiment_id),
      experimentBadges(experimentBadge(item)),
    ),
    item.error ? el("div", { class: "meta-line" }, item.error) : null,
    attentionLine(item),
    readable ? pipelineStepper(item) : null,
    readable && item.worker_alive
      ? activityNode(item.status, { className: "activity meta-line", fraction: false })
      : null,
    readable ? budgetBars(item.budget_used, item.budget, { mini: true }) : null,
    readable ? evidenceTiles(item) : null,
    readable ? cardEquityNode(item) : null,
  );
  const actions = el("div", { class: "actions" });
  if (!archived && item.kind === "hitl" && item.resumable) {
    actions.append(
      el(
        "button",
        {
          class: "btn small primary",
          onclick: async (event) => {
            event.stopPropagation();
            try {
              await api(
                `/api/experiments/${encodeURIComponent(item.experiment_id)}/control`,
                { method: "POST", body: JSON.stringify({ action: "resume" }) },
              );
              toast("已请求恢复运行");
              refreshHomePage();
            } catch (error) {
              toast(`恢复失败：${error.message}`, true);
            }
          },
        },
        "恢复运行",
      ),
    );
  }
  if (!item.worker_alive) {
    actions.append(
      el(
        "button",
        {
          class: "btn small danger",
          onclick: (event) => {
            event.stopPropagation();
            confirmDeleteExperiment(item.experiment_id);
          },
        },
        "删除",
      ),
    );
  }
  if (actions.children.length) card.append(actions);
  return card;
}

/* The best experiment (`registry.best_experiment`): of the strategies labelled
   passed, the one whose readout states the highest forward lower bound, with its badge, its
   Forward and Held-out tiles, its curve, and the Paper handoff the 读出 view
   offers -- the account it has, or a button that opens one within the cap the
   server enforces. Only an experiment the server named reaches here. */
function heroPanel(item) {
  const panel = el(
    "div",
    { class: "panel hero", id: "hero-panel" },
    el(
      "div",
      { class: "panel-head" },
      el(
        "h3",
        { class: "hero-title" },
        el("span", { "aria-hidden": "true", title: `最佳实验：${ENDING_LABELS.passed}的定版策略中前推主动超额下界最高的一个` }, "🏆"),
        experimentName(item.experiment_id),
      ),
      experimentBadge(item),
    ),
    forwardTiles(item),
  );
  panel.__signature = heroSignature(item);
  const curve = experimentEquityHost(item, { width: 980, height: 240, ddH: 90 });
  if (curve) panel.append(el("div", { class: "section-gap" }, curve));
  panel.append(paperHandoff(item));
  return panel;
}

function confirmDeleteBook(bookId) {
  showModal(
    "删除模拟账户",
    el("p", {}, `此操作会永久删除模拟账户 ${bookId} 及其订单和缓存，不可恢复。`),
    [
      el("button", { class: "btn", onclick: closeModal }, "取消"),
      el(
        "button",
        {
          class: "btn danger",
          onclick: async () => {
            try {
              await api(`/api/trading/${PAPER_ENV}/books/${encodeURIComponent(bookId)}`, {
                method: "DELETE",
              });
              toast("已删除");
              closeModal();
              // The card sits on the overview, so the hash does not move and
              // no route() runs: read the overview again in place.
              await tradingView?.refresh();
            } catch (error) {
              toast(error.message, true);
            }
          },
        },
        "删除",
      ),
    ],
  );
}

function confirmDeleteExperiment(experimentId) {
  const input = el("input", { type: "text", placeholder: experimentId });
  showModal(
    "删除实验",
    el(
      "div",
      {},
      el(
        "p",
        {},
        `此操作会永久删除 experiments/${experimentId}/ 目录（含账本、定版策略与全部运行产物），不可恢复。`,
      ),
      el("p", {}, "输入实验名以确认："),
      el("div", { class: "field" }, input),
    ),
    [
      el("button", { class: "btn", onclick: closeModal }, "取消"),
      el(
        "button",
        {
          class: "btn danger",
          onclick: async () => {
            if (input.value !== experimentId) {
              toast("实验名不匹配", true);
              return;
            }
            try {
              await api(
                `/api/experiments/${encodeURIComponent(experimentId)}?confirm=${encodeURIComponent(experimentId)}`,
                { method: "DELETE" },
              );
              toast("已删除");
              closeModal();
              if (location.hash === "#/") renderHomePage();
              else location.hash = "#/";
            } catch (error) {
              toast(`删除失败：${error.message}`, true);
            }
          },
        },
        "确认删除",
      ),
    ],
  );
}

/* ---------------- create modal ---------------- */

async function openCreateModal() {
  let schema;
  try {
    schema = await api("/api/parameter-schema");
  } catch (error) {
    toast(error.message, true);
    return;
  }
  const inputs = new Map();
  const body = el("div", {});
  // Validation errors surface at the TOP of the (scrollable) modal body.
  const errorBox = el("div", {});
  body.append(errorBox);
  for (const group of schema.groups) {
    const basic = group.fields.filter((field) => !field.advanced);
    const advanced = group.fields.filter((field) => field.advanced);
    if (!basic.length && !advanced.length) continue;
    const section = el(
      "div",
      { class: "form-group" },
      el("h4", {}, group.name),
    );
    if (basic.length) section.append(fieldGrid(basic, inputs));
    if (advanced.length) {
      section.append(
        el(
          "details",
          { class: "advanced" },
          el("summary", {}, `高级参数（${advanced.length}）`),
          fieldGrid(advanced, inputs),
        ),
      );
    }
    body.append(section);
  }
  bindMandateDefaults(schema.acceptance_defaults, inputs);
  showModal("新建实验", body, [
    el("button", { class: "btn", onclick: closeModal }, "取消"),
    el(
      "button",
      {
        class: "btn primary",
        onclick: async (event) => {
          const params = collectParams(inputs);
          event.target.disabled = true;
          try {
            const created = await api("/api/experiments", {
              method: "POST",
              body: JSON.stringify({ params }),
            });
            toast(`实验 ${created.experiment_id} 已创建并启动`);
            closeModal();
            location.hash = `#/exp/${encodeURIComponent(created.experiment_id)}`;
          } catch (error) {
            errorBox.innerHTML = "";
            errorBox.append(
              el("div", { class: "form-error" }, `创建失败：${error.message}`),
            );
            const scroller = errorBox.closest(".body");
            if (scroller) scroller.scrollTop = 0;
          } finally {
            event.target.disabled = false;
          }
        },
      },
      "创建并启动",
    ),
  ]);
}

/* The tracking mandate is a manual setting: filling the tracking-error cap
   turns it on, and the beta band then shows 0.85 / 1.15 as placeholders.
   Drawdown placeholders stay 0.45 / 0.30 and do not jump with the cap.
   A field holding a value is marked as overriding its default. Nothing
   here reads the account's capital. */
function bindMandateDefaults(rule, inputs) {
  const cap = inputs.get("tracking_error_cap");
  if (!rule || !cap) return;
  const bound = [...inputs.values()].filter((entry) => entry.field.mandate_paired);
  const refresh = () => {
    const mandated = cap.input.value.trim() !== "";
    const defaults = mandated ? rule.mandated : rule.unmandated;
    for (const { field, input } of bound) {
      const value = defaults[field.key];
      input.placeholder =
        value === null || value === undefined
          ? "需先填跟踪误差上限"
          : `留空：${value}`;
      input.classList.toggle("overridden", input.value !== "");
    }
  };
  cap.input.addEventListener("input", refresh);
  for (const { input } of bound) input.addEventListener("input", refresh);
  refresh();
}

function fieldGrid(fields, inputs) {
  const grid = el("div", { class: "form-grid" });
  for (const field of fields) grid.append(fieldNode(field, inputs));
  return grid;
}

function fieldNode(field, inputs) {
  const wrap = el("div", { class: "field" });
  if (field.key === "gpu_count") wrap.classList.add("field-wide", "gpu-field");
  if (field.wide === true) wrap.classList.add("field-wide");
  // multi defaults to a full row (long chip lists); "wide": false opts a short
  // chip group into a normal grid cell so it can share a row (e.g. 板块范围).
  if (field.type === "multi" && field.wide !== false)
    wrap.classList.add("field-wide");
  const labelText = field.required ? `${field.label} *` : field.label;
  if (field.type === "bool") {
    const input = el("input", { type: "checkbox" });
    input.checked = Boolean(field.default);
    inputs.set(field.key, { field, input });
    wrap.className = "field checkbox";
    wrap.append(
      input,
      el(
        "div",
        {},
        el("label", {}, labelText),
        el("div", { class: "help" }, field.help || ""),
      ),
    );
    return wrap;
  }
  wrap.append(el("label", {}, labelText));
  let input;
  if (field.type === "choice") {
    input = el(
      "select",
      {},
      ...field.choices.map((choice) => {
        const option = el(
          "option",
          { value: choice },
          (field.choice_labels || {})[choice] || choice,
        );
        if (choice === field.default) option.selected = true;
        return option;
      }),
    );
  } else if (field.type === "multi") {
    // Checkbox group: multi-selects require ctrl-click and mis-toggle easily.
    const boxes = field.choices.map((choice) => {
      const box = el("input", { type: "checkbox", value: choice });
      box.checked = (field.default || []).includes(choice);
      return box;
    });
    // Chip text prefers the Chinese display label; the raw API name stays on
    // the tooltip for cross-referencing docs/data contracts.
    const groupNode = el(
      "div",
      { class: "check-group" },
      ...boxes.map((box, index) => {
        const choice = field.choices[index];
        const label = (field.choice_labels || {})[choice];
        return el(
          "label",
          { class: "check-item", title: label ? choice : "" },
          box,
          label || choice,
        );
      }),
    );
    inputs.set(field.key, {
      field,
      getValue: () =>
        boxes.filter((box) => box.checked).map((box) => box.value),
    });
    wrap.append(groupNode, el("div", { class: "help" }, field.help || ""));
    return wrap;
  } else if (field.type === "text") {
    input = el("textarea", { rows: "3" });
    input.value = field.default ?? "";
  } else {
    input = el("input", {
      type:
        field.type === "int" || field.type === "float"
          ? "number"
          : field.type === "time"
            ? "time"
            : "text",
    });
    if (field.type === "float") input.setAttribute("step", "any");
    if (field.min !== undefined) input.setAttribute("min", String(field.min));
    if (field.max !== undefined) input.setAttribute("max", String(field.max));
    input.value = field.default ?? "";
    if (field.optional) input.placeholder = field.placeholder || "留空使用默认";
    if (field.type === "int" || field.type === "float") {
      // Focused number inputs change value on mouse wheel (browser default) —
      // an easy silent mis-edit while scrolling the form. Block the spin but
      // keep page scrolling (unfocused inputs ignore wheel anyway).
      input.addEventListener(
        "wheel",
        (event) => {
          if (document.activeElement === input) event.preventDefault();
        },
        { passive: false },
      );
    }
    if (field.type === "int") {
      // Native WebKit spinners are hidden (unstylable); draw our own steppers.
      const step = (direction) => {
        if (direction > 0) input.stepUp();
        else input.stepDown();
        input.dispatchEvent(new Event("change", { bubbles: true }));
      };
      const host = el(
        "div",
        { class: "number-input" },
        input,
        el(
          "div",
          { class: "spin-col" },
          el(
            "button",
            {
              type: "button",
              class: "spin",
              tabindex: "-1",
              onclick: () => step(1),
            },
            "▲",
          ),
          el(
            "button",
            {
              type: "button",
              class: "spin",
              tabindex: "-1",
              onclick: () => step(-1),
            },
            "▼",
          ),
        ),
      );
      inputs.set(field.key, { field, input });
      wrap.append(host, el("div", { class: "help" }, field.help || ""));
      if (field.key === "gpu_count") {
        const gpuStatus = el(
          "div",
          { class: "gpu-status" },
          el("span", { class: "help" }, "正在读取当前 GPU 状态…"),
        );
        wrap.append(gpuStatus);
        api("/api/gpus")
          .then((payload) => {
            const gpus = payload.gpus || [];
            if (!gpus.length) {
              gpuStatus.replaceChildren(
                el(
                  "span",
                  { class: "help" },
                  `当前无可用 GPU 信息${payload.error ? `：${payload.error}` : ""}`,
                ),
              );
              return;
            }
            gpuStatus.replaceChildren(
              ...gpus.map((gpu) =>
                el(
                  "div",
                  { class: "gpu-status-item" },
                  el("strong", {}, `GPU ${gpu.index}`),
                  el(
                    "span",
                    {},
                    `空闲 ${(gpu.memory_free_mib / 1024).toFixed(1)} / ${(gpu.memory_total_mib / 1024).toFixed(1)} GiB`,
                  ),
                ),
              ),
            );
            input.max = String(Math.min(Number(field.max || 4), gpus.length));
          })
          .catch((error) => {
            gpuStatus.replaceChildren(
              el(
                "span",
                { class: "help" },
                `GPU 状态读取失败：${error.message}`,
              ),
            );
          });
      }
      return wrap;
    }
  }
  inputs.set(field.key, { field, input });
  wrap.append(input, el("div", { class: "help" }, field.help || ""));
  return wrap;
}

function collectParams(inputs) {
  const params = {};
  for (const [key, entry] of inputs.entries()) {
    const { field, input } = entry;
    let value;
    if (entry.getValue) value = entry.getValue();
    else if (field.type === "bool") value = input.checked;
    else value = input.value;
    if (field.type === "int" || field.type === "float") {
      if (value === "" || value === null) {
        if (field.optional) continue;
        value = field.default;
      } else
        value = field.type === "int" ? parseInt(value, 10) : parseFloat(value);
      if (Number.isNaN(value)) continue;
    }
    if (typeof value === "string") value = value.trim();
    if (value === "" && !field.required) {
      if (field.default === null || field.default === undefined) continue;
      value = field.default;
    }
    if (
      JSON.stringify(value) === JSON.stringify(field.default) &&
      !field.required
    )
      continue;
    params[key] = value;
  }
  return params;
}

/* ---------------- modal helpers ---------------- */

/* One modal at a time, over a page that cannot scroll behind it: the close
   button, a click on the backdrop and Escape all close it. */
function showModal(title, body, footerButtons, modalClass = "") {
  closeModal();
  const mask = el("div", {
    class: "modal-mask",
    onclick: (event) => {
      if (event.target === mask) closeModal();
    },
  });
  mask.append(
    el(
      "div",
      { class: `modal${modalClass ? ` ${modalClass}` : ""}` },
      el(
        "header",
        {},
        el("h3", {}, title),
        el("button", { class: "btn small", onclick: closeModal }, "✕"),
      ),
      el("div", { class: "body" }, body),
      el("footer", {}, ...footerButtons),
    ),
  );
  $modalRoot.append(mask);
  document.body.classList.add("modal-open");
  document.addEventListener("keydown", modalEscape);
}

function modalEscape(event) {
  if (event.key === "Escape") closeModal();
}

function closeModal() {
  $modalRoot.innerHTML = "";
  document.body.classList.remove("modal-open");
  document.removeEventListener("keydown", modalEscape);
}

/* ---------------- detail page ---------------- */

let detailView = null; // {experimentId, detail, listHost, rightHost, barHost, selectedKey}

/* The experiment the hash names, if it names one: a step switch inside the
   experiment keeps it, so a render or poll of that experiment goes on. */
function hashExperimentId() {
  const match = location.hash.match(/^#\/exp\/([^/]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

async function renderDetailPage(experimentId, selectedKey) {
  $main.replaceChildren(pageSkeleton("split"));
  $topbarRight.innerHTML = "";
  let detail;
  try {
    detail = await api(`/api/experiments/${encodeURIComponent(experimentId)}`);
  } catch (error) {
    if (hashExperimentId() !== experimentId) return;
    $main.innerHTML = `<div class="empty">加载失败：${escapeHtml(error.message)}</div>`;
    return;
  }
  if (hashExperimentId() !== experimentId) return;
  const status = detail.status || {};
  const rows = processRows(detail);
  if (!selectedKey || !rows.some((row) => row.key === selectedKey))
    selectedKey = defaultStepKey(detail, rows);
  const archived = detail.archived;
  const head = el(
    "div",
    { class: "page-head" },
    el(
      "h2",
      {},
      archived
        ? el("a", { class: "exp-back", href: "#/archived" }, "← 已归档")
        : el("a", { class: "exp-back", href: "#/" }, "← 实验"),
      experimentName(detail.experiment_id, { link: false }),
      experimentBadges(
        experimentBadge(detail),
        archived
          ? el(
              "span",
              {
                class: "badge state-stopped",
                title: `${fmtTs(archived.archived_at)} 归档：${archived.reason || ""}`,
              },
              "已归档",
            )
          : null,
      ),
    ),
  );
  // Progress, the current stage and the run's own error ride on the control
  // row; the head keeps the ending's one-line reason, and the error of an
  // experiment too broken to have a control row at all.
  const errors = [
    detail.state === "unreadable" && detail.error ? detail.error : null,
  ].filter(Boolean);
  if (detail.params && Object.keys(detail.params).length)
    head.append(
      el(
        "button",
        { class: "btn small", onclick: () => openParamsModal(detail) },
        "创建参数",
      ),
    );
  const reason = endingReason(detail);
  if (reason) head.append(reason);
  if (errors.length) head.append(el("div", { class: "sub" }, errors.join(" ｜ ")));
  const container = el("div", {}, head);
  let barHost = null;
  if (detail.kind === "hitl") {
    // The state, what the worker is doing, the budget and the controls that
    // act on it; where the experiment is, step by step, is the process list's job.
    barHost = controlPanel(detail);
    container.append(barHost);
  }
  // Creation-time context, one line high: it frames what follows without
  // pushing the live content down.
  container.append(mountedMemoryPanel(detail));
  const layout = el("div", { class: "detail section-gap" });
  detailView = {
    experimentId,
    detail,
    listHost: null,
    rightHost: null,
    barHost,
    selectedKey,
  };
  const listHost = processListPanel(detail, selectedKey);
  const rightHost = sessionDetailPanel(detail, selectedKey);
  detailView.listHost = listHost;
  detailView.rightHost = rightHost;
  layout.append(listHost, rightHost);
  container.append(layout);
  $main.replaceChildren(container);
  if (barHost)
    liveTimers.push(setInterval(() => tickElapsedClocks(barHost), 1000));
  pollTimer = pagePoll(async () => {
    if (hashExperimentId() !== experimentId) return;
    const fresh = await api(
      `/api/experiments/${encodeURIComponent(experimentId)}/status`,
    );
    if (hashExperimentId() !== experimentId) return;
    const raw = fresh.status || {};
    // A state change, a new session or a new run rebuilds the page; stage
    // flips inside one run update the control panel in place (the live
    // panels poll status themselves). A Validation or a test step the
    // session recorded since the page was read (a moved revision) re-reads
    // the experiment in place.
    if (
      fresh.state !== detail.state ||
      String(raw.session_key || "") !== String(status.session_key || "") ||
      String(raw.run_ref || "") !== String(status.run_ref || "")
    )
      route(true);
    else if (detailView && fresh.revision !== detailView.detail.revision)
      await rereadDetail();
    else if (detailView && detailView.barHost)
      detailView.barHost.__follow(fresh);
  }, 4000);
}

/* The experiment page's process list: the research session, then the registration,
   the continuous replay and the readout, each carrying what it left behind —
   a figure, a date span or a live stage. `filled` says whether the step has a
   right-pane detail yet. */
function processRows(detail) {
  const session = (detail.sessions || []).find((entry) => entry.kind === "research");
  const record = (session || {}).record;
  const research = researchStep(detail);
  const live = research.state === "running" || research.state === "waiting";
  // The validation record so far, as the ledger holds it.
  const rolling = detail.record;
  const replay =
    ((detail.sessions || []).find((entry) => entry.kind === "forward") || {})
      .replay || {};
  const registered = detail.registered;
  const note = {
    research: rolling
      ? el(
          "span",
          { title: RECORD_IR_TITLE },
          `${fmtSteps(rolling.steps, detail.validation_steps)} 步 · 记录残差 IR ${fmtSharpe(rolling.residual_information_ratio)} · p ${fmtPValue(rolling.p_value)}`,
        )
      : record
        ? `验证 ${record.validations.length} 次 · 尚无 test`
        : null,
    registered: registered ? `${fmtPct(registered.plain_excess)} · IR ${fmtSharpe(registered.information_ratio)}` : null,
    forward: replaySpanBar(replay, "forward", { mini: true, pending: !detail.forward }),
    heldout: replaySpanBar(replay, "heldout", { mini: true, pending: !detail.forward }),
    readout: null,
  };
  const filled = {
    research: Boolean(record) || live,
    registered: Boolean(registered),
    forward: Boolean(detail.registered || detail.forward),
    heldout: Boolean(detail.forward),
    readout: Boolean((detail.verdict || {}).status),
  };
  return pipelineSteps(detail).map((step) => ({
    ...step,
    session: step.key === "research" ? session : null,
    note: step.state === "skipped" ? null : note[step.key],
    filled: filled[step.key],
  }));
}

/* Where the reader lands: the session running right now, else the last step of
   the pipeline that has something to show. */
function defaultStepKey(detail, rows) {
  const status = detail.status || {};
  if (detail.worker_alive && status.session_key) {
    const live = rows.find((row) => row.key === status.session_key);
    if (live) return live.key;
  }
  const filled = rows.filter((row) => row.filled);
  return (filled[filled.length - 1] || rows[0] || {}).key;
}

/* The stepper at full size: one row per step on a vertical rail, the state
   drawn on the node, the status word beside the label and the step's own
   note under them. A row opens its step in the right pane. */
function processListPanel(detail, selectedKey) {
  const rows = processRows(detail).map((row) => {
    const status = row.session
      ? sessionDurationNode(detail, row.session, row.status, "stepper-status")
      : el("span", { class: "stepper-status" }, row.status);
    return el(
      "div",
      {
        class: `stepper-row ${row.state}${row.key === selectedKey ? " selected" : ""}`,
        "data-key": row.key,
        onclick: () => {
          location.hash = `#/exp/${encodeURIComponent(detail.experiment_id)}/${stepKeyToUrl(row.key)}`;
        },
      },
      el("span", { class: "stepper-rail", "aria-hidden": "true" }),
      el("span", { class: "stepper-dot", "aria-hidden": "true" }),
      el("span", { class: "stepper-label" }, row.label),
      status,
      row.note ? el("span", { class: "stepper-note" }, row.note) : null,
    );
  });
  return el(
    "div",
    { class: "panel" },
    el("h4", {}, "实验流程"),
    el("div", { class: "stepper vertical" }, ...rows),
  );
}

// One row per statistic of the forward and Held-out slices (verdict.py). A row
// whose name states a parameter reads it from the slice's own `parameters`.
// The holder's readings lead: account, benchmark, the raw excess between them,
// the random baseline and the plain selection against it, then the active series the
// gates grade and its market loading.
const SLICE_ROWS = [
  ["strategy_return", "账户收益", fmtPct, true, HOLDER_TITLE],
  ["benchmark_return", "基准收益", fmtPct, true],
  ["raw_excess", "原始超额（账户 − 基准）", fmtPct, true],
  ["baseline_return", "随机对照组合收益", fmtPct, true, BASELINE_RETURN_TITLE],
  ["plain_selection", "对随机对照（账户 − 对照组合）", fmtPct, true, PLAIN_SELECTION_TITLE],
  ["market_beta", "主动市场 β（对随机对照）", fmtSharpe, true, ACTIVE_BETA_TITLE],
  ["plain_excess", "主动超额（年化）", fmtPct, true, EXCESS_TITLE],
  ["days", "交易日", String],
  ["information_ratio", "主动 IR", fmtSharpe, true, IR_TITLE],
  ["residual_information_ratio", "残差 IR（因子腿）", fmtSharpe, true],
  ["significant", "达标", fmtSignificant, false, SIGNIFICANT_TITLE],
  ["lower_bound", (t) => `${fmtPct(t.forward_confidence, 0)} 下界`, fmtPct, true, LOWER_BOUND_TITLE],
  ["max_drawdown", "最大回撤", fmtPct],
  ["active_max_drawdown", "主动回撤", fmtPct],
  ["excess_at_cost_stress", (t) => `滑点 ×${t.cost_stress_multiplier ?? "—"} 后超额`, fmtPct, true],
  ["round_trips", "往返交易数", String],
  ["mean_gross", "平均仓位", fmtPct],
];

// The statistics each stage view lists of its own slice.
const HOLDER_STAT_FIELDS = [
  "strategy_return",
  "benchmark_return",
  "raw_excess",
  "baseline_return",
  "plain_selection",
  "market_beta",
  "plain_excess",
];
const FORWARD_STAT_FIELDS = [
  ...HOLDER_STAT_FIELDS,
  "days",
  "information_ratio",
  "residual_information_ratio",
  "significant",
  "lower_bound",
  "max_drawdown",
  "active_max_drawdown",
  "excess_at_cost_stress",
  "round_trips",
  "mean_gross",
];
const HELDOUT_STAT_FIELDS = [
  ...HOLDER_STAT_FIELDS,
  "days",
  "information_ratio",
  "residual_information_ratio",
  "significant",
  "max_drawdown",
  "active_max_drawdown",
  "mean_gross",
];

/* One slice's statistics, the rows it carries only. Null before the record.
   The holder's readings sit in the slice's `raw_readings` block and are read
   as rows of the same table. */
function sliceStats(slice, fields) {
  if (!slice) return null;
  // The slice states what its readings were taken at.
  const t = slice.parameters || {};
  const values = {
    ...slice,
    ...(slice.raw_readings || {}),
    residual_information_ratio: (slice.residual_reading || {}).residual_information_ratio,
    significant: (slice.residual_reading || {}).significant,
  };
  const rows = SLICE_ROWS.filter(
    ([field]) => fields.includes(field) && values[field] !== null && values[field] !== undefined,
  );
  if (!rows.length) return null;
  return dataTable(
    [{ label: "" }, { label: "", num: true }],
    rows.map(([field, label, fmt, signed, title]) => [
      { value: typeof label === "function" ? label(t) : label, title: title || null },
      { value: fmt(values[field]), cls: signed ? signCls(values[field]) : "" },
    ]),
    { fit: true, box: "section-gap" },
  );
}

/* A slice as one sentence in the holder's order: the account against the
   benchmark with the period's mean cash share beside it, then against its
   random baseline, then the active series the gate graded. Null without
   readings. */
function holderLine(label, slice, cash) {
  const raw = (slice || {}).raw_readings;
  if (!raw || raw.strategy_return === null || raw.strategy_return === undefined) return null;
  const active = `主动超额 ${fmtPct(slice.plain_excess)}/年，主动 IR ${fmtSharpe(slice.information_ratio)}（主动市场 β ${fmtSharpe(slice.market_beta)}）`;
  return el(
    "div",
    { class: "meta-line" },
    `${label}：账户 ${fmtPct(raw.strategy_return)}，基准 ${fmtPct(raw.benchmark_return)}（原始超额 ${fmtPct(raw.raw_excess)}），` +
      `平均现金占比 ${fmtCashShare(cash)}；` +
      `随机对照组合 ${fmtPct(raw.baseline_return)}（对随机对照 ${fmtPct(raw.plain_selection)}）；${active}`,
  );
}

/* The registered book beside its seed replicates and their mean, over the named
   slices (verdict.py `seed_replicate_slice` and `seed_mean`): one row per
   seed, one figure per cell — the account against the benchmark and against
   its random baseline, each compounded. Null for a record without replicates, so
   an experiment registered on one seed shows nothing in its place. */
const SLICE_NAMES = { forward: "前推", heldout: "Held-out " };

function seedReadingsTable(slices, names) {
  const shown = names.filter((name) => ((slices || {})[name] || {}).seed_mean);
  if (!shown.length) return null;
  const first = slices[shown[0]];
  const figures = (pick) =>
    shown.flatMap((name) => {
      const raw = (pick(slices[name]) || {}).raw_readings || {};
      return [raw.raw_excess, raw.plain_selection].map((value) => ({
        value: fmtPct(value),
        cls: signCls(value),
      }));
    });
  return dataTable(
    [
      { label: "种子" },
      ...shown.flatMap((name) => [
        { label: `${SLICE_NAMES[name]}对基准`, num: true, title: RAW_EXCESS_TITLE },
        { label: `${SLICE_NAMES[name]}对随机对照`, num: true, title: PLAIN_SELECTION_TITLE },
      ]),
    ],
    [
      [{ value: "定版产物" }, ...figures((slice) => slice)],
      ...(first.seed_replicates || []).map((replicate, index) => [
        {
          value: String(replicate.source_step_id || "").split("__").pop(),
          title: [replicate.source_step_id, replicate.artifact_id].filter(Boolean).join(" · "),
        },
        ...figures((slice) => (slice.seed_replicates || [])[index]),
      ]),
      [
        { value: "均值", title: `${first.seed_mean.members} 个种子的平均。${SEED_MEAN_TITLE}` },
        ...figures((slice) => slice.seed_mean),
      ],
    ],
    { fit: true, box: "section-gap" },
  );
}

/* One criterion of the registration check as a row: the measured figure with
   its pass or fail mark against the threshold. The check and its failed tokens
   are bound once, and each row names only its token, figure, threshold and —
   when the rule is not readable from those — its hover. */
function criteriaRow(slice, failed) {
  return (token, value, threshold, title) => ({
    ok: slice ? !failed.has(token) : null,
    label: reasonLabel(token),
    value: slice ? value : null,
    threshold,
    title,
  });
}

/* A criterion's threshold cell. A figure the record does not carry leaves the
   cell empty, so the row shows no limit rather than today's default. */
function thresholdCell(mark, value, fmt = fmtPct) {
  return value === undefined || value === null ? "" : `${mark} ${fmt(value)}`;
}

/* The tracking mandate's two limits, held only where the experiment's own
   thresholds state a cap. `measured` is the gate record carrying the figures. */
function mandateRows(capToken, bandToken, measured, row, t) {
  if (t.tracking_error_cap === undefined || t.tracking_error_cap === null) return [];
  const mandate = (measured && measured.mandate) || {};
  return [
    row(capToken, fmtPct(mandate.tracking_error), thresholdCell("≤", t.tracking_error_cap)),
    row(bandToken, fmtSharpe(mandate.market_beta), `${fmtSharpe(t.beta_min)} – ${fmtSharpe(t.beta_max)}`),
  ];
}

/* What the three replay stages share: the plan's replay span, how the record
   will be read (the experiment's own stamped rules), and how far a running
   replay has got. */
function replayContext(detail) {
  const forward = detail.forward;
  const session = (detail.sessions || []).find((entry) => entry.kind === "forward") || {};
  const status = detail.status || {};
  const progress = status.environment_progress || {};
  const done = Number(progress.completed ?? progress.day_index);
  const total = Number(progress.total ?? progress.total_days);
  const replaying = detail.worker_alive && status.session_key === "forward";
  return {
    forward,
    replay: forward ? forward.replay || {} : session.replay || {},
    thresholds: session.thresholds,
    progress: replaying && Number.isFinite(done) && Number.isFinite(total) && total > 0 ? done / total : null,
  };
}

/* The registered strategy's own error, which left the replay without a reading. */
function replayErrorNode(forward) {
  return forward && forward.error ? el("div", { class: "hint warn" }, `策略报错：${forward.error}`) : null;
}

function stageHead(key, detail) {
  const step = pipelineTailSteps(detail).find((row) => row.key === key);
  return panelHead(STEP_LABELS[key], el("span", { class: "badge kind" }, step.status));
}

/* Every registered strategy's validation record over this experiment's validation window,
   with its one-sided null p-value, its steps and candidate changes, and how
   many there are: what a single reading is weighed against. Nothing is
   adjusted and no threshold moves. */
function validationWindowBlock(readouts) {
  const w = (readouts || {}).validation_window;
  if (!w || !w.count) return null;
  return el(
    "div",
    { class: "section-gap" },
    el("h4", { class: "subsection-title" }, `同一验证期的全部记录 · ${w.count} 个`),
    dataTable(
      [
        { label: "实验" },
        { label: "残差 IR", num: true, title: RECORD_IR_TITLE },
        { label: "年数", num: true },
        { label: "p 值", num: true, title: P_VALUE_TITLE },
        { label: "达标", title: SIGNIFICANT_TITLE },
        { label: "步数", num: true },
        { label: "换候选", num: true },
      ],
      w.readings.map((row) => [
        { value: row.experiment_id },
        { value: fmtSharpe(row.residual_information_ratio), cls: signCls(row.residual_information_ratio) },
        { value: fmtSharpe(row.years) },
        { value: fmtPValue(row.p_value) },
        { value: fmtSignificant(row.significant) },
        { value: String(row.steps ?? "—") },
        { value: String(row.candidate_changes ?? "—") },
      ]),
      { fit: true },
    ),
  );
}

/* The forward-year residual readings of every registered strategy replayed over
   this experiment's forward months, pooled: reported, never judged. */
function forwardPoolBlock(readouts) {
  const p = (readouts || {}).forward_pool;
  if (!p) return null;
  const pooled = p.count
    ? `${p.count} 个定版策略 · 合并残差 IR ${fmtSharpe(p.residual_information_ratio)} · z = ${fmtSharpe(p.z)} · p = ${p.p_value.toFixed(3)}`
    : "尚无可合并的读数";
  return el(
    "table",
    { class: "kv section-gap" },
    kvRow("前推合并读数", p.raised ? `${pooled} · 另有 ${p.raised} 个前推回测策略报错，不计入` : pooled),
  );
}

/* 前推回测: the forward slice alone — its span (progress while replaying),
   once recorded the holder's line and its seed replicates, and the slice's
   own statistics. Reported, never judged. */
function forwardStagePanel(detail) {
  const { forward, replay, progress } = replayContext(detail);
  const f = ((forward || {}).slices || {}).forward;
  return el(
    "div",
    { class: "panel section-gap" },
    stageHead("forward", detail),
    replaySpanBar(replay, "forward", { pending: !forward, progress }),
    replayErrorNode(forward),
    holderLine("前推", f, cashShare(forward, "forward")),
    seedReadingsTable((forward || {}).slices, ["forward"]),
    el("div", { class: "meta-line section-gap" }, "前推的统计读数只报告；通过与否只看两段的账户盈亏、对指数的超出与回撤"),
    sliceStats(f, FORWARD_STAT_FIELDS),
    forwardPoolBlock(detail.readouts),
    forward && forward.result ? styleCard(detail.experiment_id, forward.result) : null,
    forward && forward.result
      ? Object.assign(
          lazyDetails("交易明细", () => ordersNode(detail.experiment_id, forward.result)),
          { className: "fold section-gap" },
        )
      : null,
  );
}

/* Held-out: the tail of the same replay — its span and its statistics. */
function heldoutStagePanel(detail) {
  const { forward, replay, progress } = replayContext(detail);
  const h = ((forward || {}).slices || {}).heldout;
  return el(
    "div",
    { class: "panel section-gap" },
    stageHead("heldout", detail),
    replaySpanBar(replay, "heldout", { pending: !forward, progress }),
    el("div", { class: "meta-line" }, "与前推是同一次连续回测的尾段，读数一并记入读出"),
    replayErrorNode(forward),
    holderLine("Held-out", h, cashShare(forward, "heldout")),
    seedReadingsTable((forward || {}).slices, ["heldout"]),
    el("div", { class: "meta-line section-gap" }, "Held-out 的统计读数只报告；通过与否只看两段的账户盈亏、对指数的超出与回撤"),
    sliceStats(h, HELDOUT_STAT_FIELDS),
  );
}

/* 读出: how the experiment ended — its ending badge and reason — then the readout:
   the validation record read as one series (residual IR against its threshold, the
   one-sided p-value, steps and candidate changes) and the forward reading
   (the lower bound and residual IR, or the strategy error that left it
   unread); the holder's lines and seed readings; every experiment's record over the
   same validation window and the pooled forward readings; what the experiment cost
   and when it was recorded; and the Paper handoff. Nothing judges. An ending no
   replay decided has the reason alone; before any, the rule and 待记录. */
function readoutStagePanel(detail) {
  const { forward, thresholds } = replayContext(detail);
  const slices = forward ? forward.slices || {} : {};
  const readout = (forward || {}).readout;
  const research = ((detail.sessions || []).find((entry) => entry.kind === "research") || {}).record;
  const attempts = detail.replay_attempts || {};
  const validations = detail.research_validation_failures || {};
  const badge =
    endingBadge(detail) ||
    el("span", { class: "badge kind" }, STEP_STATUS_LABELS.unrecorded);
  const recordedAt = forward ? forward.recorded_at : research && research.experiment_end ? research.recorded_at : null;
  const facts = [
    research && Number(research.attempts) > 1 ? kvRow("研究尝试", `${research.attempts} 次`) : null,
    validations.failed
      ? kvRow(
          "验证失败",
          `${validations.failed} 次${validations.environment ? `（环境 ${validations.environment} 次）` : ""}${validations.last_error ? ` · ${validations.last_error}` : ""}`,
        )
      : null,
    validations.validation_period_failed
      ? kvRow(
          "验证期回放失败",
          `${validations.validation_period_failed} 次${validations.validation_period_last_error ? ` · ${validations.validation_period_last_error}` : ""}`,
        )
      : null,
    attempts.failed
      ? kvRow("回测失败", `${attempts.failed} 次${attempts.last_error ? ` · ${attempts.last_error}` : ""}`)
      : null,
    recordedAt ? kvRow("记录于", fmtTs(recordedAt)) : null,
  ].filter(Boolean);
  return el(
    "div",
    { class: "panel section-gap" },
    panelHead(STEP_LABELS.readout, badge),
    readout ? readoutBlock(readout, detail.validation_steps) : null,
    forward ? holderLine("前推", slices.forward, cashShare(forward, "forward")) : null,
    forward ? holderLine("Held-out", slices.heldout, cashShare(forward, "heldout")) : null,
    seedReadingsTable(slices, ["forward", "heldout"]),
    forward
      ? null
      : endingReason(detail) || el("div", { class: "meta-line" }, readoutRule(thresholds || {})),
    validationWindowBlock(detail.readouts),
    forwardPoolBlock(detail.readouts),
    facts.length ? el("table", { class: "kv section-gap" }, ...facts) : null,
    paperHandoff(detail),
  );
}

/* How the readout will be read, before it exists, in the experiment's own
   stamped rules (registry._verdict_thresholds): the research years, the
   validation period and its step, the threshold a record over the whole
   period is held to at the experiment's level, and the label's rule
   (PASS_RULE, ledger.pass_reading), which is also the Paper gate. */
function readoutRule(t) {
  return (
    `${t.research_years ?? "—"} 个研究年之后的验证期 ${t.validation_years ?? "—"} 年按 ${t.test_step_months ?? "—"} 个月一步走完或预算用尽后，宿主回放前推与 Held-out 并读出验证记录（整段残差 IR 的门槛约 ${fmtSharpe(t.threshold)}，α = ${t.alpha ?? "—"}，达标还要主动超额为正）；` +
    `${PASS_RULE}写作${ENDING_LABELS.passed}，否则${ENDING_LABELS.failed}；只有${ENDING_LABELS.passed}的策略能建立模拟账户`
  );
}

/* The readout as the record states it: the validation record's significance
   test with its threshold and years, its plain excess and whether it meets the
   bar, its steps out of the validation period's `total` and candidate changes,
   and the forward reading or the strategy error in its place. */
function readoutBlock(readout, total) {
  const record = readout.record || {};
  const forward = readout.forward || {};
  const error = forward.strategy_error;
  return el(
    "table",
    { class: "kv section-gap" },
    kvRow(
      "验证记录",
      record.unmeasured
        ? `未读出：${record.unmeasured}`
        : `残差 IR ${fmtSharpe(record.residual_information_ratio)}（门槛 ${fmtSharpe(record.threshold)}，${fmtSharpe(record.years)} 年）· 主动超额 ${fmtPctPerYear(record.plain_excess)} · 达标 ${fmtSignificant(record.significant)} · p = ${fmtPValue(record.p_value)}`,
    ),
    kvRow("步数 · 换候选", `${fmtSteps(record.steps, total)} 步 · 换候选 ${record.candidate_changes ?? "—"} 次`),
    kvRow(
      "前推读数",
      error
        ? `${SLICE_NAMES[error.slice] || error.slice}段策略报错：${error.error || "—"}`
        : `${fmtPct(forward.lower_bound)} 下界 · 残差 IR ${fmtSharpe((forward.residual_reading || {}).residual_information_ratio)} · 达标 ${fmtSignificant((forward.residual_reading || {}).significant)}`,
    ),
  );
}

// The one trading environment with a backend (docs/DEPLOYMENT_DOCUMENTATION.md).
const PAPER_ENV = "paper";

/* The Paper handoff: the experiment's book once one exists, else, for a registered
   strategy labelled passed, a button that opens one within the cap and the
   checks the server enforces. Nothing opens a book by itself. */
function paperHandoff(detail) {
  const title = el("h4", { class: "subsection-title" }, "Paper 建账户");
  const button = el(
    "button",
    {
      class: "btn",
      onclick: async () => {
        button.disabled = true;
        try {
          const opened = await api(`/api/trading/${PAPER_ENV}/books`, {
            method: "POST",
            body: JSON.stringify({ experiment_id: detail.experiment_id }),
          });
          toast("已建立模拟账户");
          location.hash = bookHash(PAPER_ENV, opened.book_id);
        } catch (error) {
          button.disabled = false;
          toast(error.message, true);
        }
      },
    },
    "建立模拟账户",
  );
  // Only an experiment this console can open a book on (its Paper candidate,
  // labelled passed: registry._paper_openable) offers the button, wherever it
  // was created; any experiment shows the book it has.
  const host = el(
    "div",
    { class: "section-gap", hidden: detail.paper_openable ? null : "" },
    title,
    button,
  );
  api(`/api/trading/${PAPER_ENV}/books`)
    .then((payload) => {
      const books = (payload.books || []).filter((row) => row.experiment_id === detail.experiment_id);
      if (!books.length) return;
      host.hidden = false;
      host.replaceChildren(
        title,
        el(
          "div",
          { class: "meta-line" },
          "模拟账户：",
          ...books.map((row) => el("a", { href: bookHash(PAPER_ENV, row.book_id) }, row.book_id)),
        ),
      );
    })
    .catch(() => {
      /* the roster is unreadable; the button still opens the book */
    });
  return host;
}

/* The registered artifact and the research statistics it was registered on. An
   artifact registered with seed replicates also shows one row per seed. */
function registeredPanel(detail) {
  const registered = detail.registered;
  if (!registered) return null;
  const seeds = registered.seed_replicates || {};
  const panel = el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      "定版产物",
      el("span", { class: "spacer" }),
      el(
        "a",
        {
          class: "btn small",
          href: `/api/experiments/${encodeURIComponent(detail.experiment_id)}/registered/strategy.zip`,
        },
        "⬇ 下载 ZIP",
      ),
    ),
    statTilesRow(
      presentTiles([
        {
          label: "研究期主动超额（年化）",
          value: registered.plain_excess,
          fmt: fmtPct,
          signed: true,
          title: EXCESS_TITLE,
        },
        { label: "主动跟踪误差", value: registered.tracking_error, fmt: fmtPct, title: TRACKING_ERROR_TITLE },
        { label: "IR", value: registered.information_ratio, fmt: fmtSharpe, signed: true, title: IR_TITLE },
        {
          label: "前推可检出超额",
          value: registered.forward_mde,
          fmt: fmtPct,
          title: "前推检验以 80% 功效能检出的最小年化主动超额",
        },
      ]),
    ),
    chipsRow([
      registered.null_percentile === null || registered.null_percentile === undefined
        ? null
        : chip(`null 分位 ${fmtSharpe(registered.null_percentile)}`, "定版产物的研究期超额在随机换名回放中的分位"),
      chip(registered.fit ? ["fit", registered.refit_period ? `重训 ${registered.refit_period}` : null].filter(Boolean).join(" · ") : "无 fit"),
      registered.source_step_id
        ? chip(`节点 ${String(registered.source_step_id).split("__").pop()}`, registered.source_step_id)
        : null,
    ]),
    seeds.replicates
      ? dataTable(
          [{ label: "种子" }, { label: "种子行" }, { label: "研究期 IR", num: true, title: IR_TITLE }],
          [
            [{ value: "定版产物", title: registered.source_step_id || null }, "—", { value: fmtSharpe(registered.information_ratio), cls: signCls(registered.information_ratio) }],
            ...seeds.replicates.map((entry) => [
              { value: String(entry.step_id).split("__").pop(), title: entry.step_id },
              entry.seed_line,
              { value: fmtSharpe(entry.information_ratio), cls: signCls(entry.information_ratio) },
            ]),
          ],
          { fit: true, box: "section-gap" },
        )
      : null,
    subWindowSection("研究期分年度表现", registered.blocks),
    registered.result ? styleCard(detail.experiment_id, registered.result) : null,
  );
  return panel;
}

/* Full creation-parameter record (params.json), grouped: explicit settings
   first, metadata last; values rendered verbatim so the researcher sees the
   exact configuration this experiment was built from. */
async function openParamsModal(detail) {
  const params = detail.params || {};
  // The create form only persists values that differ from the defaults, so the
  // full effective configuration = schema defaults overlaid with params.json.
  let schemaFields = [];
  try {
    const schema = await api("/api/parameter-schema");
    schemaFields = (schema.groups || []).flatMap((group) => group.fields || []);
  } catch {
    /* fall back to explicit params only */
  }
  const render = (value) =>
    el(
      "code",
      {},
      typeof value === "object" ? JSON.stringify(value) : String(value),
    );
  const explicitRows = [];
  const defaultRows = [];
  const covered = new Set();
  for (const field of schemaFields) {
    covered.add(field.key);
    if (Object.hasOwn(params, field.key)) {
      explicitRows.push(
        kvRow(
          el(
            "span",
            {},
            field.label,
            el("div", { class: "hint flush" }, field.key),
          ),
          render(params[field.key]),
        ),
      );
    } else {
      defaultRows.push(
        kvRow(
          el(
            "span",
            {},
            field.label,
            el("div", { class: "hint flush" }, field.key),
          ),
          el(
            "span",
            { class: "hint" },
            render(field.default ?? "—").textContent,
          ),
        ),
      );
    }
  }
  // Anything persisted outside the schema (metadata, inherited artifact, …).
  const extraRows = Object.keys(params)
    .filter((key) => !covered.has(key))
    .sort()
    .map((key) => kvRow(key, render(params[key])));
  const body = el(
    "div",
    { class: "params-modal-body" },
    el("p", { class: "hint" }, "实际生效值以 run manifest 为准。"),
    explicitRows.length
      ? el("h4", {}, `显式设置（${explicitRows.length}）`)
      : null,
    explicitRows.length ? el("table", { class: "kv" }, ...explicitRows) : null,
    el("h4", {}, `默认值（${defaultRows.length}）`),
    el("table", { class: "kv" }, ...defaultRows),
    extraRows.length ? el("h4", {}, "元数据 / 其他") : null,
    extraRows.length ? el("table", { class: "kv" }, ...extraRows) : null,
  );
  showModal(`创建参数 · ${detail.experiment_id}`, body, [
    el("button", { class: "btn", onclick: closeModal }, "关闭"),
  ]);
}

/* The control panel: the experiment's badge, what the worker is doing, the skills it
   published (only once there are any), any pending request, the controls, the
   run's own error and the research budget as bars. The error lives here, with
   the run it belongs to and in full — the page head carries only the ending's
   one-line reason. `__follow(status payload)` redraws the activity, the error
   and the budget in place between page rebuilds. */
function controlPanel(detail) {
  const activityHost = el("span", { class: "control-activity" });
  const errorHost = el("div", {});
  const budgetHost = el("div", {});
  const skills = Number(detail.skills && detail.skills.count) || 0;
  // The experiment's one curve lives here, under the budget, not in any step's pane.
  const curve = experimentEquityHost(detail, { width: 980, height: 240, ddH: 90 });
  const panel = el(
    "div",
    { class: "panel section-gap" },
    controlBar(
      detail,
      experimentBadge(detail),
      activityHost,
      skills ? el("span", { class: "stat-chip", title: "本实验发布的 skills" }, `📚 Skills ${skills}`) : null,
    ),
    errorHost,
    budgetHost,
    curve ? el("div", { class: "section-gap" }, curve) : null,
  );
  const follow = (fresh) => {
    const activity = fresh.worker_alive ? activityNode(fresh.status) : null;
    activityHost.replaceChildren(...(activity ? [activity] : []));
    const error = (fresh.status || {}).error;
    // A worker that failed or was lost left its stdout and stderr in its log.
    const log =
      !fresh.worker_alive && fresh.worker_log && ["failed", "interrupted"].includes(fresh.state)
        ? el("div", { class: "hint" }, `Worker 日志：${fresh.worker_log}`)
        : null;
    errorHost.replaceChildren(
      ...[error ? el("div", { class: "hint warn" }, `错误：${error}`) : null, log].filter(Boolean),
    );
    const bars = budgetBars(fresh.budget_used, detail.budget);
    budgetHost.replaceChildren(...(bars ? [bars] : []));
  };
  follow(detail);
  panel.__follow = follow;
  return panel;
}

function controlBar(detail, ...lead) {
  const id = detail.experiment_id;
  const control = detail.control || { request: null };
  const alive = detail.worker_alive;
  // The console never starts an archived experiment again (manager.start_worker), so
  // it offers neither 重启 nor 恢复运行.
  const archived = Boolean(detail.archived);
  const send = (payload, note) => sendControlAction(id, payload, note);
  const actions = el("div", { class: "control-actions" });
  const bar = el("div", { class: "control-bar" }, ...lead);
  if (control.request === "pause")
    bar.append(el("span", { class: "badge state-paused" }, "已请求暂停"));
  if (control.request === "stop")
    bar.append(el("span", { class: "badge state-stopped" }, "已请求停止"));
  if (control.restart_pending)
    bar.append(
      el("span", { class: "badge state-waiting_user" }, "已请求会话边界重启"),
    );
  if (alive) {
    if (control.request === "pause") {
      actions.append(
        el(
          "button",
          {
            class: "btn primary",
            onclick: () => send({ action: "resume" }, "已继续"),
          },
          "继续",
        ),
      );
    } else {
      actions.append(
        el(
          "button",
          {
            class: "btn",
            onclick: () =>
              send({ action: "pause" }, "将在当前会话结束后暂停"),
          },
          "暂停",
        ),
      );
    }
    actions.append(
      el(
        "button",
        {
          class: "btn",
          onclick: () => send({ action: "stop" }, "将在当前会话结束后停止"),
        },
        "停止",
      ),
    );
    actions.append(
      el(
        "button",
        {
          class: "btn danger",
          onclick: () => {
            showModal(
              "强制终止",
              el(
                "p",
                {},
                "立即终止 worker（SIGTERM，10 秒后 SIGKILL）；恢复后被中断的研究原地续跑，被中断的前推回测整次重跑。",
              ),
              [
                el("button", { class: "btn", onclick: closeModal }, "取消"),
                el(
                  "button",
                  {
                    class: "btn danger",
                    onclick: () => {
                      closeModal();
                      // The request blocks through the 10s SIGTERM grace; say so up
                      // front, then report the actual outcome from the response.
                      toast("正在终止 worker（优雅退出宽限最长约 10 秒）…");
                      send(
                        { action: "terminate" },
                        (result) =>
                          `${
                            result.escalated
                              ? `已强制终止（SIGKILL，pid ${result.terminated_pid}）`
                              : `worker 已优雅退出（pid ${result.terminated_pid}）`
                          }`,
                      );
                    },
                  },
                  "强制终止",
                ),
              ],
            );
          },
        },
        "强制终止",
      ),
    );
    if (!archived)
      actions.append(
        el(
          "button",
          {
            class: "btn",
            onclick: () => {
              showModal(
                "重启 worker",
                el(
                  "div",
                  {},
                  el(
                    "p",
                    {},
                    "立即重启：终止 worker 并按账本恢复；被中断的研究原地续跑，被中断的前推回测整次重跑。",
                  ),
                  el(
                    "p",
                    {},
                    "会话边界重启：当前会话落账后再换用新代码继续。",
                  ),
                ),
                [
                  el("button", { class: "btn", onclick: closeModal }, "取消"),
                  el(
                    "button",
                    {
                      class: "btn",
                      onclick: () => {
                        closeModal();
                        send(
                          { action: "restart", at: "session_boundary" },
                          "已请求会话边界重启：当前会话结束后自动换代码重启",
                        );
                      },
                    },
                    "会话边界重启",
                  ),
                  el(
                    "button",
                    {
                      class: "btn primary",
                      onclick: () => {
                        closeModal();
                        // The request blocks through the 30s SIGTERM grace; say so
                        // up front, then report the actual outcome from the response.
                        toast("正在重启 worker（优雅退出宽限最长约 30 秒）…");
                        send(
                          { action: "restart" },
                          (result) =>
                            `已重启 worker（pid ${result.spawned_pid}${
                              result.escalated ? "；旧 worker 被强制终止" : ""
                            }）`,
                        );
                      },
                    },
                    "立即重启",
                  ),
                ],
              );
            },
          },
          "重启",
        ),
      );
  } else if (!archived && detail.resumable) {
    actions.append(
      el(
        "button",
        {
          class: "btn primary",
          onclick: () => send({ action: "resume" }, "已请求恢复运行"),
        },
        "恢复运行",
      ),
    );
  }
  if (actions.children.length) bar.append(actions);
  return bar;
}

/* A step with nothing recorded yet says only where the pipeline stands on it,
   in the process list's own words. */
function stepPlaceholder(detail, key, title) {
  const step = pipelineSteps(detail).find((row) => row.key === key);
  return el(
    "div",
    { class: "panel" },
    el("h4", {}, title),
    el("div", { class: "empty" }, step.status),
  );
}

/* The right pane of the process grid: whichever step the reader selected. The
   research session has its own panel, the registration opens the registered artifact,
   and 前推回测, Held-out and 读出 each open their own stage view. */
function sessionDetailPanel(detail, selectedKey) {
  // Flex column with a uniform card gap: whichever cards are present, the
  // first one's top aligns with the process list in the left grid column.
  const panel = el("div", { class: "session-detail" });
  const session = (detail.sessions || []).find((entry) => entry.key === selectedKey);
  // An experiment with no plan yet (never started) serves no sessions at all: every
  // step answers with its status word.
  if (!(detail.sessions || []).length) {
    panel.append(stepPlaceholder(detail, selectedKey, sessionLabel(selectedKey)));
    return panel;
  }
  if (selectedKey === "registered") {
    panel.append(registeredPanel(detail) || stepPlaceholder(detail, "registered", "定版产物"));
    return panel;
  }
  if (selectedKey === "forward") {
    panel.append(forwardStagePanel(detail));
    return panel;
  }
  if (selectedKey === "heldout") {
    panel.append(heldoutStagePanel(detail));
    return panel;
  }
  if (selectedKey === "readout") {
    panel.append(readoutStagePanel(detail));
    return panel;
  }
  const status = detail.status || {};
  const isCurrent = status.session_key === session.key && detail.worker_alive;
  const running = isCurrent && detail.injectable;
  // The search so far opens the pane: the Step tree is what the research
  // sessions have built, the live Trace below it is what is happening in the
  // current one, and the reader's own message box closes the column.
  panel.append(stepTreePanel(detail));
  // How much research went before each test, and since the last one.
  panel.append(researchDepthPanel(detail, isCurrent));
  // The validation record so far: every step the ledger holds, as it lands.
  const record = recordPanel(detail);
  if (record) panel.append(record);
  if (session.record) panel.append(researchSessionPanel(detail, session));
  else if (isCurrent) {
    // Before the Agent speaks (PIT, Sandbox) there is no trace to follow;
    // the control panel already says which preparation stage the worker is in.
    if (running && !isPrepEnvironment(status, detail.state))
      panel.append(liveTracePanel(detail, session));
    panel.append(injectMessagePanel(detail, session));
  } else {
    if (detail.kind === "hitl" && detail.stage === "research")
      panel.append(directivePanel(detail, session));
    // A session that stopped before it recorded anything has no record, but
    // the trace it wrote is still its own: its counters and its replay.
    const runRef = status.session_key === session.key ? status.run_ref : "";
    panel.append(
      el(
        "div",
        { class: "panel section-gap" },
        el(
          "div",
          { class: "empty" },
          runRef
            ? `${researchStep(detail).status} · 会话结束前未登记结果，没有研究记录`
            : researchStep(detail).status,
        ),
      ),
    );
    if (runRef) {
      const traceHost = el("div", {});
      panel.append(traceHost);
      api(
        `/api/experiments/${encodeURIComponent(detail.experiment_id)}/trace/stats?run_id=${encodeURIComponent(runRef)}`,
      )
        .then((stats) =>
          traceHost.append(
            el(
              "div",
              { class: "panel section-gap" },
              statsChipsRow(stats),
              traceReplayNode(detail.experiment_id, runRef, detail),
            ),
          ),
        )
        .catch(() => {
          /* the run wrote no trace */
        });
    }
  }
  const earlier = earlierAttemptsPanel(detail);
  if (earlier) panel.append(earlier);
  return panel;
}

/* The research attempts that failed before the session's record
   (registry._research_attempts): each one's time, error and Trace. The session
   resumed in place after each, so the research they hold is in no other view. */
function earlierAttemptsPanel(detail) {
  const attempts = detail.research_attempts || [];
  if (!attempts.length) return null;
  return el(
    "div",
    { class: "panel section-gap" },
    panelHead("此前失败的尝试", el("span", { class: "meta-line" }, "研究在其后的尝试里原地续跑")),
    ...attempts.map((attempt, index) =>
      el(
        "div",
        { class: "section-gap" },
        el("div", { class: "meta-line" }, `第 ${index + 1} 次 · ${fmtTs(attempt.recorded_at)} · ${attempt.error || "—"}`),
        attempt.trace
          ? traceReplayNode(detail.experiment_id, attempt.run_ref, detail)
          : el("div", { class: "hint" }, "这次尝试的 Trace 不在磁盘上"),
      ),
    ),
  );
}

/* The research that preceded each test (webui/registry.py research_depth): one
   row per step the session tested and one for what followed its last test,
   each with its wall-clock, the model calls and inference time charged in it,
   and its counted validate calls and their candidates. A session that tests
   step after step shows here as rows of one call and no validate. A figure the
   records do not carry is a dash. `live` re-reads it while the session runs. */
function researchDepthPanel(detail, live) {
  const host = el("div", {});
  const limit = Number((detail.budget || {}).llm_calls);
  const count = (value) => (Number.isFinite(value) ? String(Math.round(value)) : null);
  const clock = (value) => (Number.isFinite(value) ? fmtDuration(value) : null);
  const label = (row, rows) => {
    if (row.step !== null) return `第 ${row.step} 步之前`;
    const tested = rows.length > 1;
    if (row.open) return `${tested ? "末次 test 之后" : "首次 test 之前"}（会话未结束）`;
    return tested ? "末次 test 之后" : "未曾 test";
  };
  const draw = (payload) => {
    const rows = payload.intervals || [];
    if (!rows.length) return host.replaceChildren();
    host.replaceChildren(
      el(
        "div",
        { class: "panel" },
        panelHead("研究深度", el("span", { class: "meta-line" }, "每次 test 之前做了多少研究")),
        dataTable(
          [
            { label: "区间" },
            { label: "test 落账" },
            { label: "间隔", num: true, title: "上一次 test 落账（首行为首次尝试启动）到本次的墙钟时间，含回放等待" },
            { label: "模型调用", num: true, title: "本区间的模型调用次数，主循环、子代理与压缩合计；悬停看累计" },
            { label: "推理时间", num: true, title: "本区间计入研究时长预算的推理时间；回放期间不计" },
            {
              label: "validate",
              num: true,
              title: `本区间计数的 validate 调用（至少一个候选完成回放才计数），每个区间至多 ${payload.validates_per_step} 次`,
            },
            { label: "候选", num: true, title: "这些 validate 调用里完成回放的候选数，含对照" },
          ],
          rows.map((row) => [
            label(row, rows),
            row.ended_at ? fmtTs(row.ended_at) : null,
            clock(row.wall_seconds),
            {
              value: count(row.llm_calls),
              title:
                Number.isFinite(row.llm_calls_total) && limit > 0
                  ? `累计 ${count(row.llm_calls_total)} / ${count(limit)}（${fmtPct(row.llm_calls_total / limit, 1)}）`
                  : null,
            },
            clock(row.inference_seconds),
            String(row.validates),
            String(row.candidates),
          ]),
          { fit: true },
        ),
      ),
    );
  };
  const load = async () => {
    try {
      draw(await api(`/api/experiments/${encodeURIComponent(detail.experiment_id)}/research-depth`));
    } catch (error) {
      host.replaceChildren(
        el("div", { class: "panel" }, panelHead("研究深度"), el("div", { class: "hint warn" }, `读取失败：${error.message}`)),
      );
    }
  };
  load();
  if (live) liveTimers.push(setPollInterval(load, 15000));
  return host;
}

/* Who recorded a step of the validation record. */
const SOURCE_LABELS = { test: "会话 test", host_completion: "宿主补完" };

/* Drawdown of a cumulative-return series, from its running peak. */
function drawdownOf(cum) {
  let peak = 1.0;
  return cum.map((value) => {
    peak = Math.max(peak, 1.0 + value);
    return (1.0 + value) / peak - 1.0;
  });
}

/* The validation record: the curve of the stitched entries -- the book and its
   random baseline compounded, a marker at every step whose candidate changed
   -- then one row per step: its window, test horizon, the candidate tested, who
   recorded it, its return, active return, drawdown, turnover and fees. Every
   figure is the ledger's own; null before the first step is recorded. */
function recordPanel(detail) {
  const record = detail.record;
  if (!record) return null;
  const curve = record.curve || {};
  const dates = curve.dates || [];
  const series = (key, label, values) => ({
    key,
    label,
    dates,
    cum: values,
    drawdown: drawdownOf(values),
    final: values.length ? values[values.length - 1] : null,
  });
  const markers = (curve.steps || [])
    .filter((step) => step.changed)
    .map((step) => ({ date: step.start, label: `第 ${step.step} 步换候选` }));
  const chart = dates.length
    ? equityChart(
        { series: [series("strategy", "账户", curve.book || [])], baseline: series("baseline", "随机对照组合", curve.baseline || []) },
        { width: 980, height: 220, ddH: 0, markers },
      )
    : null;
  const headline = record.unmeasured
    ? `未读出：${record.unmeasured}`
    : `残差 IR ${fmtSharpe(record.residual_information_ratio)}（门槛 ${fmtSharpe(record.threshold)}）· 主动超额 ${fmtPctPerYear(record.plain_excess)} · 达标 ${fmtSignificant(record.significant)} · p = ${fmtPValue(record.p_value)}`;
  return el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      "验证记录",
      el("span", { class: "badge kind" }, `${fmtSteps(record.steps, detail.validation_steps)} 步 · 测试终点 ${record.test_horizon}`),
      el("span", { class: "meta-line" }, `${headline} · 换候选 ${record.candidate_changes} 次`),
    ),
    chart,
    dataTable(
      [
        { label: "步", num: true },
        { label: "区间" },
        { label: "候选" },
        { label: "来源" },
        { label: "收益", num: true },
        { label: "主动收益", num: true, title: "本步账户收益减随机对照组合收益" },
        { label: "复现主动收益", num: true, title: "本步与候选一起回放的种子复现各自的主动收益；自身代码报错的复现记「报错」" },
        { label: "回撤", num: true },
        { label: "换手", num: true },
        { label: "费用", num: true },
      ],
      (record.rows || []).map((row) => [
        { value: String(row.step) },
        { value: `${row.window.start}–${row.window.end}` },
        {
          // The node's short handle; its whole id would push every figure off the screen.
          value: [String(row.candidate || "").split("__").pop(), row.changed ? el("span", { class: "badge kind" }, "换") : null],
          title: row.candidate,
        },
        { value: SOURCE_LABELS[row.source] || row.source },
        { value: fmtPct(row.return), cls: signCls(row.return) },
        { value: fmtPct(row.active_return), cls: signCls(row.active_return) },
        {
          value: (row.seed_replicates || []).map((item) => (item.strategy_error ? "报错" : fmtPct(item.active_return))).join(" · ") || "—",
          title: (row.seed_replicates || []).map((item) => `${item.node}：${item.strategy_error || fmtPct(item.active_return)}`).join("\n") || null,
        },
        { value: fmtPct(row.max_drawdown) },
        { value: fmtSharpe(row.turnover) },
        { value: fmtAmount(row.fees) },
      ]),
      { box: "section-gap" },
    ),
  );
}

/* The registration check as the pipeline judged the candidate: every
   condition it failed, then the tracking mandate where the record's own
   thresholds state one. Where the experiment holds seed replicates the gate
   records them (`seed_replicates`): each invalid one's problem is in the
   hover of the row that refused it. */
function registrationChecklist(gate) {
  const failed = new Set(gate.reasons || []);
  const t = gate.thresholds || {};
  const row = criteriaRow(gate, failed);
  const mandate = ["registration_tracking_error_above_cap", "registration_beta_outside_band"];
  const problems = ((gate.seed_replicates || {}).replicates || [])
    .filter((entry) => entry.problem)
    .map((entry) => `${String(entry.step_id).split("__").pop()}：${entry.problem}`)
    .join("\n");
  return checklist([
    ...[...failed]
      .filter((token) => !mandate.includes(token))
      .map((token) => ({
        ok: false,
        label: reasonLabel(token),
        title: token === "registration_seed_replicate_invalid" ? problems || null : null,
      })),
    ...mandateRows(mandate[0], mandate[1], gate, row, t),
  ]);
}

/* The recorded research session: how it ended, the registration check its
   candidate met, the budget it spent, every Validation it ran, and its Trace. */
function researchSessionPanel(detail, session) {
  const record = session.record;
  const gate = record.registration;
  const attempts = Number(record.attempts) || 0;
  const budget = budgetBars(record.budget_used, detail.budget);
  const panel = el(
    "div",
    { class: "panel" },
    panelHead(
      STEP_LABELS.research,
      el(
        "span",
        {
          class: `badge ${record.registered ? "state-completed" : "state-stopped"}`,
          title: record.finish_reason || null,
        },
        OUTCOME_LABELS[record.outcome] || record.outcome,
      ),
      attempts > 1
        ? el("span", { class: "badge kind", title: "失败后原地续跑的尝试数" }, `${attempts} 次尝试`)
        : null,
    ),
    gate
      ? el(
          "div",
          { class: "section-gap" },
          el("h4", { class: "subsection-title" }, "定版登记"),
          registrationChecklist(gate),
        )
      : null,
    budget
      ? el(
          "div",
          { class: "section-gap" },
          el("h4", { class: "subsection-title" }, "预算用量"),
          budget,
        )
      : null,
    record.reason ? el("blockquote", { class: "quote section-gap" }, record.reason) : null,
    record.experiment_end
      ? el("div", { class: "meta-line" }, `结束实验 · ${record.experiment_end.reason || "—"}`)
      : null,
  );
  if (record.validations.length)
    panel.append(
      dataTable(
        [
          { label: "节点" },
          { label: "区间" },
          { label: "收益", num: true },
          { label: "Sharpe", num: true },
          { label: "回撤", num: true },
          { label: "对基准超额", num: true, title: RAW_EXCESS_TITLE },
          { label: "主动超额", num: true, title: EXCESS_TITLE },
          { label: "成本压力下", num: true, title: STRESS_TITLE },
          { label: "IR", num: true, title: IR_TITLE },
        ],
        record.validations.map((row) => [
          {
            value: [
              String(row.step_id || "").split("__").pop(),
              row.step_id === record.nominated_step_id
                ? el("span", { class: "badge kind" }, "定版")
                : null,
            ],
            title: row.step_id,
          },
          row.span || "—",
          { value: fmtPct(row.total_return), cls: signCls(row.total_return) },
          { value: fmtSharpe(row.sharpe), cls: signCls(row.sharpe) },
          fmtPct(row.max_drawdown),
          { value: fmtPct(row.excess_return), cls: signCls(row.excess_return) },
          {
            value: fmtPct(row.plain_excess),
            cls: signCls(row.plain_excess),
          },
          {
            value: fmtPct(row.excess_at_cost_stress),
            cls: signCls(row.excess_at_cost_stress),
          },
          {
            value: fmtSharpe(row.information_ratio),
            cls: signCls(row.information_ratio),
          },
        ]),
        { box: "section-gap" },
      ),
    );
  const statsHost = el("div", {});
  panel.append(
    el(
      "div",
      { class: "section-gap" },
      el(
        "button",
        { class: "btn", onclick: () => openInitialPrompt(detail, session) },
        "查看初始 Prompt（实际运行）",
      ),
    ),
    statsHost,
  );
  // A session whose trace file is gone has neither a replay nor counters.
  if (!record.trace) return panel;
  panel.append(traceReplayNode(detail.experiment_id, record.run_ref, detail));
  api(
    `/api/experiments/${encodeURIComponent(detail.experiment_id)}/trace/stats?run_id=${encodeURIComponent(record.run_ref)}`,
  )
    .then((stats) => statsHost.append(statsChipsRow(stats)))
    .catch(() => {
      /* the trace vanished between the listing and this read */
    });
  return panel;
}

function directivePanel(detail, session) {
  const control = detail.control || { directives: {} };
  const experimentDirective = String(
    (detail.params || {}).research_directive || "",
  ).trim();
  const textarea = el("textarea", {
    class: "directive",
    placeholder: "可选：为本会话追加研究方向……",
  });
  textarea.value = (control.directives || {})[session.key] ?? "";
  const panel = el(
    "div",
    { class: "panel" },
    el("h4", {}, `${sessionLabel(session.key)} 研究者指令`),
  );
  if (experimentDirective) {
    panel.append(
      el(
        "details",
        { class: "fold" },
        el("summary", {}, "实验级探索方向（已自动注入）"),
        el("div", { class: "markdown pre-wrap" }, experimentDirective),
      ),
    );
  }
  panel.append(textarea);
  const send = (payload, note) =>
    sendControlAction(detail.experiment_id, payload, note);
  panel.append(
    el(
      "div",
      { class: "control-bar section-gap" },
      el(
        "button",
        {
          class: "btn",
          onclick: () => openPromptPreview(detail, session, textarea.value),
        },
        "预览完整系统提示词",
      ),
      el(
        "button",
        {
          class: "btn primary",
          title: "须在会话启动前保存；不要写入日历日期",
          onclick: () =>
            send(
              {
                action: "set_directive",
                session_key: session.key,
                directive: textarea.value,
              },
              textarea.value.trim() ? "已保存本会话指令" : "已清除本会话指令",
            ),
        },
        "保存指令",
      ),
    ),
    gpuAllocationRow(detail, session, send),
  );
  return panel;
}

/* GPU status + per-session allocation picker, shown before the session starts.
   The chosen count rides in control.gpu_counts[session_key]; the session then
   attaches that many of the cards claimed for the experiment's worker
   (detail.gpu_claim, in claim order) and no other, so those rows come first
   and are marked, and each bar tracks FREE memory (longer = more headroom). */
function gpuAllocationRow(detail, session, send) {
  const current = ((detail.control || {}).gpu_counts || {})[session.key];
  const experimentDefault = Number((detail.params || {}).gpu_count || 1);
  const wrap = el(
    "div",
    { class: "section-gap" },
    el(
      "h4",
      { class: "subsection-title", title: "本会话只用本实验认领的卡，按认领顺序取；条越长剩余显存越多" },
      "本会话 GPU 分配",
    ),
  );
  const statusHost = el(
    "div",
    {},
    el("div", { class: "hint" }, "GPU 状态加载中…"),
  );
  const stamp = el("span", { class: "hint flush push-right" });
  const select = el("select", {
    class: "input",
    // Re-mark the likely allocation instantly on count change; the cached
    // inventory avoids a refetch between the 60s polls.
    onchange: () => {
      if (gpuCache) renderGpus(gpuCache);
    },
  });
  select.append(
    el("option", { value: "" }, `实验默认（${experimentDefault} 块）`),
  );
  for (let n = 0; n <= 4; n += 1)
    select.append(
      el("option", { value: String(n) }, n === 0 ? "0 块（CPU）" : `${n} 块`),
    );
  if (current) select.value = String(current);
  const row = el(
    "div",
    { class: "control-bar section-gap" },
    el("span", { class: "mode-note" }, "分配数量："),
    select,
    el(
      "button",
      {
        class: "btn small",
        onclick: () =>
          send(
            {
              action: "set_gpu_count",
              session_key: session.key,
              directive: select.value,
            },
            select.value
              ? `本会话将分配 ${select.value} 块 GPU`
              : "已恢复默认 GPU 分配",
          ),
      },
      "保存",
    ),
    current
      ? el("span", { class: "badge state-waiting_user" }, `已设 ${current} 块`)
      : null,
    stamp,
  );
  wrap.append(statusHost, row);
  // Render the cached inventory: the experiment's claimed cards first, in claim
  // order, so the first N rows are the ones the picker's current count
  // attaches; bars track FREE memory (longer = more free), not machine-wide use.
  const claim = detail.gpu_claim || [];
  const claimRank = (gpu) => {
    const rank = claim.indexOf(gpu.index);
    return rank < 0 ? claim.length : rank;
  };
  let gpuCache = null;
  const renderGpus = (gpus) => {
    gpuCache = gpus;
    const count =
      select.value === "" ? experimentDefault : Number(select.value);
    const grid = el("div", { class: "gpu-grid" });
    [...gpus]
      .sort((a, b) => claimRank(a) - claimRank(b) || a.index - b.index)
      .forEach((gpu) => {
        const picked = claimRank(gpu) < Math.min(count, claim.length);
        const freeGib = (gpu.memory_free_mib / 1024).toFixed(1);
        const totalGib = (gpu.memory_total_mib / 1024).toFixed(1);
        const freePct = gpu.memory_total_mib
          ? Math.round((100 * gpu.memory_free_mib) / gpu.memory_total_mib)
          : 0;
        const util =
          gpu.utilization_pct === null || gpu.utilization_pct === undefined
            ? "—"
            : `${gpu.utilization_pct}%`;
        const temp =
          gpu.temperature_c === null || gpu.temperature_c === undefined
            ? "—"
            : `${gpu.temperature_c}°C`;
        grid.append(
          el(
            "div",
            { class: `gpu-row${picked ? " gpu-pick" : " gpu-dim"}` },
            el(
              "span",
              { class: "gpu-name" },
              `GPU ${gpu.index} · ${gpu.name.replace(/^NVIDIA\s+/, "")}`,
            ),
            el("progress", {
              class: "progress gpu-bar",
              value: gpu.memory_free_mib,
              max: gpu.memory_total_mib,
              title: `显存剩余 ${freePct}%（${freeGib}G / ${totalGib}G）`,
            }),
            // An empty slot on unpicked rows keeps every bar the same length.
            picked ? el("span", { class: "gpu-pick-badge" }, "将分配") : el("span"),
            el(
              "span",
              { class: "gpu-meta" },
              `空闲 ${freeGib}G / ${totalGib}G ｜ 算力 ${util} ｜ ${temp}`,
            ),
          ),
        );
      });
    statusHost.innerHTML = "";
    statusHost.append(grid);
  };
  const refresh = async () => {
    let payload;
    try {
      payload = await api("/api/gpus");
    } catch (error) {
      statusHost.innerHTML = "";
      statusHost.append(
        el("div", { class: "hint" }, `GPU 状态加载失败：${error.message}`),
      );
      return;
    }
    const gpus = payload.gpus || [];
    if (!gpus.length) {
      statusHost.innerHTML = "";
      statusHost.append(
        el(
          "div",
          { class: "hint" },
          `无可用 GPU 信息${payload.error ? `（${payload.error}）` : ""}；将按默认配置运行`,
        ),
      );
      return;
    }
    renderGpus(gpus);
    stamp.textContent = `实时检测 · ${new Date().toLocaleTimeString("zh-CN", { hour12: false, timeZone: "Asia/Shanghai" })}`;
  };
  refresh();
  // Live re-detection while the gate is open; dies with navigation (liveTimers).
  liveTimers.push(
    setInterval(() => {
      if (wrap.isConnected) refresh();
    }, 60_000),
  );
  return wrap;
}

/* POST one control action, then refresh the detail page in place (a full
   route() rebuild flashes the page). Shared by every control-sending panel. */
async function sendControlAction(experimentId, payload, note) {
  try {
    const result = await api(
      `/api/experiments/${encodeURIComponent(experimentId)}/control`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
    if (note) toast(typeof note === "function" ? note(result) : note);
    refreshDetail();
    return true;
  } catch (error) {
    toast(error.message, true);
    return false;
  }
}

/* Re-fetch the experiment payload and swap both detail panels in place —
   control-state changes update without a page rebuild or scroll jump. */
async function refreshDetail() {
  if (!detailView) {
    route();
    return;
  }
  try {
    await rereadDetail();
  } catch {
    route();
  }
}

/* The in-place re-read itself; a failed read leaves the page as it stands. */
async function rereadDetail() {
  const view = detailView;
  const detail = await api(
    `/api/experiments/${encodeURIComponent(view.experimentId)}`,
  );
  // The reader moved to another page while the read was in flight.
  if (detailView !== view) return;
  detailView.detail = detail;
  if (detailView.barHost) {
    const bar = controlPanel(detail);
    detailView.barHost.replaceWith(bar);
    detailView.barHost = bar;
  }
  selectStep(detailView.selectedKey);
}

/* Assemble the session's system prompt (with the draft directive embedded)
   for inspection before the session starts. */
async function openPromptPreview(detail, session, directive) {
  let data;
  try {
    data = await api(
      `/api/experiments/${encodeURIComponent(detail.experiment_id)}/prompt-preview`,
      {
        method: "POST",
        body: JSON.stringify({ session_key: session.key, directive }),
      },
    );
  } catch (error) {
    toast(`预览失败：${error.message}`, true);
    return;
  }
  const footer = [el("button", { class: "btn", onclick: closeModal }, "关闭")];
  showModal(
    `系统提示词预览 — ${sessionLabel(session.key)}`,
    el(
      "div",
      {},
      el("div", { class: "hint" }, data.note),
      el(
        "pre",
        { class: "code-view pre-wrap section-gap" },
        data.prompt,
      ),
      el("div", { class: "hint" }, `共 ${data.prompt.length} 字符`),
    ),
    footer,
  );
}

/* The prompt a recorded session ACTUALLY started with: the session_start
   event of its trace (ground truth, unlike the pre-session preview). */
async function openInitialPrompt(detail, session) {
  let data;
  try {
    data = await api(
      `/api/experiments/${encodeURIComponent(detail.experiment_id)}/trace/initial-prompt?run_id=${encodeURIComponent(session.record.run_ref)}`,
    );
  } catch (error) {
    toast(`加载失败：${error.message}`, true);
    return;
  }
  const roleLabel = { system: "系统提示词", user: "初始用户消息" };
  const blocks = (data.messages || []).map((message) =>
    el(
      "div",
      { class: "section-gap" },
      el("h4", {}, roleLabel[message.role] || message.role),
      el(
        "pre",
        { class: "code-view pre-wrap" },
        message.content || "",
      ),
    ),
  );
  showModal(
    `初始 Prompt（实际运行）— ${sessionLabel(session.key)}`,
    el("div", {}, ...blocks),
    [el("button", { class: "btn", onclick: closeModal }, "关闭")],
    "prompt-modal",
  );
}

/* Icon labels for the operations chips. Event-type keys (llm_call)
   and tool-call names share one map: both arrive as counters in
   trace/stats. Compact uses compact_ops, not the event-type chip map. */
const STAT_CHIPS = [
  ["llm_call", "🤖 LLM"],
  ["validate", "📊 验证"],
  ["test", "🧪 测试"],
  ["shell", "🖥 Shell"],
  ["read_file", "📄 读取"],
];

const MAIN_AGENT_COUNT_TITLE = "主 Agent 本次会话的调用次数，不含子代理";

function fmtTokens(count) {
  const n = Number(count) || 0;
  if (n >= 1_000_000)
    return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 0 : 1)} M tokens`;
  if (n >= 1000) return `${Math.round(n / 1000)} k tokens`;
  return `${n} tokens`;
}

/* The main Agent's context as a ring against its model's window, the
   compaction count beside it, then the operation counters as chips. The
   context figure is the last request's prompt tokens: what the window held
   when the Agent last spoke. */
function statsChipsRow(stats) {
  const counts = { ...(stats.counts || {}), ...(stats.tool_counts || {}) };
  const chips = el("div", { class: "stats-chips" });
  const labelled = new Set();
  const subagentTasks = Number(stats.subagent_tasks) || 0;
  const subagentRunning = Number(stats.subagent_running) || 0;
  const used = Number(stats.last_llm_prompt_tokens) || 0;
  const window = Number(stats.context_window_tokens) || 0;
  if (window > 0)
    chips.append(
      ringGauge(
        used / window,
        "上下文",
        `主 Agent 上下文 ${fmtTokens(used)} / ${fmtTokens(window)}`,
      ),
    );
  chips.append(
    el(
      "span",
      { class: "stat-chip", title: "上下文压缩次数（Agent 自行压缩与宿主兜底压缩）" },
      `⟲ 压缩 ${Number(stats.compact_ops) || 0}`,
    ),
  );
  for (const [key, label] of STAT_CHIPS) {
    labelled.add(key);
    if (counts[key])
      chips.append(
        el(
          "span",
          { class: "stat-chip", title: MAIN_AGENT_COUNT_TITLE },
          `${label} ${counts[key]}`,
        ),
      );
    if (key === "llm_call" && subagentTasks)
      chips.append(
        el(
          "span",
          {
            class: subagentRunning ? "stat-chip run" : "stat-chip",
            title: "仍在运行的子代理 / 本次会话累计启动的子代理",
          },
          `🧩 子代理 ${subagentRunning} 运行 / ${subagentTasks} 累计`,
        ),
      );
  }
  for (const [tool, count] of Object.entries(stats.tool_counts || {})) {
    if (!labelled.has(tool) && tool !== "agent")
      chips.append(
        el(
          "span",
          { class: "stat-chip", title: MAIN_AGENT_COUNT_TITLE },
          `${tool} ${count}`,
        ),
      );
  }
  if (stats.llm_prompt_tokens || stats.llm_completion_tokens) {
    chips.append(
      el(
        "span",
        { class: "stat-chip", title: "主 Agent 累计输入 tokens" },
        `↑ ${fmtTokens(stats.llm_prompt_tokens)}`,
      ),
      el(
        "span",
        { class: "stat-chip", title: "主 Agent 累计输出 tokens" },
        `↓ ${fmtTokens(stats.llm_completion_tokens)}`,
      ),
    );
  } else if (stats.llm_total_tokens) {
    chips.append(
      el(
        "span",
        { class: "stat-chip", title: "主 Agent 累计 tokens" },
        `Σ ${fmtTokens(stats.llm_total_tokens)}`,
      ),
    );
  }
  // Child LLM calls are a separate event stream: shown beside the parent's
  // totals, never folded into them.
  const subagentTokens = Number(stats.subagent_total_tokens) || 0;
  if (subagentTokens) {
    chips.append(
      el(
        "span",
        {
          class: "stat-chip",
          title: `${fmtTokens(stats.subagent_prompt_tokens)} 输入 · ${fmtTokens(stats.subagent_completion_tokens)} 输出，不计入主 Agent 累计`,
        },
        `🧩 子代理 Σ ${fmtTokens(subagentTokens)}`,
      ),
    );
  }
  return chips;
}

function injectDraftKey(experimentId, sessionKey) {
  return `${experimentId}\0${sessionKey}`;
}

function injectMessageEnabled(detail, session) {
  const status = (detail && detail.status) || {};
  const kind = session && session.kind;
  const sessionKey = session && session.key;
  return Boolean(
    kind === "research" && detail && detail.injectable && sessionKey && status.session_key === sessionKey,
  );
}

function injectMessageDisableReason(detail, session) {
  if (injectMessageEnabled(detail, session)) return "";
  const state = (detail && detail.state) || "";
  if (state === "paused") return "实验已暂停。请先恢复运行后再发送。";
  if (TERMINAL_INJECT_STATES.has(state))
    return "会话已结束，无法发送。";
  return "当前没有可接收消息的 Agent 会话。";
}

function buildInjectMessagePayload(sessionKey, text, interrupt) {
  return {
    action: "inject_message",
    session_key: sessionKey,
    text,
    interrupt: Boolean(interrupt),
  };
}

function validateInjectMessageText(text) {
  const value = String(text ?? "");
  if (!value.trim()) return { ok: false, error: "消息不能为空" };
  if ([...value].length > INJECT_MESSAGE_MAX_CHARS)
    return {
      ok: false,
      error: `消息不能超过 ${INJECT_MESSAGE_MAX_CHARS} 个字符`,
    };
  return { ok: true, text: value };
}

function inboxQueueSummary(inbox) {
  const pending = Number((inbox && inbox.pending_count) || 0);
  const ids = Array.isArray(inbox && inbox.queued_ids)
    ? inbox.queued_ids.map(String)
    : [];
  return { pending_count: pending, queued_ids: ids };
}

function injectMessagePanel(detail, session) {
  const enabled = injectMessageEnabled(detail, session);
  const reason = injectMessageDisableReason(detail, session);
  const draftKey = injectDraftKey(detail.experiment_id, session.key);
  const queue = inboxQueueSummary(detail.inbox);
  const textarea = el("textarea", {
    class: "directive inject-input",
    maxlength: String(INJECT_MESSAGE_MAX_CHARS),
    placeholder: "写入给当前 Agent 的消息……",
  });
  if (injectDrafts.has(draftKey)) textarea.value = injectDrafts.get(draftKey);
  const count = el("span", { class: "inject-count" });
  const updateCount = () => {
    count.textContent = `${[...textarea.value].length} / ${INJECT_MESSAGE_MAX_CHARS}`;
    injectDrafts.set(draftKey, textarea.value);
  };
  textarea.addEventListener("input", updateCount);
  updateCount();
  const sendBtn = el(
    "button",
    { type: "button", class: "btn primary" },
    "发送",
  );
  const interruptBtn = el(
    "button",
    {
      type: "button",
      class: "btn",
      title:
        "只跳过尚未开始的工具，不会取消已在途的模型调用或已开始的工具。",
    },
    "发送并打断",
  );
  const setBusy = (busy) => {
    const locked = busy || !enabled;
    textarea.disabled = locked;
    sendBtn.disabled = locked;
    interruptBtn.disabled = locked;
  };
  setBusy(false);
  const submit = async (interrupt) => {
    const checked = validateInjectMessageText(textarea.value);
    if (!checked.ok) {
      toast(checked.error, true);
      return;
    }
    const previous = textarea.value;
    setBusy(true);
    injectDrafts.delete(draftKey);
    const ok = await sendControlAction(
      detail.experiment_id,
      buildInjectMessagePayload(session.key, checked.text, interrupt),
      INJECT_MESSAGE_QUEUED_NOTE,
    );
    if (!ok) {
      injectDrafts.set(draftKey, previous);
      if (textarea.isConnected) {
        textarea.value = previous;
        updateCount();
        setBusy(false);
      }
    }
  };
  sendBtn.addEventListener("click", () => submit(false));
  interruptBtn.addEventListener("click", () => submit(true));
  return el(
    "div",
    { class: "panel inject-message section-gap" },
    el("h4", {}, "发给当前 Agent"),
    enabled ? null : el("div", { class: "hint warn" }, reason),
    queue.pending_count > 0
      ? el(
          "div",
          { class: "inject-queue" },
          `排队 ${queue.pending_count} 条${
            queue.queued_ids.length ? `：${queue.queued_ids.join(", ")}` : ""
          }`,
        )
      : null,
    textarea,
    el("div", { class: "inject-meta" }, count),
    el("div", { class: "control-bar" }, sendBtn, interruptBtn),
  );
}

function liveTracePanel(detail, session) {
  const panel = el(
    "div",
    { class: "panel section-gap" },
    el("h4", {}, `实时 Agent Trace · ${sessionLabel(session.key)}`),
  );
  const statsHost = el("div", {});
  const box = el("div", { class: "trace-box" });
  const auto = el("input", { type: "checkbox", checked: "checked" });
  panel.append(
    el(
      "div",
      { class: "trace-tools" },
      el("span", { class: "badge state-running_session" }, "实时"),
      el("label", {}, auto, " 自动滚动"),
    ),
    statsHost,
    box,
  );

  const experimentId = encodeURIComponent(detail.experiment_id);
  const runId = String((detail.status || {}).run_ref || "");
  const query = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  // Claim before the first await so the initial refreshBlocks and
  // pollStats→refreshBlocks cannot both construct an EventSource.
  let streamOpening = false;
  let streamDone = false;
  let lastBlocks = "";
  let refreshTimer = 0;
  const refreshBlocks = async () => {
    const claimStream = !streamOpening;
    if (claimStream) streamOpening = true;
    try {
      const page = await api(
        `/api/experiments/${experimentId}/trace/blocks${query}`,
      );
      // The panel may have been replaced while the request was in flight;
      // a stream opened now would outlive the page that owns liveSources.
      if (!box.isConnected) return;
      lastBlocks = renderTraceBlocks(box, page.blocks || [], {
        truncated: Boolean(page.history_truncated),
        eof: streamDone,
        previous: lastBlocks,
        detail,
        runRef: runId,
      });
      if (auto.checked) {
        const scroller = box.querySelector(".trace-box-scroll") || box;
        scroller.scrollTop = scroller.scrollHeight;
      }
      if (claimStream) openStream(Number(page.next_offset) || 0);
    } catch {
      if (claimStream && box.isConnected) openStream(0);
    }
  };
  const scheduleRefresh = () => {
    if (refreshTimer) return;
    refreshTimer = window.setTimeout(() => {
      refreshTimer = 0;
      refreshBlocks();
    }, 400);
  };
  const openStream = (offset) => {
    const separator = query ? "&" : "?";
    const source = new EventSource(
      `/api/experiments/${experimentId}/trace/stream${query}${separator}offset=${offset}`,
    );
    liveSources.push(source);
    source.onmessage = () => scheduleRefresh();
    source.addEventListener("eof", () => {
      streamDone = true;
      refreshBlocks();
      source.close();
    });
  };
  refreshBlocks();

  // What the worker is doing is the control panel's line; the trace keeps
  // its own clocks ticking and its counters fresh.
  const pollStats = async () => {
    try {
      const stats = await api(
        `/api/experiments/${experimentId}/trace/stats${query}`,
      );
      statsHost.replaceChildren(statsChipsRow(stats));
    } catch {
      /* trace may not exist during PIT/Sandbox preparation */
    }
    await refreshBlocks();
  };
  liveTimers.push(
    setInterval(() => tickElapsedClocks(box), 1000),
    setPollInterval(pollStats, 5000),
  );
  pollStats();
  return panel;
}

/* Mirrors traces.MAX_BLOCK_READ_BYTES: a larger window is refused outright. */
const MAX_TRACE_BLOCK_BYTES = 32 * 1024 * 1024;

/* Replay loader: one backend projection, plus raw .jsonl download. */
function traceReplayNode(experimentId, runId, detail) {
  const box = el("div", { class: "trace-box" });
  const info = el("span", { class: "hint flush" }, "");
  const moreButton = el(
    "button",
    { type: "button", class: "btn small", hidden: "" },
    "继续加载",
  );
  let loadedBlocks = 0,
    eof = false,
    loading = false,
    windowBytes = 0;
  function syncMore() {
    moreButton.disabled = loading;
    moreButton.hidden = eof || !loadedBlocks;
  }
  async function loadBatch() {
    if (loading || eof) return;
    loading = true;
    syncMore();
    try {
      const extra = windowBytes
        ? `&offset=0&max_bytes=${windowBytes}`
        : "";
      const data = await api(
        `/api/experiments/${encodeURIComponent(experimentId)}/trace/blocks?run_id=${encodeURIComponent(runId)}${extra}`,
      );
      const blocks = data.blocks || [];
      renderTraceBlocks(box, blocks, {
        truncated: Boolean(data.history_truncated),
        eof: Boolean(data.eof),
        detail,
        runRef: runId,
      });
      loadedBlocks = blocks.length;
      // D2: the server rejects a window above its own cap with a 422.
      windowBytes = Math.min(
        (Number(data.next_offset) || 0) + 512 * 1024,
        MAX_TRACE_BLOCK_BYTES,
      );
      eof = Boolean(data.eof);
      info.textContent = `已加载 ${loadedBlocks} 个展示块${eof ? "（全部）" : ""}`;
    } catch (error) {
      info.textContent = `加载失败：${error.message}`;
    } finally {
      loading = false;
      syncMore();
    }
  }
  moreButton.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    loadBatch();
  });
  const download = el(
    "a",
    {
      class: "btn small",
      href: `/api/experiments/${encodeURIComponent(experimentId)}/trace/download?run_id=${encodeURIComponent(runId)}`,
    },
    "⬇ 下载完整 .jsonl",
  );
  const body = el(
    "div",
    { class: "trace-replay-body", hidden: "" },
    el("div", { class: "control-bar" }, moreButton, download, info),
    box,
  );
  const toggle = el(
    "button",
    { type: "button", class: "trace-replay-toggle" },
    "Agent Trace（回放）",
  );
  const wrap = el("div", { class: "trace-replay" }, toggle, body);
  toggle.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const open = wrap.classList.toggle("open");
    body.hidden = !open;
    if (open && !loadedBlocks && !loading) loadBatch();
  });
  return wrap;
}

function lazyDetails(summaryText, build, key) {
  const details = el("details", {}, el("summary", {}, summaryText));
  if (key) details.dataset.key = key;
  details.addEventListener("toggle", () => {
    if (details.open && !details.__filled) {
      details.__filled = true;
      details.append(build());
    }
  });
  return details;
}

const SUBAGENT_STATUS_LABELS = new Map([
  ["started", "已启动"],
  ["running", "进行中"],
  ["completed", "已完成"],
  ["exhausted", "回合用尽"],
  ["timeout", "超时"],
  ["error", "失败"],
  ["cancelled", "已取消"],
  ["refused", "服务方拒绝"],
]);
const TERMINAL_SUBAGENT_STATUS = new Set([
  "completed",
  "exhausted",
  "timeout",
  "error",
  "cancelled",
  "refused",
]);

function isRunningSubagent(block) {
  if (!block || block.kind !== "subagent") return false;
  if (String(block.phase || "") === "ended") return false;
  return !TERMINAL_SUBAGENT_STATUS.has(String(block.status || ""));
}

/* Elapsed readouts carry their own bounds in dataset, so one panel-level
   ticker updates every clock in the box — the trace re-renders on each poll,
   and a per-node interval would leak one timer per rebuild. */
function elapsedClockNode(startedAt, endedAt, className = "hint") {
  const from = Date.parse(startedAt || "");
  if (!Number.isFinite(from)) return null;
  const node = el("span", { class: className });
  node.dataset.elapsedFrom = String(from);
  const to = Date.parse(endedAt || "");
  if (Number.isFinite(to)) node.dataset.elapsedTo = String(to);
  tickElapsedClocks(node);
  return node;
}

function tickElapsedClocks(root) {
  if (!root) return;
  const nodes = root.dataset && root.dataset.elapsedFrom
    ? [root]
    : root.querySelectorAll("[data-elapsed-from]");
  for (const node of nodes) {
    const from = Number(node.dataset.elapsedFrom);
    const to = node.dataset.elapsedTo
      ? Number(node.dataset.elapsedTo)
      : Date.now();
    node.textContent = `⏱ ${fmtDuration((to - from) / 1000)}`;
  }
}

function subagentClockNode(block, className = "hint") {
  return elapsedClockNode(
    block.started_at || block.ts,
    isRunningSubagent(block) ? "" : block.ended_at,
    className,
  );
}

/* Turns and LLM calls differ when a sub-agent is forced to write a closing
   summary after its last turn, so both are shown. */
function subagentProgressParts(block) {
  const parts = [];
  const turns = Number(block.turns) || 0;
  const llmCalls = Number(block.llm_calls) || 0;
  const toolCalls = Number(block.tool_calls) || 0;
  if (turns || llmCalls) parts.push(`${turns} 回合 · 模型 ${llmCalls} 次`);
  if (toolCalls) parts.push(`工具 ${toolCalls} 次`);
  const total = Number((block.usage || {}).total_tokens) || 0;
  if (total) parts.push(`Σ ${fmtTokens(total)}`);
  return parts;
}

function subagentUsageTitle(block) {
  const usage = block.usage || {};
  const prompt = Number(usage.prompt_tokens) || 0;
  const completion = Number(usage.completion_tokens) || 0;
  if (!prompt && !completion) return "";
  return `${fmtTokens(prompt)} 输入 · ${fmtTokens(completion)} 输出，不计入主 Agent 累计`;
}

const TOOL_STATUS_LABELS = new Map([
  ["running", "进行中"],
  ["failed", "失败"],
  ["ok", "已完成"],
]);

function subagentLastToolLabel(block) {
  const last = block.last_tool || null;
  const name = last && last.name ? String(last.name) : "";
  if (!name) return "";
  const status = TOOL_STATUS_LABELS.get(String(last.status || "")) || "";
  return `最近工具 ${name}${status ? ` · ${status}` : ""}`;
}

/* One block per running child, pinned at the bottom edge of the trace box
   while its card sits far above the auto-scrolled tail. The scroll shrinks
   above the dock, so the latest entry is never covered, and each block is
   the same readout as that child's card — drawn from the same per-task
   block, so the two never disagree. It goes when no child runs. */
function runningSubagentDock(blocks, detail, runRef) {
  const running = (blocks || []).filter(isRunningSubagent);
  if (!running.length) return null;
  return el(
    "div",
    { class: "trace-subagent-dock" },
    ...running.map((block) => subagentDockBlock(block, detail, runRef)),
  );
}

/* The dock's pinned block is one button over the child's whole readout; the
   card at the call position instead makes its own head row the control, so
   the card keeps its progress line as plain text. Either click opens that
   child's own Trace. */
function subagentDockBlock(block, detail, runRef) {
  return el(
    "button",
    {
      type: "button",
      class: "trace-block subagent running trace-dock-block",
      title: "打开子代理 Trace",
      onclick: () => openSubagentTrace(detail, runRef, block),
    },
    subagentSummaryNode(block, detail),
  );
}

/* The child's own Trace, opened from its card or from the dock's pinned
   block: its turns, tool calls, wrap-up and final report, rendered by the
   same block renderer as the parent trace. It is a modal over the parent —
   the parent's scroll position and open folds stay exactly as they were, and
   closing returns to them. One box for the modal's lifetime, so a refresh
   keeps the folds the reader opened; while the child runs the records
   refresh every five seconds and the clocks every second, and both stop when
   it ends or the modal closes. */
async function openSubagentTrace(detail, runRef, block) {
  const taskId = String((block && block.task_id) || "");
  if (!taskId || !detail || !detail.experiment_id) return;
  const query = runRef ? `?run_id=${encodeURIComponent(runRef)}` : "";
  const head = el("div", {}, el("div", { class: "loading" }, "加载子代理 Trace…"));
  const box = el("div", { class: "trace-box subagent-trace-box" });
  const body = el("div", { class: "subagent-trace" }, head, box);
  showModal(
    `🧩 子代理 Trace · ${String(block.role || "子代理")}`,
    body,
    [el("button", { class: "btn", onclick: closeModal }, "关闭")],
    "subagent-modal",
  );
  let previousBlocks = "";
  const load = async () => {
    if (!body.isConnected) return false;
    let payload;
    try {
      payload = await api(
        `/api/experiments/${encodeURIComponent(detail.experiment_id)}/trace/subagents/${encodeURIComponent(taskId)}${query}`,
      );
    } catch (error) {
      head.replaceChildren(el("div", { class: "empty" }, `加载失败：${error.message}`));
      return false;
    }
    head.replaceChildren(subagentTraceHead(payload, detail));
    previousBlocks = renderTraceBlocks(box, payload.blocks || [], {
      detail,
      previous: previousBlocks,
    });
    if (!(payload.blocks || []).length)
      box.replaceChildren(el("div", { class: "empty" }, "该子代理尚未产生可展示的回合。"));
    return isRunningSubagent(payload.header || block);
  };
  if (!(await load())) return;
  const clock = setInterval(() => {
    if (body.isConnected) tickElapsedClocks(body);
    else clearInterval(clock);
  }, 1000);
  const poll = setPollInterval(async () => {
    if (!body.isConnected || !(await load())) {
      clearInterval(poll);
      clearInterval(clock);
    }
  }, 5000);
  liveTimers.push(clock, poll);
}

function subagentTraceHead(payload, detail) {
  const header = payload.header || {};
  const status = String(header.status || "started");
  const statusLabel = SUBAGENT_STATUS_LABELS.get(status) || status;
  const progress = subagentProgressParts(header);
  const wrap = el("div", {});
  wrap.append(
    el(
      "div",
      { class: "subagent-trace-head" },
      el(
        "span",
        { class: `type subagent ${status}` },
        `🧩 ${String(header.role || "子代理")} · ${statusLabel}`,
      ),
      header.description ? el("span", {}, String(header.description)) : null,
      subagentHeadMetaNode(header, detail),
    ),
  );
  if (progress.length)
    wrap.append(
      el(
        "div",
        { class: "hint", title: subagentUsageTitle(header) || null },
        progress.join(" · "),
      ),
    );
  if (header.error)
    wrap.append(el("div", { class: "hint warn" }, `错误：${header.error}`));
  return wrap;
}

/* The trace, one node per block. A sub-agent's card stands at the call that
   launched it: the projection updates that block in place as the child's
   events arrive, so a re-render draws it with its latest counters and tool
   wherever it stands, and while the child runs the dock pins that same block
   at the bottom edge. */
function renderTraceBlocks(box, blocks, { truncated, eof, previous, detail, runRef } = {}) {
  const serialized = JSON.stringify({
    blocks: blocks || [],
    truncated: Boolean(truncated),
    eof: Boolean(eof),
  });
  if (previous && serialized === previous) return previous;
  const open = new Set(
    [...box.querySelectorAll("details[open]")]
      .map((node) => node.dataset.key)
      .filter(Boolean),
  );
  const fragment = document.createDocumentFragment();
  if (truncated)
    fragment.append(
      el("div", { class: "hint", title: "完整记录请下载原始 JSONL" }, "仅显示当前窗口"),
    );
  const scroll = el("div", { class: "trace-box-scroll" });
  const appendNode = (host, block, index) => {
    const node = traceBlockNode(block, index, detail, runRef);
    for (const details of node.querySelectorAll("details[data-key]")) {
      if (open.has(details.dataset.key)) details.open = true;
    }
    host.append(node);
  };
  (blocks || []).forEach((block, index) => appendNode(scroll, block, index));
  if (eof) scroll.append(el("div", { class: "hint" }, "—— trace 结束 ——"));
  fragment.append(scroll);
  const dock = runningSubagentDock(blocks, detail, runRef);
  if (dock) fragment.append(dock);
  box.replaceChildren(fragment);
  tickElapsedClocks(box);
  return serialized;
}

function traceBlockNode(block, index, detail, runRef) {
  const kind = String((block && block.kind) || "");
  const node = el("div", { class: `trace-block ${kind}` });
  try {
    if (kind === "agent_output") renderAgentOutputBlock(node, block, detail);
    else if (kind === "tool_group") renderToolGroupBlock(node, block, index);
    else if (kind === "subagent")
      renderSubagentBlock(node, block, detail, runRef);
    else if (kind === "user") renderUserBlock(node, block);
    else if (kind === "raw") renderRawBlock(node, block);
    else if (kind === "marker") renderMarkerBlock(node, block);
    else if (kind === "summary") renderSummaryBlock(node, block);
    else if (kind === "compaction") renderCompactionBlock(node, block, index);
    else if (kind === "notice") renderNoticeBlock(node, block);
    else node.append(el("div", { class: "hint" }, "未知展示块"));
  } catch {
    node.append(el("div", { class: "hint" }, "该展示块无法渲染"));
  }
  return node;
}

function parentReasoningLabel(detail) {
  const params = (detail && detail.params) || {};
  if (params.no_thinking) return "off";
  return params.reasoning_effort || "";
}

function renderAgentOutputBlock(node, block, detail) {
  const effort = parentReasoningLabel(detail);
  const model = String((block && block.model) || "").trim();
  const turn = Number(block.turn) || 0;
  const title = turn
    ? [`第 ${turn} 回合`, model].filter(Boolean).join(" · ")
    : ["Agent", model, effort ? `推理 ${effort}` : ""].filter(Boolean).join(" · ");
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: "type agent_output" }, title),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
  );
  const text = String(block.text || "");
  if (text) node.append(el("div", { class: "llm-content" }, text));
  const contentChars = Number(block.content_chars) || 0;
  if (!text && contentChars)
    node.append(
      el("div", { class: "hint" }, `模型正文未写入 Trace（${contentChars} 字符）`),
    );
  const reasoningChars = Number(block.reasoning_chars) || 0;
  if (reasoningChars) {
    node.append(
      el(
        "div",
        { class: "hint" },
        `推理过程已折叠（${(reasoningChars / 1000).toFixed(1)}k 字符）`,
      ),
    );
  }
}

function renderToolGroupBlock(node, block, index) {
  const key = `tools:${index}`;
  const details = lazyDetails(
    toolGroupTitle(block),
    () =>
      Array.isArray(block.calls) && block.calls.length
        ? toolCallsNode(block.calls)
        : toolRowsNode(block.tools),
    key,
  );
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: "type tool_group" }, "工具"),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
    details,
  );
}

/* `thinking: "inherit"` means the child ran at the parent's effort: show that
   effective level and say it was inherited, never a bare "inherit". */
function subagentThinkingLabel(block, detail) {
  const own = String((block && block.thinking) || "").trim();
  if (own && own !== "inherit") return own;
  const parent = parentReasoningLabel(detail);
  return parent ? `${parent}（继承）` : "继承父会话";
}

function subagentContextLabel(block) {
  if (block && block.resumed_from) return `续用 ${block.resumed_from}`;
  if (block && block.inherit_context === true) return "继承上下文";
  if (block && block.inherit_context === false) return "独立上下文";
  return "";
}

/* The one place sub-agent launch metadata is spelled out:
   `model · 推理 xhigh · 上限 48 回合 · 独立上下文`. */
function subagentMetaLine(block, detail) {
  const thinking = subagentThinkingLabel(block, detail);
  const turnsLimit = Number(block.turns_limit) || 0;
  return [
    block.model ? String(block.model) : "",
    thinking ? `推理 ${thinking}` : "",
    turnsLimit ? `上限 ${turnsLimit} 回合` : "",
    subagentContextLabel(block),
  ]
    .filter(Boolean)
    .join(" · ");
}

/* `model · 推理 x · 独立上下文 ⏱ 5:21 · 08-28 15:13:20` — the clock is a live
   node, so the separators around it are explicit text nodes rather than a
   flex gap that a wrapped line drops. */
function subagentHeadMetaNode(block, detail) {
  const line = el("span", { class: "hint subagent-meta" });
  const meta = subagentMetaLine(block, detail);
  if (meta) line.append(meta);
  const clock = subagentClockNode(block, "subagent-clock");
  if (clock) {
    if (line.childNodes.length) line.append(" ");
    line.append(clock);
  }
  const launched = block.ts ? fmtTsTime(block.ts) : "";
  if (launched) line.append(line.childNodes.length ? ` · ${launched}` : launched);
  return line.childNodes.length ? line : null;
}

/* What a child reads as, from its one block: role · 状态, task, launch meta
   and the ticking clock on the head, then the progress line — turns, model
   calls, tools, tokens, latest tool. The card at the call position and the
   dock's pinned block share it, so they can never disagree. Spans
   throughout, so the dock can wrap the whole readout in a button; ``open``
   instead makes the head row itself the button, for the card. */
function subagentSummaryNode(block, detail, open = null) {
  const status = String(block.status || block.phase || "started");
  const phase = String(block.phase || "");
  const running = isRunningSubagent(block);
  const statusLabel =
    phase === "ended" || TERMINAL_SUBAGENT_STATUS.has(status)
      ? SUBAGENT_STATUS_LABELS.get(status) || status
      : SUBAGENT_STATUS_LABELS.get(status) || "进行中";
  const progress = [
    ...subagentProgressParts(block),
    subagentLastToolLabel(block),
  ].filter(Boolean);
  const headChildren = [
    running ? el("span", { class: "live-dot", "aria-hidden": "true" }) : null,
    el(
      "span",
      { class: `type subagent ${status}` },
      `🧩 ${String(block.role || "子代理")} · ${statusLabel}`,
    ),
    block.description
      ? el("span", { class: "subagent-task" }, String(block.description))
      : null,
    subagentHeadMetaNode(block, detail),
  ];
  const wrap = el(
    "span",
    { class: "subagent-summary" },
    open
      ? el(
          "button",
          {
            type: "button",
            class: "head subagent-head",
            title: "打开子代理 Trace",
            onclick: open,
          },
          ...headChildren,
        )
      : el("span", { class: "head" }, ...headChildren),
  );
  if (progress.length)
    wrap.append(
      el(
        "span",
        {
          class: `hint${running ? " subagent-progress" : ""}`,
          title: subagentUsageTitle(block) || null,
        },
        progress.join(" · "),
      ),
    );
  return wrap;
}

/* A child's one card at the call that launched it. While it runs the card
   carries the accent, a live dot and its progress, redrawn in place as the
   projection updates the block; finished, it drops the accent and keeps the
   compact card. Its head row is the control that opens the child's own
   Trace. */
function renderSubagentBlock(node, block, detail, runRef) {
  node.classList.toggle("running", isRunningSubagent(block));
  node.append(
    subagentSummaryNode(block, detail, () =>
      openSubagentTrace(detail, runRef, block),
    ),
  );
  if (block.error) node.append(el("div", { class: "hint warn" }, `错误：${block.error}`));
}

/* A line the trace writer could not encode, or one that exceeded the
   per-event cap: shown as recorded rather than dropped from the projection. */
function renderRawBlock(node, block) {
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: "type raw" }, "无法解析的记录"),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
  );
  const text = String(block.text || "");
  if (text) node.append(el("div", { class: "llm-content" }, text));
}

/* A wrap-up prompt or an output-truncation notice recorded for the child. */
function renderMarkerBlock(node, block) {
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: "type marker" }, String(block.label || "标记")),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
  );
  const text = String(block.text || "");
  if (text) node.append(el("div", { class: "hint" }, text));
}

/* A context compaction, drawn as a rule across the trace: who triggered it
   and what it replaced on the line, the summary that now stands for those
   calls behind a fold. A compaction that did not go through says why. */
function renderCompactionBlock(node, block, index) {
  const range = block.replaced_call_range;
  const trigger = block.trigger === "agent" ? "Agent" : "宿主";
  const ok = String(block.status || "") === "ok";
  const parts = [`上下文压缩 · ${trigger}`];
  if (ok && range) parts.push(`替换第 ${range[0]}–${range[1]} 次调用 · ${block.dropped_messages} 条`);
  if (!ok) parts.push(block.error || String(block.status || "未完成"));
  const summary = String(block.summary || "");
  const details = lazyDetails(
    parts.join(" · "),
    () => el("div", { class: "llm-content" }, summary),
    `compact:${index}`,
  );
  details.className = "compaction-fold";
  if (!summary) details.querySelector("summary").classList.add("bare");
  node.classList.toggle("failed", !ok);
  node.append(details);
  if (block.ts) node.append(el("span", { class: "hint flush" }, fmtTsTime(block.ts)));
}

/* The runtime's advisory at three quarters of the compaction threshold. */
function renderNoticeBlock(node, block) {
  const estimated = Number(block.estimated_tokens) || 0;
  const threshold = Number(block.token_threshold) || 0;
  node.append(
    el("span", { class: "notice-mark", "aria-hidden": "true" }, "◔"),
    el(
      "span",
      {},
      threshold
        ? `上下文 ${Math.round((100 * estimated) / threshold)}% · ${fmtTokens(estimated)} / ${fmtTokens(threshold)}`
        : "上下文压缩提示",
    ),
  );
  if (block.ts) node.append(el("span", { class: "hint flush" }, fmtTsTime(block.ts)));
}

function renderSummaryBlock(node, block) {
  const status = String(block.status || "completed");
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: `type subagent ${status}` }, "最终汇报"),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
  );
  const text = String(block.text || "");
  const chars = Number(block.text_chars) || 0;
  node.append(
    text
      ? el("div", { class: "llm-content" }, text)
      : el("div", { class: "hint" }, `汇报正文未写入 Trace（${chars} 字符）`),
  );
}

function toolCallsNode(calls) {
  const list = el("div", { class: "trace-tool-list" });
  for (const call of calls || []) {
    const status = TOOL_STATUS_LABELS.get(String(call.status || "")) || "";
    const turn = Number(call.turn) || 0;
    const row = el(
      "div",
      { class: "trace-tool-call" },
      el(
        "div",
        { class: "tool-brief" },
        [String(call.name || "工具"), turn ? `第 ${turn} 回合` : "", status]
          .filter(Boolean)
          .join(" · "),
      ),
    );
    for (const [key, value] of Object.entries(call.arguments || {}))
      row.append(el("div", { class: "tool-arg" }, `${key}: ${value}`));
    if (call.error)
      row.append(el("div", { class: "hint warn" }, String(call.error)));
    if (call.result)
      row.append(el("div", { class: "tool-result" }, String(call.result)));
    list.append(row);
  }
  if (!list.childNodes.length) list.append(el("div", { class: "hint" }, "无工具"));
  return list;
}

function renderUserBlock(node, block) {
  node.append(
    el(
      "div",
      { class: "head" },
      el("span", { class: "type user" }, "用户"),
      block.ts ? el("span", {}, fmtTsTime(block.ts)) : null,
    ),
  );
  const text = String(block.text || "");
  if (text) node.append(el("div", { class: "llm-content" }, text));
}

function toolGroupTitle(block) {
  const tools = Array.isArray(block.tools) ? block.tools : [];
  const names = tools
    .map((row) => `${row.name} ×${Number(row.count) || 0}`)
    .join(", ");
  const failed = Number(block.failed) || 0;
  const running = Number(block.running) || 0;
  const interrupted = Number(block.interrupted) || 0;
  const bits = [names || "工具"];
  if (failed) bits.push(`${failed} 失败`);
  if (running) bits.push(`${running} 进行中`);
  if (interrupted) bits.push(`${interrupted} 已中断`);
  return bits.join(" · ");
}

function toolRowsNode(tools) {
  const list = el("div", { class: "trace-tool-list" });
  for (const row of tools || []) {
    const parts = [`${row.name} ×${Number(row.count) || 0}`];
    if (row.ok) parts.push(`成功 ${row.ok}`);
    if (row.failed) parts.push(`失败 ${row.failed}`);
    if (row.running) parts.push(`进行中 ${row.running}`);
    if (row.interrupted) parts.push(`中断 ${row.interrupted}`);
    const line = el("div", { class: "tool-brief" }, parts.join("  "));
    if (row.summary) line.append(el("span", {}, `  ${row.summary}`));
    list.append(line);
  }
  if (!list.childNodes.length) list.append(el("div", { class: "hint" }, "无工具"));
  return list;
}

/* ---------------- Step 产物树 ---------------- */

/* Lineage of validated step artifacts across the experiment's research sessions.
   Branches appear when the Agent used step_rollback or validate, or a
   session started from the node its predecessor handed on. Built for large trees: collapsible subtrees, text filter,
   one shared viewport-clamped tooltip (never clipped by the scroll box),
   inline download on every node with a snapshot. */
function stepTreePanel(detail) {
  const host = el("div", {});
  const id = encodeURIComponent(detail.experiment_id);
  // A tree that cannot be read leaves the host empty rather than the pane in
  // an error state: the session's own panels below it are unaffected.
  api(`/api/experiments/${id}/steps`)
    .catch(() => ({ nodes: [] }))
    .then((tree) => {
      if ((tree.nodes || []).length) host.append(stepTreeSection(detail, tree));
    });
  return host;
}

/* Depth-first walk of one lineage, emitting each row with the rails that
   attach it to its parent. Lineage chains dominate these trees (each row
   parents on the previous one; measured trees run 16+ ancestors deep with <=6
   forks), so columns advance ONLY at forks — a chain renders as a straight
   vertical rail, and every parent-child edge is drawn explicitly: "tee"/"last"
   elbows attach fork children, "chain" rails attach an only child to the row
   above, and open sibling rails run past nested subtrees. The caller decides
   which children are visible and which subtrees are collapsed. */
function walkLineage(roots, childrenOf, emit, collapsedOf) {
  const walk = (siblings, guides, forked, inheritedOpen, hasParent) => {
    siblings.forEach((node, index) => {
      const isLast = index === siblings.length - 1;
      const children = childrenOf(node);
      const collapsed = collapsedOf(node);
      // Does this row's rail column stay live below its own row? Either a
      // later sibling branch still hangs below (fork siblings), the ancestor
      // fork's rail passes through (inherited along a chain), or the chain
      // itself continues with an only child.
      const open = forked ? !isLast : inheritedOpen;
      const continues = !collapsed && children.length === 1;
      emit(node, {
        guides,
        connector: !hasParent
          ? ""
          : forked
            ? open || continues
              ? "tee"
              : "last"
            : open || continues
              ? "chain"
              : "chain end",
        childCount: children.length,
        collapsed,
      });
      if (collapsed) return;
      const childForked = children.length > 1;
      // A fork opens a new column; this row's column keeps its rail through
      // the nested subtree while `open` (sibling/ancestor rail).
      walk(
        children,
        childForked && hasParent ? [...guides, open] : guides,
        childForked,
        open,
        true,
      );
    });
  };
  walk(roots, [], false, false, false);
}

/* The rail columns of one row, as the elements every lineage row starts with. */
function lineageRails(guides, connector) {
  return [
    ...guides.map((open) =>
      el("span", { class: `step-rail${open ? " open" : ""}` }),
    ),
    connector ? el("span", { class: `step-rail ${connector}` }) : null,
  ];
}

function stepTreeSection(detail, payload) {
  const nodes = payload.nodes;
  const ids = new Set(nodes.map((node) => node.node_id));
  const byParent = new Map();
  for (const node of nodes) {
    const key =
      node.parent_node_id && ids.has(node.parent_node_id)
        ? node.parent_node_id
        : "";
    if (!byParent.has(key)) byParent.set(key, []);
    byParent.get(key).push(node);
  }
  const state = { collapsed: new Set(), filter: "" };
  const rows = el("div", { class: "step-tree", onscroll: hideStepTip });
  const summary = el("span", { class: "hint flush push-right" });
  const validated = nodes.filter((node) => node.complete_validation).length;

  const haystack = (node) =>
    [
      node.node_id,
      node.session_key,
      node.result_name,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();

  const render = () => {
    hideStepTip();
    rows.innerHTML = "";
    const query = state.filter.trim().toLowerCase();
    let visible = new Set(nodes.map((node) => node.node_id));
    if (query) {
      // Matches plus their ancestors, so hits keep their lineage context.
      const parentOf = new Map(
        nodes.map((node) => [node.node_id, node.parent_node_id]),
      );
      visible = new Set();
      for (const node of nodes) {
        if (!haystack(node).includes(query)) continue;
        let cursor = node.node_id;
        while (cursor && ids.has(cursor) && !visible.has(cursor)) {
          visible.add(cursor);
          cursor = parentOf.get(cursor);
        }
      }
    }
    const childrenOf = (node) =>
      (byParent.get(node.node_id) || []).filter((child) =>
        visible.has(child.node_id),
      );
    walkLineage(
      (byParent.get("") || []).filter((node) => visible.has(node.node_id)),
      childrenOf,
      (node, rails) =>
        rows.append(
          stepTreeRow(detail, payload, node, {
            ...rails,
            toggle: () => {
              if (state.collapsed.has(node.node_id))
                state.collapsed.delete(node.node_id);
              else state.collapsed.add(node.node_id);
              render();
            },
          }),
        ),
      // A filter overrides manual collapse: hits must never be hidden.
      (node) => !query && state.collapsed.has(node.node_id),
    );
    if (!rows.children.length)
      rows.append(el("div", { class: "empty" }, "没有命中的节点"));
    const failed = nodes.length - validated;
    summary.textContent = query
      ? `命中 ${visible.size} / ${nodes.length} 节点`
      : `${validated} 已验证${failed ? ` · ${failed} 失败` : ""} · 共 ${nodes.length} 节点`;
  };

  const filterInput = el("input", {
    class: "input step-filter",
    type: "search",
    placeholder: "筛选会话 / 节点 / 结果名…",
    oninput: (event) => {
      state.filter = event.target.value;
      render();
    },
  });
  const toolbar = el(
    "div",
    { class: "step-toolbar" },
    filterInput,
    el(
      "button",
      {
        class: "btn small",
        onclick: () => {
          state.collapsed = new Set();
          render();
        },
      },
      "全部展开",
    ),
    el(
      "button",
      {
        class: "btn small",
        onclick: () => {
          state.collapsed = new Set(
            nodes
              .filter((node) => (byParent.get(node.node_id) || []).length)
              .map((node) => node.node_id),
          );
          render();
        },
      },
      "全部折叠",
    ),
    summary,
  );
  render();
  // No section-gap: the tree opens the pane, whose flex gap is the only
  // spacing between its cards.
  return el("div", { class: "panel" }, el("h4", {}, "Step 产物树"), toolbar, rows);
}

function stepTreeRow(
  detail,
  payload,
  node,
  { guides, connector, childCount, collapsed, toggle },
) {
  const metrics = node.metrics || {};
  const failed = node.status === "failed";
  const zipUrl = `/api/experiments/${encodeURIComponent(detail.experiment_id)}/steps/${encodeURIComponent(node.node_id)}/source.zip`;
  const badges = [];
  if (node.is_current)
    badges.push(
      el("span", { class: "badge state-running_session" }, "当前位置"),
    );
  if (node.registered)
    badges.push(el("span", { class: "badge state-completed" }, "已定版"));
  if (failed) badges.push(el("span", { class: "badge state-failed" }, "失败"));
  const actions = el("span", { class: "step-actions" });
  if (node.has_snapshot) {
    actions.append(
      el(
        "a",
        {
          class: "btn small",
          href: zipUrl,
          title: "下载该版本完整源代码与验证明细",
          onclick: (event) => event.stopPropagation(),
        },
        "下载",
      ),
    );
  }
  const row = el(
    "div",
    {
      class: `step-node${failed ? " failed" : ""}`,
      onclick: () => {
        hideStepTip();
        openStepNodeModal(detail, payload, node);
      },
      onmouseenter: (event) => showStepTip(detail, node, event.currentTarget),
      onmouseleave: hideStepTip,
    },
    // Lineage rails: ancestor columns (open = a later sibling still hangs
    // below), then this row's own connector to its parent.
    ...lineageRails(guides, connector),
    childCount
      ? el(
          "button",
          {
            class: "step-toggle",
            title: collapsed ? `展开 ${childCount} 个子节点` : "折叠子树",
            onclick: (event) => {
              event.stopPropagation();
              hideStepTip();
              toggle();
            },
          },
          collapsed ? "▸" : "▾",
        )
      : el("span", { class: "step-toggle leaf" }, "·"),
    el(
      "span",
      { class: "step-label" },
      [node.session_key ? sessionLabel(node.session_key) : null, node.result_name || node.node_id]
        .filter(Boolean)
        .join(" · "),
    ),
    collapsed ? el("span", { class: "step-chip" }, `+${childCount}`) : null,
    Number.isFinite(metrics.total_return)
      ? el(
          "span",
          { class: `step-chip ${signCls(metrics.total_return)}` },
          fmtPct(metrics.total_return),
        )
      : null,
    Number.isFinite(metrics.sharpe)
      ? el(
          "span",
          { class: "step-chip" },
          `S ${Number(metrics.sharpe).toFixed(2)}`,
        )
      : null,
    ...badges,
    el("span", { class: "step-time" }, fmtTs(node.created_at)),
    actions,
  );
  return row;
}

/* One shared fixed-position tooltip: immune to the tree's overflow clipping
   and cheaper than a hidden card per row on large trees. pointer-events:none
   so it never steals hover from the rows underneath. */
function showStepTip(detail, node, row) {
  let tip = document.getElementById("step-tip");
  if (!tip) {
    tip = el("div", { id: "step-tip" });
    document.body.append(tip);
  }
  const m = node.metrics || {};
  const line = (k, v) =>
    el(
      "div",
      { class: "step-tip-line" },
      el("span", { class: "k" }, `${k}：`),
      String(v),
    );
  tip.innerHTML = "";
  tip.append(
    el("div", { class: "step-tip-title" }, node.node_id),
    node.session_key ? line("会话", sessionLabel(node.session_key)) : null,
    line("验证收益", fmtPct(m.total_return)),
    line("多头收益", fmtPct(m.long_return)),
    line(
      "Sharpe",
      m.sharpe === undefined || m.sharpe === null
        ? "—"
        : Number(m.sharpe).toFixed(2),
    ),
    line("最大回撤", fmtPct(m.max_drawdown)),
    line("记录于", fmtTs(node.created_at)),
    node.registered ? line("定版", "本节点是定版产物") : null,
    node.status === "failed" ? line("失败原因", node.error || "—") : null,
    node.has_snapshot ? null : line("快照", "无（失败尝试不留产物）"),
  );
  tip.style.display = "block";
  const rect = row.getBoundingClientRect();
  const margin = 8;
  tip.style.left = `${Math.max(margin, Math.min(rect.left + 24, window.innerWidth - tip.offsetWidth - margin))}px`;
  let top = rect.bottom + 4;
  if (top + tip.offsetHeight > window.innerHeight - margin)
    top = rect.top - tip.offsetHeight - 4;
  tip.style.top = `${Math.max(margin, top)}px`;
}

function hideStepTip() {
  const tip = document.getElementById("step-tip");
  if (tip) tip.style.display = "none";
}

function openStepNodeModal(detail, payload, node) {
  const m = node.metrics || {};
  const zipUrl = `/api/experiments/${encodeURIComponent(detail.experiment_id)}/steps/${encodeURIComponent(node.node_id)}/source.zip`;
  const body = el(
    "div",
    {},
    el(
      "table",
      { class: "kv" },
      kvRow("节点", node.node_id),
      node.session_key ? kvRow("会话", sessionLabel(node.session_key)) : null,
      kvRow(
        "验证收益",
        el("span", { class: signCls(m.total_return) }, fmtPct(m.total_return)),
      ),
      kvRow("多头收益", fmtPct(m.long_return)),
      kvRow(
        "Sharpe",
        m.sharpe === undefined || m.sharpe === null
          ? "—"
          : Number(m.sharpe).toFixed(2),
      ),
      kvRow("最大回撤", fmtPct(m.max_drawdown)),
      kvRow("记录时间", fmtTs(node.created_at)),
      node.registered ? kvRow("定版", "本节点是定版产物") : null,
      node.status === "failed" ? kvRow("失败原因", node.error || "—") : null,
      kvRow("附件", (node.attachments || []).join("、") || "—"),
      kvRow("revision", el("code", {}, String(node.strategy_ref || "—"))),
    ),
    node.has_snapshot
      ? null
      : el("p", { class: "hint" }, "失败尝试不保存产物快照。"),
  );
  const buttons = [el("button", { class: "btn", onclick: closeModal }, "关闭")];
  if (node.has_snapshot)
    buttons.push(el("a", { class: "btn", href: zipUrl }, "下载源码 + 结果"));
  showModal("Step 节点详情", body, buttons);
}

function kvRow(key, value) {
  return el("tr", {}, el("td", {}, key), el("td", {}, value));
}

/* Per-year breakdown of one replay (stats.sub_windows): the same
   figures as the whole window, one row per year. "部分" marks a year the
   window does not span end to end; 超额 is against the experiment's benchmark. */
function subWindowSection(title, rows) {
  if (!Array.isArray(rows) || !rows.length) return null;
  return el(
    "div",
    { class: "section-gap" },
    el("h4", { class: "subsection-title" }, title),
    dataTable(
      [
        { label: "年度" },
        { label: "收益", num: true, title: "年度开盘权益起算的区间收益" },
        { label: "超额", num: true, title: "相对本实验基准指数的超额收益" },
        { label: "Sharpe", num: true, title: "年度内日收益的年化 Sharpe" },
        { label: "回撤", num: true, title: "年度内峰谷回撤" },
        { label: "换手", num: true, title: "成交名义额 / 初始资金" },
        { label: "笔数", num: true, title: "已实现平仓笔数" },
        { label: "交易日", num: true },
      ],
      rows.map((row) => [
        [
          `${row.label || "—"}${row.partial ? " ·部分" : ""}`,
          el(
            "span",
            { class: "mode-note" },
            ` ${fmtPeriodRange(`${row.start}..${row.end}`)}`,
          ),
        ],
        { value: fmtPct(row.return), cls: signCls(row.return) },
        { value: fmtPct(row.excess_return), cls: signCls(row.excess_return) },
        { value: fmtSharpe(row.sharpe), cls: signCls(row.sharpe) },
        fmtPct(row.max_drawdown),
        fmtSharpe(row.turnover),
        row.trade_count,
        row.trade_days,
      ]),
    ),
  );
}

/* Barra-lite style validation card: the strategy's own factor loadings + holdings
   style tilts (signed percentile deviation, [-1,1]) + SW industry weights. */
function styleCard(expId, result) {
  const host = el(
    "div",
    { class: "section-gap" },
    el("h4", { class: "subsection-title" }, "风格暴露与基准归因（Barra-lite）"),
    el("div", { class: "hint" }, "加载中…"),
  );
  api(
    `/api/experiments/${encodeURIComponent(expId)}/results/${encodeURIComponent(result)}/style`,
  )
    .then((payload) => {
      host.querySelector(".hint").remove();
      // The result exists but carries no usable style artifact: an expected
      // state the backend states outright, unless the sidecar is there and
      // could not be read, which is said as the load failure it is.
      if (payload.available === false) {
        host.append(
          payload.reason === "unreadable"
            ? el("div", { class: "hint warn" }, "风格归因数据读取失败")
            : el("div", { class: "hint" }, "无风格归因数据"),
        );
        return;
      }
      // The strategy's own loadings, as its sidecar's factor regression
      // recorded them: a result stored before the turnover leg has none on
      // it, and its tile is left out rather than shown empty.
      const reg = payload.factor_regression || {};
      const style = payload.style || {};
      const tiles = presentTiles([
        {
          // The experiment's own benchmark, as its sidecar recorded it.
          label: `市场 β（vs ${payload.benchmark?.label || "基准"}）`,
          value: reg.market_beta,
          fmt: fmtSharpe,
          title: reg.method || null,
        },
        { label: "规模载荷", value: reg.size_beta, fmt: fmtSharpe, signed: true, title: "正为偏小盘" },
        { label: "价值载荷", value: reg.value_beta, fmt: fmtSharpe, signed: true, title: "正为偏低估值" },
        { label: "低换手载荷", value: reg.turnover_beta, fmt: fmtSharpe, signed: true, title: "正为偏低换手" },
        { label: "残差跟踪误差", value: reg.tracking_error, fmt: fmtPct },
        { label: "R²", value: reg.r2, fmt: fmtSharpe },
        { label: "样本天数", value: reg.n_days, fmt: String },
      ]);
      if (tiles.length) host.append(statTilesRow(tiles));
      if (!reg.available)
        host.append(
          chipsRow([
            chip(
              `因子回归 · ${STYLE_REASON_LABELS[reg.reason] || "不可算"}`,
              STYLE_REASON_TITLES[reg.reason] || null,
            ),
          ]),
        );
      const tilts = style.tilts;
      if (style.available && tilts) {
        const rows = [
          { label: "市值（+大盘 / −小盘）", value: tilts.size },
          { label: "PB（+高估值 / −低估值）", value: tilts.pb },
          { label: "换手（+高换手 / −低换手）", value: tilts.turnover },
        ];
        const list = el("div", { class: "tilts section-gap" });
        for (const row of rows) {
          const pct = Math.min(Math.abs(row.value), 1) * 50;
          const side = row.value >= 0 ? "left:50%" : `left:${50 - pct}%`;
          list.append(
            el(
              "div",
              { class: "tilt-row" },
              el("span", { class: "tilt-label" }, row.label),
              el(
                "span",
                { class: "tilt-bar" },
                el("span", {
                  class: "tilt-fill",
                  style: `${side};width:${pct}%`,
                }),
              ),
              el(
                "span",
                { class: "tilt-value" },
                (row.value >= 0 ? "+" : "") + Number(row.value).toFixed(2),
              ),
            ),
          );
        }
        host.append(
          list,
          chipsRow([
            chip(`持仓 ${style.days} 日`, "有持仓的交易日数"),
            chip(`日均 ${style.avg_names} 只`),
            chip(`日均多头 ${fmtAmount(style.avg_long_gross)}`, "日均多头持仓市值"),
            ...(style.industries || []).map((row) =>
              chip(`${row.name} ${(row.weight * 100).toFixed(0)}%`, "行业净权重（申万一级）"),
            ),
          ]),
        );
      } else {
        host.append(
          chipsRow([
            chip(
              `风格暴露 · ${STYLE_REASON_LABELS[style.reason] || "不可算"}`,
              STYLE_REASON_TITLES[style.reason] || null,
            ),
          ]),
        );
      }
    })
    .catch((error) => {
      host.querySelector(".hint")?.remove();
      host.append(el("div", { class: "hint" }, `加载失败：${error.message}`));
    });
  return host;
}

/* Why a style figure is absent, as a label on the chip and the full reason
   in its tooltip (environment/replay/style.py). */
const STYLE_REASON_LABELS = {
  factors_unavailable: "无同窗基准或因子腿",
  insufficient_overlapping_days: "重叠交易日不足 8 天",
  factors_collinear: "因子腿共线",
  style_columns_unavailable: "缺市值 / PB / 换手截面",
  no_holdings: "无持仓",
  no_valued_holdings: "持仓无收盘价",
};
const STYLE_REASON_TITLES = {
  factors_unavailable: "回放槽中没有基准指数或因子腿的同窗数据，因子回归为空",
  insufficient_overlapping_days: "同时有基准与各因子腿的交易日不足 8 天，载荷与 R² 不计算",
  factors_collinear: "这些交易日上因子腿共线，载荷与 R² 不计算",
  style_columns_unavailable: "回放槽缺少市值、PB 或换手截面，风格暴露为空",
  no_holdings: "该回测没有持仓，风格暴露为空",
  no_valued_holdings: "该回测的持仓没有可用收盘价，风格暴露为空",
};

/* Render scheduled and matched ISO timestamps in Asia/Shanghai. */
function fmtOrderCell(key, value) {
  if (
    ["decision_time", "execute_at", "matched_at"].includes(key) &&
    typeof value === "string" &&
    value.includes("T")
  ) {
    return fmtTsTime(value) || value;
  }
  return value;
}

// [field, header, numeric column]
const ORDER_TABLE_COLUMNS = [
  ["matched_at", "成交时间"],
  ["execute_at", "计划时间"],
  ["symbol", "代码"],
  ["action", "动作"],
  ["quantity", "数量", true],
  ["price", "价格", true],
  ["status", "状态"],
  ["reason", "拒单原因"],
];

/* Transaction details of one ledger-named replay result: stats tiles, per-day
   amount chart, order table and CSV export. */
function ordersNode(experimentId, result) {
  const base = `/api/experiments/${encodeURIComponent(experimentId)}/results/${encodeURIComponent(result)}`;
  const body = el("div", {}, el("div", { class: "loading" }, "加载交易明细…"));
  api(`${base}/orders`)
    .then((data) => {
      // The server lists the table's first rows (registry.ORDER_TABLE_ROWS).
      const shown = data.rows || [];
      const stats = data.stats || {};
      const byAction = stats.by_action || {};
      body.replaceChildren(
        el(
          "div",
          { class: "control-bar" },
          el("span", { class: "mode-note" }, data.result),
          el("span", { class: "spacer" }),
          data.row_count > shown.length
            ? el(
                "span",
                { class: "mode-note", title: "表格只列出前几条，完整明细请导出 CSV" },
                `前 ${shown.length} / ${data.row_count} 条`,
              )
            : null,
          el("a", { class: "btn small", href: `${base}/orders.csv` }, "⬇ 导出 CSV"),
        ),
        el(
          "div",
          { class: "section-gap" },
          statTilesRow([
            {
              label: "订单 / 成交 / 拒单",
              value: `${stats.orders} / ${stats.filled} / ${stats.rejected}`,
            },
            { label: "成交额", value: fmtAmount(stats.turnover) },
            {
              label: "买 / 卖",
              value: `${byAction.buy || 0} / ${byAction.sell || 0}`,
            },
          ]),
        ),
      );
      const daily = (stats.daily || []).map((d) => ({
        label: String(d.trade_date).slice(4),
        value: d.amount,
      }));
      if (daily.length)
        body.append(
          el("h4", { class: "subsection-title section-gap" }, "逐日成交金额"),
          singleSeriesBarChart(daily, { fmt: fmtAmount, width: 980, height: 200 }),
        );
      if (Object.keys(stats.reject_reasons || {}).length)
        body.append(
          el(
            "div",
            { class: "stats-chips section-gap" },
            ...Object.entries(stats.reject_reasons).map(([reason, count]) =>
              el("span", { class: "stat-chip" }, `拒单 ${reason} ×${count}`),
            ),
          ),
        );
      if (!shown.length) return;
      body.append(
        dataTable(
          ORDER_TABLE_COLUMNS.map(([, label, num]) => ({ label, num })),
          shown.map((row) =>
            ORDER_TABLE_COLUMNS.map(([key]) =>
              key === "price" ? fmtPrice(row[key]) : fmtOrderCell(key, row[key]),
            ),
          ),
          { box: "limit section-gap" },
        ),
      );
    })
    .catch((error) => {
      body.replaceChildren(
        el("div", { class: "hint" }, `无交易明细：${error.message}`),
      );
    });
  return body;
}

/* ---------------- 演化 ----------------
   One stable two-pane layout. The left pane is the curated 精选库 catalogue
   and the right pane is a single viewer/editor surface with a fixed head,
   toolbar and body, so selecting anything swaps only what those three hosts
   contain: the page header, the notice and both pane widths never move.

   The library is a tracked repository directory that an experiment snapshots
   when it is created, so a write here reaches experiments created afterwards,
   and the researcher still commits it. Who may write is settled by how the console is
   reached (loopback bind, or the edge's login gate), not by this page.

   Inside an experiment, 已挂载技能库 is THAT experiment's frozen snapshot: what
   its sessions mount, not what the library holds now. */

let memoryView = null;

function fmtBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes)) return "—";
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

function memoryLibraryPath() {
  const curated = (memoryView && memoryView.payload.curated) || {};
  return curated.library || "configs/skill_library";
}

function sameSelection(left, right) {
  return Boolean(left && right && left.name === right.name);
}

async function renderMemoryPage() {
  const hash = location.hash;
  memoryView = null;
  $main.replaceChildren(pageSkeleton("split"));
  $topbarRight.replaceChildren();
  let payload;
  try {
    payload = await api("/api/memory");
  } catch (error) {
    if (navigatedAway(hash)) return;
    $main.replaceChildren(
      el("div", { class: "empty" }, `加载失败：${error.message}`),
    );
    return;
  }
  if (navigatedAway(hash)) return;
  memoryView = {
    payload,
    filter: "",
    selection: null,
    entry: null,
    loading: false,
    mode: "view", // view | edit | create
    draft: null,
    draftName: "",
    dirty: false,
    feedback: { issue: feedbackState(), skill: feedbackState() },
    countHost: el("span", {}, ""),
    listHost: el("div", { class: "session-list" }),
    headHost: el("div", { class: "memory-pane-head" }),
    toolbarHost: el("div", { class: "control-bar memory-toolbar" }),
    bodyHost: el("div", { class: "memory-pane-body" }),
  };
  // The two inboxes are their own reads, so they fill their hosts while those
  // hosts are still detached: the page is attached once with every section at
  // its own height, instead of painting loading boxes and shrinking onto the
  // answers a moment later. A filter change later fills them in place, where
  // the placeholder is the honest answer.
  await Promise.all([renderFeedback("issue"), renderFeedback("skill")]);
  if (navigatedAway(hash)) return;
  $main.replaceChildren(
    el(
      "div",
      { id: "memory-page" },
      el(
        "div",
        { class: "page-head" },
        el("h2", {}, "演化"),
        el(
          "div",
          { class: "sub", title: "改动作用于此后创建的实验" },
          `默认挂载 ${payload.default_mode || "—"}`,
        ),
      ),
      memorySection(
        "记忆条目",
        null,
        el(
          "div",
          { class: "detail" },
          memoryNavPanel(),
          el(
            "div",
            { class: "panel memory-pane" },
            memoryView.headHost,
            memoryView.toolbarHost,
            memoryView.bodyHost,
          ),
        ),
      ),
      feedbackSection("issue"),
      feedbackSection("skill"),
    ),
  );
  renderMemoryList();
  renderMemoryPane();
}

/* One pattern for every section on this page: a heading, a tooltip for its
   one operational note, then the panels. */
function memorySection(title, note, ...panels) {
  return el(
    "section",
    { class: "memory-section" },
    el("div", { class: "memory-section-head" }, el("h3", { title: note || null }, title)),
    ...panels,
  );
}

/* Two operator inboxes, same shape: every experiment's ledger lines for one
   Agent→operator channel, listed read-only with the evidence folded. Reports
   are answered from the shell, so neither section writes anything. */
const FEEDBACK_CHANNELS = {
  issue: {
    title: "问题反馈",
    note: "处置：scripts/experiments/resolve_feedback.py issue",
    path: "/api/issue-reports",
    loading: "加载问题反馈…",
    empty: "会话没有报告过问题",
    row: issueReportRow,
  },
  skill: {
    title: "技能反馈",
    note: "处置：scripts/experiments/resolve_feedback.py skill",
    path: "/api/skill-feedback",
    loading: "加载技能反馈…",
    empty: "会话没有反驳过挂载条目",
    row: skillFeedbackRow,
  },
};

/* `report_issue` categories, and the researcher's verdict recorded from the
   shell into the same log. */
const ISSUE_CATEGORY_LABELS = {
  tool_output: "工具输出",
  environment: "环境",
  data: "数据",
  docs: "文档",
  other: "其他",
};
const ISSUE_OUTCOME_LABELS = {
  fixed: "已修复",
  not_a_defect: "非缺陷",
  accepted_limitation: "接受的限制",
};

/* `skill_feedback` is negative only: there is no "confirmed" badge to render
   because no session can file one. */
const SKILL_CLAIM_LABELS = { outdated: "过时", wrong: "错误" };
const SKILL_OUTCOME_LABELS = {
  skill_updated: "已更新条目",
  not_a_defect: "非缺陷",
  accepted_limitation: "接受的限制",
};

function feedbackState() {
  return {
    experiment: "",
    resolved: false,
    countHost: el("span", { class: "issue-count" }, ""),
    listHost: el("div", { class: "issue-list" }),
  };
}

function feedbackSection(kind) {
  const channel = FEEDBACK_CHANNELS[kind];
  return memorySection(
    channel.title,
    channel.note,
    el(
      "div",
      { class: "panel" },
      feedbackFilterBar(kind),
      memoryView.feedback[kind].listHost,
    ),
  );
}

/* The list is one bounded newest-first page across every experiment, so
   narrowing to a single experiment is how an older report is reached at all.
   The options are the experiment directories the page bundle lists — the
   same set the reports themselves are read from. */
function feedbackFilterBar(kind) {
  const state = memoryView.feedback[kind];
  const ids = memoryView.payload.experiments || [];
  const select = el(
    "select",
    {
      onchange: (event) => {
        state.experiment = event.target.value;
        renderFeedback(kind);
      },
    },
    el("option", { value: "" }, "全部实验"),
    ...ids.map((id) => el("option", { value: id }, id)),
  );
  const resolved = el("input", { type: "checkbox" });
  if (state.resolved) resolved.checked = true;
  resolved.addEventListener("change", (event) => {
    state.resolved = event.target.checked;
    renderFeedback(kind);
  });
  return el(
    "div",
    { class: "control-bar" },
    el("label", { class: "issue-filter" }, el("span", {}, "实验"), select),
    el("label", { class: "issue-filter" }, resolved, el("span", {}, "显示已处置")),
    el("span", { class: "spacer" }),
    state.countHost,
  );
}

/* One card per report, read top to bottom: the badge opens the first line so
   every card's prose keeps the same left edge, the attribution follows as one
   quiet line, and the raw evidence stays folded behind its own small
   disclosure instead of making the whole card a click target. A resolved
   report keeps its own text untouched and gains the outcome badge plus the
   researcher's note — the two are read together or the card lies. */
function feedbackCard(report, ...lead) {
  const resolved = Boolean(report.outcome);
  return el(
    "article",
    { class: resolved ? "issue-report resolved" : "issue-report" },
    el("p", { class: "issue-line" }, ...lead),
    el(
      "div",
      { class: "issue-meta" },
      issueMetaItem("时间", fmtTs(report.recorded_at)),
      issueMetaItem("实验", report.experiment_id || "—"),
      issueMetaItem(
        "会话",
        report.session_label ? sessionLabel(report.session_label) : "—",
      ),
    ),
    resolved
      ? el(
          "p",
          { class: "issue-resolution" },
          el("span", { class: "k" }, `处置于 ${fmtTs(report.resolved_at)}`),
          report.resolution || "—",
        )
      : null,
    el(
      "details",
      { class: "issue-evidence" },
      el("summary", {}, "证据"),
      el("pre", { class: "issue-evidence-body" }, report.evidence || "—"),
    ),
  );
}

function outcomeBadge(report, labels) {
  return report.outcome
    ? el(
        "span",
        { class: "badge state-completed" },
        labels[report.outcome] || report.outcome,
      )
    : null;
}

function issueReportRow(report) {
  return feedbackCard(
    report,
    outcomeBadge(report, ISSUE_OUTCOME_LABELS),
    el(
      "span",
      { class: "badge kind" },
      ISSUE_CATEGORY_LABELS[report.category] || report.category || "—",
    ),
    report.summary || "—",
  );
}

function skillFeedbackRow(report) {
  return feedbackCard(
    report,
    outcomeBadge(report, SKILL_OUTCOME_LABELS),
    el(
      "span",
      { class: "badge kind" },
      SKILL_CLAIM_LABELS[report.claim] || report.claim || "—",
    ),
    skillEntryName(report),
  );
}

/* A curated entry is editable on this page, so its name opens it in the pane
   above. */
function skillEntryName(report) {
  const reference = report.skill || "—";
  if (!report.name) return reference;
  return el(
    "a",
    {
      href: "#/memory",
      title: `在精选库中打开 ${report.name}`,
      onclick: (event) => {
        event.preventDefault();
        selectMemoryItem({ name: report.name });
      },
    },
    reference,
  );
}

/* Label and value are one unbreakable run: the metadata line wraps between
   pairs, never inside one, and a pathological value ends in an ellipsis with
   the full text still on the element. */
function issueMetaItem(label, value) {
  return el(
    "span",
    { class: "issue-meta-item", title: `${label} ${value}` },
    el("span", { class: "k" }, label),
    el("span", { class: "v" }, value),
  );
}

async function renderFeedback(kind) {
  const channel = FEEDBACK_CHANNELS[kind];
  const state = memoryView.feedback[kind];
  const host = state.listHost;
  const experiment = state.experiment;
  const withResolved = state.resolved;
  // A filter change and a page leave both land here while a fetch is open.
  const stale = () =>
    !memoryView ||
    memoryView.feedback[kind] !== state ||
    state.experiment !== experiment ||
    state.resolved !== withResolved;
  host.replaceChildren(el("div", { class: "loading" }, channel.loading));
  state.countHost.textContent = "";
  let payload;
  try {
    const params = new URLSearchParams();
    if (experiment) params.set("experiment_id", experiment);
    if (withResolved) params.set("include_resolved", "true");
    const query = params.toString() ? `?${params}` : "";
    payload = await api(`${channel.path}${query}`);
  } catch (error) {
    if (stale()) return;
    host.replaceChildren(
      el("div", { class: "hint warn" }, `加载失败：${error.message}`),
    );
    return;
  }
  if (stale()) return;
  const reports = payload.reports || [];
  const total = payload.total || 0;
  const resolved = payload.resolved || 0;
  // The resolved count rides along in both modes: without it, a page whose
  // every report has been answered reads exactly like one that never had any.
  const listed =
    total > reports.length
      ? `最近 ${reports.length} 条，共 ${total} 条`
      : `${total} 条`;
  state.countHost.textContent = withResolved
    ? `共 ${listed}，其中已处置 ${resolved} 条`
    : `未处置 ${listed}，已处置 ${resolved} 条`;
  const nodes = (payload.unreadable || []).map((item) =>
    el("div", { class: "hint warn" }, `${item.experiment_id}：${item.error}`),
  );
  if (reports.length) nodes.push(...reports.map(channel.row));
  else
    nodes.push(
      el(
        "div",
        { class: "empty compact" },
        resolved && !withResolved
          ? `无未处置报告 · 已处置 ${resolved} 条`
          : channel.empty,
      ),
    );
  host.replaceChildren(...nodes);
}

function memoryNavPanel() {
  const curated = memoryView.payload.curated || {};
  memoryView.countHost.textContent = String((curated.entries || []).length);
  const filter = el("input", {
    type: "text",
    placeholder: "过滤条目…",
    oninput: (event) => {
      memoryView.filter = event.target.value;
      renderMemoryList();
    },
  });
  return el(
    "div",
    { class: "panel memory-nav" },
    el("h4", {}, "精选库（", memoryView.countHost, " 条）"),
    el(
      "div",
      { class: "control-bar" },
      el(
        "button",
        { class: "btn small primary", onclick: () => startCuratedCreate() },
        "新建",
      ),
      el("div", { class: "field memory-filter" }, filter),
    ),
    memoryView.listHost,
  );
}

function memoryFilterHit(...parts) {
  const needle = memoryView.filter.trim().toLowerCase();
  return !needle || parts.join(" ").toLowerCase().includes(needle);
}

function memoryNavItem(label, note, selection) {
  return el(
    "div",
    {
      class: `session-item${sameSelection(memoryView.selection, selection) ? " selected" : ""}`,
      title: label,
      onclick: () => selectMemoryItem(selection),
    },
    el("span", { class: "label" }, label),
    el("span", { class: "ret" }, note),
  );
}

function renderMemoryList() {
  const curated = memoryView.payload.curated || {};
  const entries = curated.entries || [];
  const shown = entries.filter((entry) =>
    memoryFilterHit(entry.name, entry.title || "", entry.summary || ""),
  );
  const nodes = shown.map((entry) =>
    memoryNavItem(entry.name, fmtBytes(entry.bytes), { name: entry.name }),
  );
  if (curated.error)
    nodes.unshift(
      el("div", { class: "hint warn" }, `精选库不可读：${curated.error}`),
    );
  if (!shown.length)
    nodes.push(
      el(
        "div",
        { class: "empty compact" },
        entries.length ? "没有匹配的条目" : "精选库为空",
      ),
    );
  memoryView.listHost.replaceChildren(...nodes);
}

/* In-page moves are guarded; leaving the 演化 route entirely drops the
   draft, as every other unsubmitted editor in the console does. */
function guardUnsavedMemory(proceed) {
  if (!memoryView || !memoryView.dirty) {
    proceed();
    return;
  }
  showModal(
    "放弃未保存的修改？",
    el("div", {}, el("p", {}, "当前编辑还没有保存，继续会丢弃这些修改。")),
    [
      el("button", { class: "btn", onclick: closeModal }, "继续编辑"),
      el(
        "button",
        {
          class: "btn danger",
          onclick: () => {
            closeModal();
            proceed();
          },
        },
        "放弃修改",
      ),
    ],
  );
}

function resetCuratedDraft() {
  memoryView.mode = "view";
  memoryView.draft = null;
  memoryView.draftName = "";
  memoryView.dirty = false;
}

function selectMemoryItem(selection) {
  guardUnsavedMemory(() => {
    resetCuratedDraft();
    memoryView.selection = selection;
    memoryView.entry = null;
    memoryView.loading = true;
    renderMemoryList();
    renderMemoryPane();
    loadMemorySelection(selection);
  });
}

async function loadMemorySelection(selection) {
  let entry;
  try {
    entry = await api(`/api/memory/curated/${encodeURIComponent(selection.name)}`);
  } catch (error) {
    entry = { error: error.message };
  }
  if (!memoryView || !sameSelection(memoryView.selection, selection)) return;
  memoryView.entry = entry;
  memoryView.loading = false;
  renderMemoryPane();
}

/* Three fixed hosts, always all three: only their contents change, so the
   toolbar row never moves and the body never collapses under a load. */
function renderMemoryPane() {
  const view = memoryPaneView();
  memoryView.headHost.replaceChildren(
    el("h4", { class: "memory-pane-title" }, view.title),
    el("div", { class: "hint memory-pane-meta" }, view.meta || ""),
  );
  memoryView.toolbarHost.replaceChildren(...view.buttons);
  memoryView.bodyHost.replaceChildren(...view.body);
}

function memoryPaneView() {
  if (memoryView.mode === "create") return curatedFormView();
  const selection = memoryView.selection;
  if (!selection)
    return {
      title: "记忆条目",
      meta: "",
      buttons: [],
      body: [
        el("div", { class: "empty compact" }, "从目录中选择一个条目"),
      ],
    };
  const label = selection.name;
  if (memoryView.loading || !memoryView.entry)
    return {
      title: label,
      meta: "",
      buttons: [],
      body: [el("div", { class: "memory-skeleton" }, "加载条目…")],
    };
  const entry = memoryView.entry;
  if (entry.error)
    return {
      title: label,
      meta: "",
      buttons: [],
      body: [el("div", { class: "hint warn" }, `无法读取：${entry.error}`)],
    };
  return curatedEntryView(entry);
}

function skillMeta(entry, tail) {
  return `${entry.name} ｜ ${fmtBytes(entry.bytes)} ｜ ${entry.files ?? 1} 个文件 ｜ ${tail}`;
}

function curatedEntryView(entry) {
  const mounted = (memoryView.payload.curated || {}).source || "curated";
  const meta = skillMeta(entry, `挂载为 memory/${mounted}/${entry.name}/`);
  if (memoryView.mode === "edit")
    return {
      title: entry.title || entry.name,
      meta,
      buttons: [
        el(
          "button",
          { class: "btn small primary", onclick: () => saveCuratedEntry() },
          "保存",
        ),
        el(
          "button",
          { class: "btn small", onclick: () => cancelCuratedDraft() },
          "取消",
        ),
      ],
      body: curatedEditorBody(entry),
    };
  return {
    title: entry.title || entry.name,
    meta,
    buttons: [
      el(
        "button",
        { class: "btn small", onclick: () => startCuratedEdit(entry) },
        "编辑",
      ),
      el("span", { class: "spacer" }),
      el(
        "button",
        {
          class: "btn small danger",
          onclick: () => confirmDeleteCuratedEntry(entry.name),
        },
        "删除",
      ),
    ],
    body: [
      entry.summary ? el("div", { class: "hint" }, entry.summary) : null,
      el("pre", { class: "code-view skill-body" }, entry.content || ""),
    ].filter(Boolean),
  };
}

function curatedEditorBody(entry) {
  const editor = el("textarea", {
    class: "directive skill-editor",
    oninput: () => {
      memoryView.draft = editor.value;
      memoryView.dirty = editor.value !== entry.content;
    },
  });
  editor.value = memoryView.draft ?? entry.content ?? "";
  return [
    el(
      "div",
      { class: "hint" },
      `保存到 ${memoryLibraryPath()}/${entry.name}/SKILL.md`,
    ),
    editor,
  ];
}

function curatedFormView() {
  const nameInput = el("input", {
    type: "text",
    placeholder: "kebab-case 条目名",
    oninput: () => {
      memoryView.draftName = nameInput.value;
      memoryView.dirty = true;
    },
  });
  nameInput.value = memoryView.draftName || "";
  const editor = el("textarea", {
    class: "directive skill-editor",
    oninput: () => {
      memoryView.draft = editor.value;
      memoryView.dirty = true;
    },
  });
  editor.value = memoryView.draft || "";
  const body = [
    el("div", { class: "field" }, el("label", {}, "条目名"), nameInput),
    el("div", { class: "field" }, el("label", {}, "SKILL.md"), editor),
  ];
  return {
    title: "新建精选条目",
    meta: `写入 ${memoryLibraryPath()}/`,
    buttons: [
      el(
        "button",
        { class: "btn small primary", onclick: () => submitCuratedCreate() },
        "创建",
      ),
      el("button", { class: "btn small", onclick: () => cancelCuratedDraft() }, "取消"),
    ],
    body,
  };
}

function cancelCuratedDraft() {
  guardUnsavedMemory(() => {
    resetCuratedDraft();
    renderMemoryPane();
  });
}

function startCuratedEdit(entry) {
  memoryView.mode = "edit";
  memoryView.draft = entry.content || "";
  memoryView.dirty = false;
  renderMemoryPane();
}

function startCuratedCreate() {
  guardUnsavedMemory(() => {
    resetCuratedDraft();
    memoryView.mode = "create";
    memoryView.selection = null;
    memoryView.entry = null;
    renderMemoryList();
    renderMemoryPane();
  });
}

async function submitCuratedCreate() {
  const name = String(memoryView.draftName || "").trim();
  if (!name) {
    toast("请填写条目名", true);
    return;
  }
  try {
    applyCuratedResult(
      await api("/api/memory/curated", {
        method: "POST",
        body: JSON.stringify({ name, content: memoryView.draft || "" }),
      }),
    );
  } catch (error) {
    toast(`新建失败：${error.message}`, true);
  }
}

async function saveCuratedEntry() {
  const name = memoryView.selection.name;
  try {
    applyCuratedResult(
      await api(`/api/memory/curated/${encodeURIComponent(name)}`, {
        method: "PUT",
        body: JSON.stringify({ content: memoryView.draft || "" }),
      }),
    );
  } catch (error) {
    toast(`保存失败：${error.message}`, true);
  }
}

function confirmDeleteCuratedEntry(name) {
  showModal(
    "删除精选条目",
    el(
      "div",
      {},
      el("p", {}, `将从 ${memoryLibraryPath()}/ 删除 ${name}/ 整项。`),
      el("p", { class: "hint" }, "已创建的实验不受影响；仓库改动由研究者提交。"),
    ),
    [
      el("button", { class: "btn", onclick: closeModal }, "取消"),
      el(
        "button",
        {
          class: "btn danger",
          onclick: async () => {
            try {
              const result = await api(
                `/api/memory/curated/${encodeURIComponent(name)}`,
                { method: "DELETE" },
              );
              closeModal();
              applyCuratedResult(result);
            } catch (error) {
              toast(`删除失败：${error.message}`, true);
            }
          },
        },
        "确认删除",
      ),
    ],
  );
}

const MEMORY_ACTION_LABELS = {
  created: "已新建",
  updated: "已保存",
  deleted: "已删除",
};

/* Every write answers with the refreshed listing, so the page never guesses
   what the library now holds. The mount-timing rule is not repeated per write:
   the page head states it once, persistently, instead of in every toast. */
function applyCuratedResult(result) {
  if (!memoryView) return; // the page was left while the write was in flight
  memoryView.payload.curated = result.curated || memoryView.payload.curated;
  resetCuratedDraft();
  memoryView.countHost.textContent = String(
    ((result.curated || {}).entries || []).length,
  );
  toast(`${MEMORY_ACTION_LABELS[result.action] || "已更新"} ${result.name}`);
  memoryView.entry = null;
  if (result.action === "deleted") {
    memoryView.selection = null;
    memoryView.loading = false;
  } else {
    memoryView.selection = { name: result.name };
    memoryView.loading = true;
    loadMemorySelection(memoryView.selection);
  }
  renderMemoryList();
  renderMemoryPane();
}

/* ---------------- 已挂载技能库 ----------------
   One list, not a per-session projection: an experiment resolves the curated
   library once, when it is created, and every session it runs mounts that same
   read-only snapshot. So there is nothing to compare between sessions here —
   only what this experiment holds, and when it froze. */

function mountedMemoryPanel(detail) {
  const host = el(
    "div",
    { class: "panel section-gap mounted-memory" },
    el("div", { class: "hint" }, "读取已挂载技能库…"),
  );
  api(`/api/experiments/${encodeURIComponent(detail.experiment_id)}/memory`)
    .then((payload) => host.replaceChildren(mountedMemorySection(detail, payload)))
    .catch((error) =>
      host.replaceChildren(
        el("div", { class: "hint warn" }, `读不到已挂载技能库：${error.message}`),
      ),
    );
  return host;
}

/* The snapshot's own copy, not the library's current text: the library may have
   moved since, and this block is what the experiment actually read. */
async function openMountedSkill(experimentId, source, name) {
  let entry;
  try {
    entry = await api(
      `/api/experiments/${encodeURIComponent(experimentId)}/memory/${encodeURIComponent(source.source)}/${encodeURIComponent(name)}`,
    );
  } catch (error) {
    toast(`读不到这条快照条目：${error.message}`, true);
    return;
  }
  showModal(
    entry.title || name,
    el(
      "div",
      {},
      el(
        "div",
        { class: "hint" },
        `${name} ｜ ${fmtBytes(entry.bytes)} ｜ 精选库 ｜ 快照副本`,
      ),
      el("pre", { class: "code-view skill-body section-gap" }, entry.content || ""),
    ),
    [el("button", { class: "btn", onclick: closeModal }, "关闭")],
  );
}

function mountedEntriesList(experimentId, sources) {
  const host = el("div", { class: "mounted-entries" });
  for (const source of sources) {
    host.append(
      el("div", { class: "mounted-group-title" }, "精选库"),
      el(
        "div",
        { class: "file-list" },
        ...(source.entries || []).map((name) =>
          el(
            "button",
            {
              class: "file-chip",
              type: "button",
              title: "查看本实验快照里的 SKILL.md 原文",
              onclick: () => openMountedSkill(experimentId, source, name),
            },
            name,
          ),
        ),
      ),
    );
  }
  return host;
}

/* One line of creation-time context, opened only when the reader wants the
   snapshot itself. An unreadable or missing snapshot says so on that line
   rather than leaving the strip looking empty. */
function mountedMemorySection(detail, payload) {
  if (payload.error)
    return el(
      "div",
      { class: "hint warn" },
      `技能库快照不可读：${payload.error}`,
    );
  const snapshot = payload.snapshot;
  if (!snapshot)
    return el(
      "div",
      { class: "hint" },
      `已挂载技能库 · ${payload.mode || "—"} · 快照待会话启动时补建`,
    );
  const sources = snapshot.sources || [];
  const curated = sources.reduce(
    (total, source) => total + (source.entries || []).length,
    0,
  );
  const summary = [
    "已挂载技能库",
    snapshot.mode || payload.mode || "—",
    `精选 ${curated}`,
  ].join(" · ");
  const fold = el(
    "details",
    { class: "fold" },
    el("summary", {}, summary),
    el(
      "table",
      { class: "kv section-gap" },
      kvRow("快照时间", fmtTs(snapshot.created_at)),
      kvRow("已运行会话", `${payload.sessions_seen ?? 0} 个`),
      snapshot.created_from === "first_session"
        ? kvRow("快照来源", "由首个会话补建")
        : null,
    ),
    sources.length
      ? mountedEntriesList(detail.experiment_id, sources)
      : el("div", { class: "empty compact" }, "本实验没有挂载技能库"),
  );
  return fold;
}

/* ---------------- ADM-Cube trading console ----------------
   Paper reads only the local daily JSON projection. QMT deliberately keeps
   the original visual surface without a backend, transport, or live data. */

let tradingView = null;

/* Reuse the experiment badge palette: ok -> green, stale/no_snapshot -> warn,
   export_error/unreadable -> bad, absent -> muted. */
const TRADING_STATE = {
  ok: ["completed", "正常"],
  stale: ["paused", "数据陈旧"],
  no_snapshot: ["paused", "等待首次运行"],
  awaiting_fills: ["paused", "待记录成交"],
  export_error: ["failed", "写入错误"],
  unreadable: ["failed", "数据不可读"],
  absent: ["stopped", "等待数据"],
};

/* Banner zone (only when degraded). Data below still renders from the last
   written files — stale-but-visible, never blank. */
function paperBanners(status) {
  if (status.state === "awaiting_fills")
    return [
      el(
        "div",
        { class: "banner warn" },
        `待记录成交：${(status.awaiting_fills || []).map(fmtDate).join("、")} 还有订单没有记录结果。` +
          "在下面的「成交记录」里记下后，下一次运行才会结算这一场并给出新的订单单。",
      ),
      status.error ? el("div", { class: "banner bad" }, `上次运行：${status.error}`) : null,
    ].filter(Boolean);
  if (status.state === "stale" && Number.isFinite(status.age_seconds))
    return [
      el(
        "div",
        { class: "banner warn" },
        `快照 ${Math.round(status.age_seconds / 3600)} 小时未更新（阈值 ${Math.round(status.stale_threshold_seconds / 3600)} 小时）`,
      ),
    ];
  if (status.state === "export_error")
    return [el("div", { class: "banner bad" }, `写入错误：${status.error || "ok=false"}`)];
  if (status.state === "unreadable")
    return [el("div", { class: "banner bad" }, `数据无法解析：${status.error || "—"}`)];
  return [];
}

/* What the last decision left to clear, as the order sheet prints it: a
   superseded strategy state the run could not remove, retried by every later
   decision. */
function paperWarnings(payload) {
  return (payload.warnings || []).map((text) => el("div", { class: "banner warn" }, `注意：${text}`));
}

/* The state as one badge. On a card the reason rides in its tooltip: an
   overview lists books, and a writer's error message belongs on the book's own
   page, where paperBanners prints it whole. */
function tradingBadge(state, error = null) {
  const [badgeState, label] = TRADING_STATE[state] || [
    "unknown",
    state || "未知",
  ];
  return el("span", { class: `badge state-${badgeState}`, title: error || null }, label);
}

function fmtAmountOpt(value) {
  const number = Number(value);
  return value === null || value === undefined || !Number.isFinite(number)
    ? "—"
    : fmtAmount(number);
}

const SHARES_FMT = new Intl.NumberFormat("en-US");

/* Share counts with separators, as the Paper orders sheet prints them. */
function fmtShares(value) {
  return Number.isInteger(value) ? SHARES_FMT.format(value) : "—";
}

/* HH:MM (UTC+8) of an order or fill stamp inside a panel already dated. */
function fmtClock(iso) {
  const text = fmtTs(iso);
  return text === "—" ? text : text.slice(-5);
}

const ACTION_LABELS = { buy: "买入", sell: "卖出" };

function actionLabel(action) {
  return ACTION_LABELS[String(action || "").toLowerCase()] || action || "—";
}

/* An order direction as a badge, in the A-share P&L colors: the first thing
   an operator reads off a row. */
function actionCell(action) {
  const normalized = String(action || "").toLowerCase();
  if (!ACTION_LABELS[normalized]) return action || "—";
  return el(
    "span",
    { class: `order-side ${normalized === "buy" ? "pos" : "neg"}` },
    ACTION_LABELS[normalized],
  );
}

// The window each order is placed in comes worded from the server
// (paper/orders.py window_text). The page adds only a tint per window, so a
// morning batch and an afternoon one never look alike: the opening call
// auction and the day limit orders entered with it (both 09:15–09:25) take
// the morning's, the closing call auction (14:57–15:00) the afternoon's, and
// orders worked through the day or placed at a minute of continuous trading
// stay neutral.
const ORDER_WINDOW_TINTS = { open_auction: "open", day_limit: "open", close_auction: "close" };

function orderWindowLabel(row) {
  return (row && row.window_label) || "—";
}

/* One order's window as a badge. It rides on every row because a sheet can
   mix the windows, each with its own deadline, and either side can use either. */
function windowCell(row) {
  if (!row || !row.window_label) return "—";
  return el(
    "span",
    { class: `order-window ${ORDER_WINDOW_TINTS[row.window] || ""}`.trim() },
    row.window_label,
  );
}

/* Whether the session ahead already has its order sheet, worded the same on the
   overview card and on the book page. Ready says when the sheet was written
   (UTC+8); not ready is the ordinary state before the morning run, not a
   fault, so it stays muted and carries no deadline of its own. */
function todayChip(today) {
  if (!today) return null;
  if (!today.ready)
    return el(
      "span",
      { class: "stat-chip muted", title: today.trade_date ? `最新一张是 ${fmtDate(today.trade_date)} 的订单单` : null },
      "今日订单未生成",
    );
  const clock = fmtClock(today.decided_at);
  return el(
    "span",
    { class: "stat-chip" },
    clock === "—" ? "今日订单已就绪" : `今日订单已就绪 · ${clock}`,
  );
}

/* A damaged journal line is counted by the reader, not fatal; surface the count
   so a truncated journal is visible rather than a silently shorter table. */
function skippedChip(skipped) {
  if (!skipped) return null;
  return el(
    "div",
    { class: "stats-chips" },
    el("span", { class: "stat-chip warn" }, `${skipped} 行无法解析`),
  );
}

function bookHash(env, book) {
  return `#/trading/${env}/${encodeURIComponent(book)}`;
}

/* #/trading/paper is the books overview; #/trading/paper/<book> one book. */
async function renderTradingPage(env, book) {
  $main.replaceChildren(pageSkeleton(book ? "stack" : "grid"));
  $topbarRight.replaceChildren();
  // fillDay and fillDrafts keep the session being recorded and what was typed
  // into its form, so a poll that rebuilds the page never loses either.
  tradingView = { env, book, signature: "", openDays: new Set(), fillDay: null, fillDrafts: {} };
  const hash = book ? bookHash(env, book) : `#/trading/${env}`;
  const load = book ? () => fetchBookBundle(env, book) : () => api(`/api/trading/${env}/books`);
  const render = book ? renderBookBundle : renderBooksOverview;
  // After a write: read again now instead of at the next poll.
  tradingView.refresh = async () => {
    const fresh = await load();
    if (tradingView && !navigatedAway(hash)) render(fresh);
  };
  let bundle;
  try {
    bundle = await load();
  } catch (error) {
    if (navigatedAway(hash)) return;
    $main.replaceChildren(el("div", { class: "empty" }, `加载失败：${error.message}`));
    return;
  }
  if (navigatedAway(hash)) return;
  render(bundle);
  pollTimer = pagePoll(async () => {
    if (!tradingView || navigatedAway(hash)) return;
    const fresh = await load();
    if (!tradingView || navigatedAway(hash)) return;
    render(fresh);
  }, 15000);
}

/* Rebuilt only when what it shows changed, so a poll never closes the history
   day being read or moves the page. */
function redrawTrading(payload, build) {
  const signature = JSON.stringify(payload);
  if (!tradingView || signature === tradingView.signature) return;
  tradingView.signature = signature;
  $main.replaceChildren(build());
}

/* One card per book, in the research home's language: its name and state, the
   figures its own panels measured and its curve once two days settled. A
   figure the book has not measured has no tile. Of the book's frozen identity
   only where its verdict stands rides along; artifact, start and initial cash
   belong to the page head that spells it out in full. */
function bookCard(row) {
  const href = bookHash(tradingView.env, row.book_id);
  const card = el("div", {
    class: "card clickable",
    onclick: () => {
      location.hash = href;
    },
  });
  // The card's figures are one set of six, measured from the first settled
  // day: before that day a book would fill a partial row, so it fills none.
  const settled = row.total_return !== null && row.total_return !== undefined;
  const tiles = settled
    ? presentTiles([
        { label: "总资产", value: row.equity, fmt: fmtAmount },
        { label: "累计收益", value: row.total_return, fmt: fmtPct, signed: true },
        {
          label: "超额",
          value: row.excess_return,
          fmt: fmtPct,
          signed: true,
          title: `同一批已结算交易日上对${row.benchmark_label} 的超额`,
        },
        { label: "现金", value: row.cash, fmt: fmtAmount, title: "最近一次结算收盘时的现金" },
        {
          label: "持仓",
          value: row.position_count,
          fmt: (count) => `${count} 只`,
          title: "最近一次结算收盘时的持仓只数",
        },
        {
          label: "今日订单",
          value: row.order_count,
          fmt: String,
          title: row.signal_date ? `${fmtDate(row.signal_date)} 的决策` : null,
        },
      ])
    : [];
  card.append(
    el(
      "h3",
      {},
      el("a", { class: "exp-name", href, title: row.book_id }, row.book_id),
      experimentBadges(tradingBadge(row.state, row.error)),
      el(
        "button",
        {
          class: "btn danger",
          title: "删除这个模拟账户",
          onclick: (event) => {
            event.stopPropagation();
            confirmDeleteBook(row.book_id);
          },
        },
        "删除",
      ),
    ),
  );
  const facts = [
    todayChip(row.today),
    row.verdict ? chip(`验证 ${(VERDICT_STATUS[row.verdict.status] || [])[1] || row.verdict.status}`) : null,
  ].filter(Boolean);
  if (facts.length) card.append(el("div", { class: "stats-chips" }, ...facts));
  if (tiles.length) card.append(statTilesRow(tiles));
  if (row.curve)
    card.append(bookCurveChart(row.curve, row.source, { width: 420, height: 130, mini: true }));
  return card;
}

function renderBooksOverview(payload) {
  const books = payload.books || [];
  redrawTrading(payload, () =>
    el(
      "div",
      { id: "trading-page" },
      el(
        "div",
        { class: "page-head" },
        el("h2", {}, "模拟交易", el("span", { class: "mode-note" }, `${books.length} 个模拟账户`)),
      ),
      books.length
        ? el("div", { class: "grid" }, ...books.map(bookCard))
        : el("div", { class: "empty" }, "暂无模拟账户"),
    ),
  );
}

/* One book's reads, one per panel, issued together: api() throws inside
   Promise.all, so one missing route blanks the page. */
async function fetchBookBundle(env, book) {
  const base = `/api/trading/${env}/books/${encodeURIComponent(book)}`;
  const [status, identity, signal, history, performance, snapshot, pnl, fills] = await Promise.all([
    api(`${base}/status`),
    api(`${base}/book`),
    api(`${base}/signal`),
    api(`${base}/history`),
    api(`${base}/performance`),
    api(`${base}/snapshot`),
    api(`${base}/pnl`),
    api(`${base}/fills`),
  ]);
  return { status, identity, signal, history, performance, snapshot, pnl, fills };
}

/* The snapshot age enters by the hour its banner quotes. */
function renderBookBundle(bundle) {
  const { status } = bundle;
  redrawTrading(
    { ...bundle, status: { ...status, generated_at: null, age_seconds: Math.round((status.age_seconds || 0) / 3600) } },
    () =>
      el(
        "div",
        { id: "trading-page" },
        paperHead(status, bundle.identity),
        ...paperBanners(status),
        ...paperWarnings(bundle.identity),
        paperSignalPanel(bundle.signal, bundle.identity),
        paperFillsPanel(bundle.fills, status.book_id),
        paperVerdictPanel(bundle.identity),
        paperConsistencyPanel(bundle.identity),
        paperEquityPanel(bundle.performance, bundle.pnl),
        paperPositionsPanel(bundle.snapshot),
        paperPnlPanel(bundle.pnl),
        paperHistoryPanel(bundle.history),
      ),
  );
}

/* One wrapping line of chips under the title: whether today's sheet is in
   hand, then the book's frozen identity — what it trades, where the candidate
   came from, and where its calendar stands. The 建账户 note is prose the reader
   rarely needs, so it waits whole behind a fold instead of pushing the day's
   orders down the page. */
function paperHead(status, payload) {
  const book = payload.book || {};
  const facts = [
    todayChip(status.today),
    // The book is named after its experiment unless init said otherwise.
    book.artifact_id
      ? el(
          "span",
          {
            class: "stat-chip mono",
            title:
              book.experiment_id && book.experiment_id !== status.book_id
                ? `实验 ${book.experiment_id}`
                : null,
          },
          book.artifact_id,
        )
      : null,
    // One vocabulary for the row: the status badge lives in the title, every
    // fact under it is the same labelled chip.
    payload.start_date ? chip(`起始 ${fmtDate(payload.start_date)}`) : null,
    book.initial_cash === null || book.initial_cash === undefined
      ? null
      : chip(`初始资金 ${fmtAmount(book.initial_cash)}`),
    payload.settled_through ? chip(`结算至 ${fmtDate(payload.settled_through)}`) : null,
  ].filter(Boolean);
  return el(
    "div",
    { class: "page-head" },
    el(
      "h2",
      {},
      el("a", { class: "exp-back", href: `#/trading/${tradingView.env}` }, "← 模拟账户"),
      el("span", { class: "exp-name" }, status.book_id),
      tradingBadge(status.state),
    ),
    facts.length ? el("div", { class: "sub book-facts" }, ...facts) : null,
    book.note
      ? el(
          "details",
          { class: "sub fold book-note" },
          el("summary", {}, "备注"),
          el("div", { class: "meta-line" }, book.note),
        )
      : null,
  );
}

/* The Paper verdict the morning run stored (paper/verdict.py), read as
   written: where the book stands, and the reading of its active return. */
function paperVerdictPanel(payload) {
  const title = "模拟验证";
  if (payload.state === "unreadable")
    return el("div", { class: "panel section-gap" }, panelHead(title), el("div", { class: "hint warn" }, payload.error));
  const verdict = payload.verdict;
  if (!verdict) return null;
  const [badgeState, statusLabel] = VERDICT_STATUS[verdict.status] || ["unknown", verdict.status];
  const rules = verdict.rules || {};
  const panel = el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      title,
      el("span", { class: `badge state-${badgeState}` }, statusLabel),
      el(
        "span",
        {
          class: "mode-note",
          title: `每结算 ${rules.checkpoint_days ?? "—"} 个交易日设一个检查点；主动超额的确认下界高于 0 则确认，终止上界低于 0 则按统计终止。`,
        },
        "检查点规则",
      ),
    ),
  );
  const ended = verdict.transition;
  if (ended)
    panel.append(
      el(
        "div",
        { class: "meta-line" },
        `${statusLabel}于 ${fmtDate(ended.date)}：${VERDICT_REASON_LABELS[ended.reason] || ended.reason}`,
      ),
    );
  if (!verdict.days) {
    panel.append(el("div", { class: "empty" }, "尚无已结算的交易日"));
    return panel;
  }
  panel.append(
    el(
      "div",
      { class: "meta-line" },
      `已结算 ${verdict.days} 个交易日（${fmtDate(verdict.first_day)} 至 ${fmtDate(verdict.last_day)}） · 下一检查点 ${verdict.next_checkpoint} 个交易日`,
    ),
  );
  const reading = verdict.plain;
  if (reading)
    panel.append(
      dataTable(
        [
          { label: "年化均值", num: true, title: "每日主动收益的年化均值" },
          { label: "确认下界", num: true, title: "高于 0 时确认" },
          { label: "终止上界", num: true, title: "低于 0 时终止" },
        ],
        [[fmtPct(reading.mean), fmtPct(reading.confirm_lower_bound), fmtPct(reading.kill_upper_bound)]],
      ),
    );
  const tiles = presentTiles([
    { label: "账户收益", value: verdict.account_return, fmt: fmtPct, signed: true },
    { label: "指数收益", value: verdict.index_return, fmt: fmtPct, signed: true },
    { label: "账户最大回撤", value: verdict.account_max_drawdown, fmt: fmtPct },
    { label: "主动最大回撤", value: verdict.active_max_drawdown, fmt: fmtPct },
  ]);
  if (tiles.length) panel.append(statTilesRow(tiles));
  return panel;
}

/* The first difference of a consistency check in one sentence, with its
   numbers; null when the check found none. */
function consistencyDifference(check) {
  const first = check.first_difference;
  if (!first) return null;
  const row = (check.sessions || []).find((item) => item.trade_date === first.trade_date) || {};
  const [paper, replay] = first.fills || [];
  const numbers =
    first.level === "orders"
      ? `：模拟账户独有 ${first.paper_only ?? "—"} 笔，回放独有 ${first.replay_only ?? "—"} 笔（${fmtDate(first.decision)} 的决策）`
      : first.level === "fills" && paper && replay
        ? `：${paper.symbol} 模拟账户 ${paper.status} @ ${fmtPrice(paper.price)}，回放 ${replay.status} @ ${fmtPrice(replay.price)}`
        : first.level === "close"
          ? `：现金差 ${fmtAmountOpt(row.cash_delta)}，总资产差 ${fmtAmountOpt(row.equity_delta)}（回放减模拟账户）`
          : "";
  const restated = (first.restated || []).length ? `；决策后修订的数据：${first.restated.join("、")}` : "";
  const cause =
    first.cause === "code_changed"
      ? `${CONSISTENCY_CAUSES[first.otherwise] || first.otherwise}或代码差异（${
          CODE_DIFFERENCES[first.code_difference] || first.code_difference
        }）`
      : CONSISTENCY_CAUSES[first.cause] || first.cause;
  return `${fmtDate(first.trade_date)} 的${CONSISTENCY_LEVELS[first.level] || first.level}不一致${numbers} · ${cause}${restated}`;
}

/* The check's status and day, as the signal's caption carries it. */
function consistencyChip(check) {
  if (!check) return "回放一致性未检查";
  const label = (CONSISTENCY_STATUS[check.status] || [])[1] || check.status;
  const day = check.checked_at ? ` · ${fmtTs(check.checked_at).slice(0, 10)}` : "";
  return `回放${label}${day}${check.stale ? "（过期）" : ""}`;
}

/* The latest consistency check with a replay of the book (run_paper.py
   check, weekly): its status, window and first difference, and each
   session's four levels behind a fold. A check over a week old is stale. */
function paperConsistencyPanel(payload) {
  const title = "与回放一致性";
  const check = payload.consistency;
  if (!check)
    return el("div", { class: "panel section-gap" }, panelHead(title), el("div", { class: "empty" }, "尚未检查"));
  const [badgeState, label] = CONSISTENCY_STATUS[check.status] || ["unknown", check.status];
  const panel = el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      title,
      el("span", { class: `badge state-${badgeState}` }, label),
      check.stale ? el("span", { class: "mode-note" }, "超过一周未检查") : null,
    ),
  );
  const facts = [
    check.checked_at ? `检查于 ${fmtTs(check.checked_at)}` : null,
    check.start ? `回放 ${fmtDate(check.start)} 至 ${fmtDate(check.end)}` : null,
    check.generation_id ? `发布 ${check.generation_id.slice(0, 8)}` : null,
    Number.isFinite(check.sessions_compared) ? `比较 ${check.sessions_compared} 个交易日` : null,
  ].filter(Boolean);
  if (facts.length) panel.append(el("div", { class: "meta-line" }, facts.join(" · ")));
  if (check.reason) panel.append(el("div", { class: "hint warn" }, check.reason));
  const sentence = consistencyDifference(check);
  if (sentence) panel.append(el("div", { class: "meta-line" }, sentence));
  if ((check.sessions || []).length) {
    const mark = (same) => (same ? "一致" : "不同");
    panel.append(
      el(
        "details",
        { class: "sub fold" },
        el("summary", {}, "逐日比较"),
        dataTable(
          [
            { label: "交易日" },
            { label: "开盘" },
            { label: "订单" },
            { label: "成交" },
            { label: "收盘" },
            { label: "现金差", num: true, title: "回放减模拟账户" },
            { label: "总资产差", num: true, title: "回放减模拟账户" },
          ],
          check.sessions.map((row) => [
            `${fmtDate(row.trade_date)}${row.downstream ? "（其后）" : ""}`,
            mark(row.opening),
            mark(row.orders),
            mark(row.fills),
            mark(row.close),
            fmtAmountOpt(row.cash_delta),
            fmtAmountOpt(row.equity_delta),
          ]),
        ),
      ),
    );
  }
  return panel;
}

/* The scale of a holdings table's weight bars: its largest weight. */
function largestWeight(rows) {
  return Math.max(0, ...rows.map((row) => Number(row.weight) || 0));
}

/* The batches of a sheet, each placed at one sitting in its own window, in
   placement order. A payload without them is one batch of every order. */
function sheetGroups(sheet) {
  return sheet.groups && sheet.groups.length
    ? sheet.groups
    : [{ window: null, title: "", how: "", orders: sheet.orders.map((_, index) => index) }];
}

/* The rows of one batch an operator executes by hand: what to do, where, on
   what, how much, and the weight the line is meant to carry once it fills. */
function paperOrdersTable(sheet, rows) {
  const weights = new Map(sheet.target.map((row) => [row.symbol, row.weight]));
  const largest = largestWeight([...sheet.target, { weight: sheet.cash_weight }]);
  return dataTable(
    [
      { label: "方向" },
      { label: "下单时段", title: "这一笔在哪个竞价时段申报，按什么价格成交" },
      { label: "代码" },
      { label: "名称" },
      { label: "股数", num: true },
      { label: "参考价", num: true, title: "前一交易日收盘价" },
      { label: "金额", num: true, title: "参考价 × 股数，未计费用" },
      { label: "目标权重", num: true, title: "成交后这只证券占总资产的权重" },
    ],
    rows.map((row) => [
      actionCell(row.action),
      windowCell(row),
      row.symbol,
      row.name,
      fmtShares(row.quantity),
      fmtPrice(row.reference_price),
      fmtAmountOpt(row.notional),
      weightCell(weights.has(row.symbol) ? weights.get(row.symbol) : 0, largest),
    ]),
  );
}

/* What one batch moves, at reference prices. */
function batchFlows(group) {
  return [
    group.sell ? `卖出约 ${fmtAmount(group.sell)}` : null,
    group.buy ? `买入约 ${fmtAmount(group.buy)}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

/* One decision's order sheet, for today's panel and for any past day: the
   orders it placed, batch by batch — each under its window, tinted apart, so
   a sheet that mixes the morning and the afternoon cannot be read as one —
   and, when it placed any, the holdings they fill into. No orders is no
   change, so the holdings stay in 当前持仓 alone. */
function paperSheetBody(sheet) {
  if (!sheet.orders.length) return [el("div", { class: "empty" }, "无订单 · 持仓不变")];
  const groups = sheetGroups(sheet);
  const largest = largestWeight([...sheet.target, { weight: sheet.cash_weight }]);
  return [
    groups.length > 1
      ? el(
          "div",
          { class: "hint batch-note" },
          `本单分 ${groups.length} 批下单：`,
          ...groups.map((group, index) => [
            index ? "，" : "",
            el(
              "span",
              { class: `order-window ${ORDER_WINDOW_TINTS[group.window] || ""}`.trim() },
              orderWindowLabel(sheet.orders[group.orders[0]]),
            ),
            ` ${group.orders.length} 笔`,
          ]),
        )
      : null,
    ...groups.map((group) =>
      el(
        "div",
        { class: `order-batch ${ORDER_WINDOW_TINTS[group.window] || ""}`.trim() },
        group.title
          ? el("h4", { class: "subsection-title" }, `${group.title} · ${group.orders.length} 笔`)
          : el("h4", { class: "subsection-title" }, `订单 ${group.orders.length}`),
        group.how ? el("div", { class: "meta-line" }, group.how) : null,
        paperOrdersTable(sheet, group.orders.map((index) => sheet.orders[index])),
        batchFlows(group) ? el("div", { class: "meta-line" }, batchFlows(group)) : null,
      ),
    ),
    el(
      "div",
      { class: "meta-line section-gap batch-cash" },
      "成交后现金 ",
      fmtAmountOpt(sheet.cash_after),
      " ",
      weightCell(sheet.cash_weight, largest).value || "",
    ),
    sheet.limit_guidance
      ? el(
          "details",
          { class: "fold limit-guide" },
          el("summary", {}, "限价怎么填"),
          el("div", { class: "meta-line" }, sheet.limit_guidance.replace(/^限价怎么填：/, "")),
        )
      : null,
    el("h4", { class: "subsection-title section-gap" }, `成交后持仓 ${sheet.target.length}`),
    sheet.target.length
      ? dataTable(
          [
            { label: "代码" },
            { label: "名称" },
            { label: "股数", num: true },
            { label: "参考价", num: true },
            { label: "市值", num: true },
            { label: "权重", num: true },
          ],
          sheet.target.map((row) => [
            row.symbol,
            row.name,
            fmtShares(row.quantity),
            fmtPrice(row.reference_price),
            fmtAmountOpt(row.value),
            weightCell(row.weight, largestWeight(sheet.target)),
          ]),
        )
      : el("div", { class: "meta-line" }, `空仓 · 现金 ${fmtAmountOpt(sheet.cash_after)}`),
  ];
}

/* The order rows as plain text, batch by batch under a line naming the
   window, one tab-separated line per order that names it again: what a manual
   execution needs and nothing else. */
function orderClipboardText(sheet) {
  return sheetGroups(sheet)
    .map((group) =>
      [
        group.title ? `【${group.title}】` : null,
        ...group.orders.map((index) => {
          const row = sheet.orders[index];
          return [
            row.symbol,
            row.name,
            actionLabel(row.action),
            fmtShares(row.quantity),
            fmtPrice(row.reference_price),
            orderWindowLabel(row),
          ].join("\t");
        }),
      ]
        .filter(Boolean)
        .join("\n"),
    )
    .join("\n");
}

/* The async clipboard is unavailable on an insecure origin and can be refused
   by permission; a selected off-screen textarea is the fallback that works
   wherever a copy command does. */
async function copyToClipboard(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to the selection fallback */
  }
  const area = el("textarea", { class: "copy-fallback", readonly: "readonly" }, text);
  document.body.append(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {
    copied = false;
  }
  area.remove();
  return copied;
}

function copyOrdersButton(sheet) {
  return el(
    "button",
    {
      class: "btn small copy-orders",
      title: "按下单时段分批；代码、名称、方向、股数、参考价、下单时段，一行一笔",
      onclick: async (event) => {
        const button = event.currentTarget;
        if (!(await copyToClipboard(orderClipboardText(sheet)))) {
          toast("复制失败，请手动选择订单表", true);
          return;
        }
        button.textContent = `已复制 ${sheet.orders.length} 笔`;
        setTimeout(() => {
          button.textContent = "复制订单";
        }, 2000);
      },
    },
    "复制订单",
  );
}

/* Today's signal: the decision that produced it in one caption, then its
   order sheet — the same calculation the printed 订单单 reads. */
function paperSignalPanel(payload, identity) {
  const signal = payload.signal;
  if (!signal)
    return el(
      "div",
      { class: "panel section-gap" },
      panelHead("今日信号"),
      payload.state === "unreadable"
        ? el("div", { class: "hint warn" }, payload.error)
        : el("div", { class: "empty" }, "暂无决策"),
    );
  const lastFit = identity.last_fit_date;
  return el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      `今日信号 · ${fmtDate(signal.trade_date)}`,
      signal.fitted ? el("span", { class: "badge state-waiting_user" }, "重新拟合") : null,
      el("span", { class: "spacer" }),
      signal.orders.length ? copyOrdersButton(signal) : null,
    ),
    el(
      "div",
      { class: "meta-line" },
      [
        `决策 ${fmtTs(signal.inference_at)}`,
        `数据截至 ${fmtDate(signal.data_through)}`,
        signal.generation_id ? `发布 ${signal.generation_id.slice(0, 8)}` : null,
        !signal.fitted && lastFit ? `拟合于 ${fmtDate(lastFit)}` : null,
        consistencyChip(identity.consistency),
      ]
        .filter(Boolean)
        .join(" · "),
    ),
    el("div", { class: "section-gap" }, ...paperSheetBody(signal)),
    skippedChip(signal.skipped_lines),
  );
}

/* ---- real fills: what the owner actually traded (paper/fills.py) ----
   A book traded by hand can follow the owner's recorded fills instead of the
   simulator's. The panel switches a book over, takes each session's outcomes
   after the close — one click for the whole sheet, or order by order — and
   adds what the sheet did not ask for; a settled session takes corrections. */

const FILL_OUTCOME_LABELS = { simulated: "按模拟成交", filled: "实际成交", not_traded: "未成交" };

/* What a key currently settles with, in words. */
function recordText(row) {
  const record = row.record;
  if (record && record.outcome === "filled")
    return `实际 ${fmtShares(record.quantity)} @ ${fmtPrice(record.price)}${
      record.commission === null || record.commission === undefined ? "" : ` · 手续费 ${fmtAmount(record.commission)}`
    }`;
  if (record) return FILL_OUTCOME_LABELS[record.outcome] || record.outcome;
  if (row.resolved) return `${FILL_OUTCOME_LABELS[row.resolved] || row.resolved}（整场）`;
  return "未记录";
}

async function postFills(book, body) {
  try {
    const result = await api(`/api/trading/${tradingView.env}/books/${encodeURIComponent(book)}/fills`, {
      method: "POST",
      body: JSON.stringify(body),
    });
    toast(`已记录 ${result.recorded} 条`);
    delete tradingView.fillDrafts[body.trade_date];
    tradingView.signature = "";
    await tradingView.refresh();
  } catch (error) {
    toast(error.message, true);
  }
}

function confirmRealFills(book) {
  showModal(
    "按实际成交跟踪",
    el(
      "div",
      {},
      el(
        "p",
        {},
        "开启后，从下一次运行结算的那一场起，这个模拟账户按你记录的成交结算：每场收盘后记下每笔订单的结果——全部按模拟成交、全部未成交，或逐笔填实际成交价、股数与手续费——也可以记下订单单之外的成交。",
      ),
      el(
        "p",
        {},
        "策略第二天看到的持仓与现金、以及下一张订单单，都来自记录的成交。有订单而没有记录的一场不会结算，下一张订单单也不会生成。按模拟成交的结果另存一份，在收益曲线上画成虚线作对照。",
      ),
      el("p", {}, "这个切换不能撤回；记录只追加，改错了再记一次即可。"),
    ),
    [
      el("button", { class: "btn", onclick: closeModal }, "取消"),
      el(
        "button",
        {
          class: "btn primary",
          onclick: async () => {
            try {
              await api(`/api/trading/${tradingView.env}/books/${encodeURIComponent(book)}/fills/enable`, {
                method: "POST",
              });
              closeModal();
              toast("已开启，下一次运行起生效");
              tradingView.signature = "";
              await tradingView.refresh();
            } catch (error) {
              toast(error.message, true);
            }
          },
        },
        "开启",
      ),
    ],
  );
}

/* A labelled input of the fill form; what is typed lands in `draft`. */
function fillInput(draft, name, label, attrs = {}) {
  const input = el("input", { type: "number", inputmode: "decimal", min: "0", ...attrs });
  if (draft[name] !== undefined) input.value = draft[name];
  input.addEventListener("input", () => {
    draft[name] = input.value;
  });
  return el("div", { class: "field" }, el("label", {}, label), input);
}

/* One order key of a session: what was ordered, what it settles with now,
   and the controls that change it. */
function fillRow(row, draft, settled) {
  const choices = [
    ["", "不改"],
    ...(row.ordered ? [["simulated", FILL_OUTCOME_LABELS.simulated]] : []),
    ["filled", FILL_OUTCOME_LABELS.filled],
    ["not_traded", FILL_OUTCOME_LABELS.not_traded],
  ];
  const inputs = el(
    "div",
    { class: "fill-inputs" },
    fillInput(draft, "price", "成交价", { step: "0.01", placeholder: fmtPrice(row.reference_price) }),
    fillInput(draft, "quantity", "股数", { step: "1", inputmode: "numeric", placeholder: String(row.ordered || "") }),
    fillInput(draft, "commission", "手续费（可选）", { step: "0.01", placeholder: "按费率计算" }),
  );
  const outcome = el(
    "select",
    {
      "aria-label": `${row.symbol} 的结果`,
      onchange: (event) => {
        draft.outcome = event.target.value;
        inputs.hidden = draft.outcome !== "filled";
      },
    },
    ...choices.map(([value, label]) => el("option", { value }, label)),
  );
  outcome.value = draft.outcome || "";
  inputs.hidden = outcome.value !== "filled";
  return el(
    "div",
    { class: "fill-row" },
    el(
      "div",
      { class: "fill-what" },
      actionCell(row.action),
      windowCell(row),
      el("span", { class: "fill-code" }, row.symbol),
      row.name ? el("span", {}, row.name) : null,
      el(
        "span",
        { class: "fill-note" },
        row.ordered ? `${fmtShares(row.ordered)} 股 · 参考价 ${fmtPrice(row.reference_price)}` : "单外成交",
      ),
    ),
    el(
      "div",
      { class: "meta-line" },
      settled
        ? `模拟 ${outcomeText(row.simulated)} · 实际 ${outcomeText(row.real)}`
        : `现在：${recordText(row)}`,
    ),
    el("div", { class: "fill-edit" }, el("div", { class: "field" }, outcome), inputs),
  );
}

/* A trade the sheet did not ask for, on the session in view. */
function offSheetForm(day, book) {
  const draft = { time: "09:30", action: "buy" };
  const clock = el("input", { type: "time", value: "10:00", step: "60" });
  const clockField = el("div", { class: "field" }, el("label", {}, "成交时间"), clock);
  clockField.hidden = true;
  const when = el(
    "select",
    {
      onchange: (event) => {
        clockField.hidden = event.target.value !== "other";
      },
    },
    el("option", { value: "09:30" }, "开盘集合竞价（09:30 撮合）"),
    el("option", { value: "15:00" }, "收盘集合竞价（15:00 撮合）"),
    el("option", { value: "other" }, "盘中连续竞价"),
  );
  const symbol = el("input", { type: "text", placeholder: "000001.SZ", autocapitalize: "characters" });
  const side = el(
    "select",
    {},
    el("option", { value: "buy" }, "买入"),
    el("option", { value: "sell" }, "卖出"),
  );
  return el(
    "details",
    { class: "fold fill-extra" },
    el("summary", {}, "记一笔订单单之外的成交"),
    el(
      "div",
      { class: "form-grid" },
      el("div", { class: "field" }, el("label", {}, "时段"), when),
      clockField,
      el("div", { class: "field" }, el("label", {}, "代码"), symbol),
      el("div", { class: "field" }, el("label", {}, "方向"), side),
      fillInput(draft, "quantity", "股数", { step: "1", inputmode: "numeric" }),
      fillInput(draft, "price", "成交价", { step: "0.01" }),
      fillInput(draft, "commission", "手续费（可选）", { step: "0.01", placeholder: "按费率计算" }),
    ),
    el(
      "div",
      { class: "fill-actions" },
      el(
        "button",
        {
          class: "btn",
          onclick: () => {
            const entry = {
              time: when.value === "other" ? clock.value : when.value,
              symbol: symbol.value.trim().toUpperCase(),
              action: side.value,
              outcome: "filled",
              quantity: Number(draft.quantity),
              price: Number(draft.price),
              commission: draft.commission ? Number(draft.commission) : null,
            };
            postFills(book, { trade_date: day, fills: [entry] });
          },
        },
        "记下这笔",
      ),
    ),
  );
}

/* One session's record: the whole-sheet shortcuts while it is open, then each
   order key, then what the sheet did not ask for. A settled session takes
   corrections the same way and says what they do. */
function fillSessionForm(session, book) {
  const day = session.trade_date;
  const drafts = (tradingView.fillDrafts[day] ||= {});
  const save = () => {
    const entries = [];
    for (const row of session.rows) {
      const draft = drafts[row.key];
      if (!draft || !draft.outcome) continue;
      const entry = { time: row.time, symbol: row.symbol, action: row.action, outcome: draft.outcome };
      if (draft.outcome === "filled") {
        const quantity = Number(draft.quantity || row.ordered);
        const price = Number(draft.price);
        if (!(price > 0) || !Number.isInteger(quantity) || quantity <= 0) {
          toast(`${row.symbol}：请填写成交价与股数`, true);
          return;
        }
        Object.assign(entry, {
          price,
          quantity,
          commission: draft.commission ? Number(draft.commission) : null,
        });
      }
      entries.push(entry);
    }
    if (!entries.length) {
      toast("没有要保存的改动", true);
      return;
    }
    postFills(book, { trade_date: day, fills: entries });
  };
  const notes = [
    session.settled
      ? "这一场已结算。在这里改动是更正：下一次运行把差额（股数、现金、成本与已实现盈亏）记在它结算的那一场，曲线在那一天体现，此前各天不重算。"
      : null,
    !session.settled && !session.closed ? "这一场还没收盘：15:00 之后再记录它。" : null,
    session.post_hoc ? "这一场的订单单是事后补跑出来的，当天没人拿到它，未记录的订单按未成交结算。" : null,
    session.default ? `整场已记为「${FILL_OUTCOME_LABELS[session.default]}」，逐笔记录优先。` : null,
  ].filter(Boolean);
  return el(
    "div",
    { class: "fill-session" },
    ...notes.map((text) => el("div", { class: "meta-line" }, text)),
    session.settled
      ? null
      : el(
          "div",
          { class: "fill-actions" },
          el(
            "button",
            { class: "btn primary", onclick: () => postFills(book, { trade_date: day, outcome: "simulated" }) },
            "全部按模拟成交",
          ),
          el(
            "button",
            { class: "btn", onclick: () => postFills(book, { trade_date: day, outcome: "not_traded" }) },
            "全部未成交",
          ),
        ),
    session.rows.length
      ? el(
          "div",
          { class: "fill-rows" },
          ...session.rows.map((row) => fillRow(row, (drafts[row.key] ||= {}), session.settled)),
        )
      : el("div", { class: "empty" }, "这一场没有订单"),
    session.rows.length
      ? el("div", { class: "fill-actions" }, el("button", { class: "btn", onclick: save }, "保存逐笔记录"))
      : null,
    offSheetForm(day, book),
  );
}

function fillSessionLabel(session) {
  if (session.settled) return `${fmtDate(session.trade_date)} · 已结算`;
  if (!session.closed) return `${fmtDate(session.trade_date)} · 未收盘`;
  return `${fmtDate(session.trade_date)} · ${session.unresolved ? `待记录 ${session.unresolved} 笔` : "已记录"}`;
}

/* The book's fill record: off, it offers the switch; on, it shows what manual
   execution has cost so far, which sessions still need their outcomes, and the
   form for the session picked. */
function paperFillsPanel(payload, book) {
  if (!payload) return null;
  const title = "成交记录";
  if (payload.state === "unreadable")
    return el("div", { class: "panel section-gap" }, panelHead(title), el("div", { class: "hint warn" }, payload.error));
  if (payload.mode === "off")
    return el(
      "div",
      { class: "panel section-gap fills-panel" },
      panelHead(title, el("span", { class: "mode-note" }, "按模拟成交结算")),
      el(
        "div",
        { class: "meta-line" },
        "照订单单手工下单时，可以改为按实际成交跟踪：每场收盘后记下每笔订单的实际结果，账户、收益与下一张订单单都从真实持仓出发，模拟成交另画一条线作对照。",
      ),
      el(
        "div",
        { class: "fill-actions" },
        el("button", { class: "btn", onclick: () => confirmRealFills(book) }, "改为按实际成交跟踪…"),
      ),
    );
  const totals = payload.totals || {};
  const sessions = payload.sessions || [];
  const panel = el(
    "div",
    { class: "panel section-gap fills-panel" },
    panelHead(
      title,
      payload.mode === "on"
        ? chip(
            payload.after ? `按实际成交 · ${fmtDate(payload.after)} 之后` : "按实际成交 · 自第一场",
            "这之后的每一场都按记录的成交结算",
          )
        : chip("已开启 · 下一次运行起生效", "下一次运行结算的第一场起按记录的成交结算"),
    ),
  );
  if (totals.sessions)
    panel.append(
      statTilesRow(
        presentTiles([
          {
            label: "执行成本",
            value: totals.execution_cost,
            fmt: fmtAmount,
            title: "两条线逐场收盘之差的合计：按模拟成交比实际多出的钱，含价差、费用、未成交、单外成交与更正",
          },
          { label: "价差", value: totals.price_cost, fmt: fmtAmount, title: "实际成交价相对模拟成交价（含滑点）之差 × 股数，买贵卖便宜为正" },
          { label: "费用差", value: totals.fee_cost, fmt: fmtAmount, title: "实际费用减模拟费用" },
          {
            label: "未成交",
            value: totals.missed,
            fmt: (count) => `${count} 笔`,
            title: `未成交或部分成交的订单；少成交的金额约 ${fmtAmount(totals.missed_notional)}`,
          },
          { label: "单外成交", value: totals.off_sheet, fmt: (count) => `${count} 笔` },
          { label: "更正", value: totals.corrections, fmt: (count) => `${count} 次` },
        ]),
      ),
    );
  if ((payload.awaiting || []).length)
    panel.append(
      el(
        "div",
        { class: "hint warn section-gap" },
        `${payload.awaiting.map(fmtDate).join("、")} 还有订单没有记录：记下之后，下一次运行才会结算并给出新的订单单。`,
      ),
    );
  panel.append(skippedChip(payload.skipped_lines) || "");
  if (!sessions.length) {
    panel.append(el("div", { class: "empty" }, "还没有要记录的一场"));
    return panel;
  }
  const pick =
    sessions.find((session) => session.trade_date === tradingView.fillDay) ||
    sessions.find((session) => !session.settled && session.closed && session.unresolved) ||
    sessions[0];
  tradingView.fillDay = pick.trade_date;
  const picker = el(
    "select",
    {
      "aria-label": "选择要记录的一场",
      onchange: (event) => {
        tradingView.fillDay = event.target.value;
        tradingView.signature = "";
        tradingView.refresh();
      },
    },
    ...sessions.map((session) => el("option", { value: session.trade_date }, fillSessionLabel(session))),
  );
  picker.value = pick.trade_date;
  panel.append(
    el("div", { class: "field fill-picker section-gap" }, el("label", {}, "哪一场"), picker),
    fillSessionForm(pick, book),
  );
  return panel;
}

const FILL_STATUS_LABELS = { filled: "成交", rejected: "拒单", unfilled: "未成交" };

// How a recorded fill compares with the simulated one (paper/fills.py
// compare); anything but the two agreeing is flagged.
const RECONCILE_STATUS = {
  filled: ["已成交", ""],
  none: ["均未成交", ""],
  missed: ["未成交", "warn"],
  partial: ["部分成交", "warn"],
  extra: ["多成交", "warn"],
  off_sheet: ["单外成交", "warn"],
};

/* One outcome as 股数 @ 价格, or why there is none. */
function outcomeText(outcome) {
  if (!outcome || !outcome.quantity) return outcome && outcome.reason ? `0（${outcome.reason}）` : "0";
  return `${fmtShares(outcome.quantity)} @ ${fmtPrice(outcome.price)}`;
}

/* A real-fill session key by key: the simulator's fill, the recorded one, and
   what the difference cost (positive = manual execution cost money). */
function reconciliationTable(rows) {
  return dataTable(
    [
      { label: "方向" },
      { label: "下单时段" },
      { label: "代码" },
      { label: "名称" },
      { label: "模拟", num: true, title: "模拟账户的成交：股数 @ 价格（含滑点）" },
      { label: "实际", num: true, title: "记录的成交：股数 @ 价格" },
      { label: "价差", num: true, title: "实际成交价相对模拟成交价，买贵或卖便宜为正（bp）" },
      { label: "价差金额", num: true, title: "价差 × 实际股数；正数是人工执行多花的钱" },
      { label: "费用差", num: true, title: "实际费用（佣金、过户费、印花税）减模拟费用" },
      { label: "状态" },
    ],
    rows.map((row) => {
      const [label, cls] = RECONCILE_STATUS[row.status] || [row.status, ""];
      return [
        actionCell(row.action),
        windowCell(row),
        row.symbol,
        row.name,
        outcomeText(row.simulated),
        outcomeText(row.real),
        Number.isFinite(row.price_bp) ? `${row.price_bp > 0 ? "+" : ""}${row.price_bp.toFixed(1)} bp` : "—",
        { value: fmtAmountOpt(row.price_cost), cls: row.price_cost > 0 ? "neg" : "" },
        { value: fmtAmountOpt(row.fee_cost), cls: row.fee_cost > 0 ? "neg" : "" },
        el("span", { class: `stat-chip ${cls}`.trim() }, label),
      ];
    }),
  );
}

/* A past day reads like today's panel: that morning's order sheet — its
   orders and the holdings they filled into — and then what actually filled.
   A day the book only settled has no sheet at all, and shows only its fills.
   A real-fill book adds the session against its simulated fill, and the
   corrections booked that day. */
function paperHistoryDay(day) {
  const sheet = day.target ? paperSheetBody(day) : [];
  // Only a rejected order carries a reason: a day where everything filled has
  // no 说明 to show, and a column of dashes is not one.
  const explained = day.fills.some((row) => row.reason);
  const reconciled = day.reconciliation;
  return el(
    "div",
    { class: "history-day-body" },
    ...sheet,
    reconciled && reconciled.rows.length
      ? [
          el("h4", { class: "subsection-title section-gap" }, "实际成交对模拟成交"),
          reconciliationTable(reconciled.rows),
          Number.isFinite(reconciled.gap)
            ? el(
                "div",
                { class: "meta-line" },
                "这一场按模拟成交收盘时多 ",
                el("span", { class: reconciled.gap > 0 ? "neg" : "" }, fmtAmount(reconciled.gap)),
                "（两条曲线当天的差，含未成交与单外成交的影响）",
              )
            : null,
        ]
      : null,
    (day.corrections || []).length
      ? [
          el("h4", { class: "subsection-title section-gap" }, "更正"),
          dataTable(
            [
              { label: "更正哪一场" },
              { label: "代码" },
              { label: "方向" },
              { label: "股数变动", num: true },
              { label: "现金变动", num: true },
              { label: "已实现变动", num: true },
            ],
            day.corrections.map((row) => [
              fmtDate(row.corrects),
              row.symbol,
              actionCell(row.action),
              Number.isFinite(row.quantity) ? `${row.quantity > 0 ? "+" : ""}${fmtShares(row.quantity)}` : "—",
              { value: fmtAmountOpt(row.cash), cls: signCls(row.cash) },
              { value: fmtAmountOpt(row.realized_pnl), cls: row.realized_pnl ? signCls(row.realized_pnl) : "" },
            ]),
          ),
        ]
      : null,
    el(
      "h4",
      { class: `subsection-title${sheet.length ? " section-gap" : ""}` },
      "成交",
    ),
    day.fills.length
      ? dataTable(
          [
            { label: "时间" },
            { label: "代码" },
            { label: "名称" },
            { label: "方向" },
            { label: "股数", num: true },
            { label: "成交价", num: true },
            { label: "费用", num: true, title: "佣金、印花税与持有期股息税" },
            { label: "状态" },
            ...(explained ? [{ label: "说明" }] : []),
          ],
          day.fills.map((row) => [
            fmtClock(row.matched_at),
            row.symbol,
            row.name,
            actionCell(row.action),
            fmtShares(row.quantity),
            fmtPrice(row.price),
            fmtAmountOpt(row.cost),
            {
              value: FILL_STATUS_LABELS[row.status] || row.status,
              cls: row.status === "rejected" ? "neg" : "",
            },
            ...(explained ? [row.reason] : []),
          ]),
        )
      : el("div", { class: "meta-line" }, "无"),
    skippedChip(day.skipped_lines),
  );
}

/* Every earlier trading day, newest first and folded: what the book decided
   that morning and what filled. A poll keeps the days the reader opened. */
function paperHistoryPanel(payload) {
  const days = payload.days || [];
  const panel = el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      "历史信号",
      days.length ? el("span", { class: "mode-note" }, `${days.length} 日`) : null,
    ),
  );
  if (payload.state === "unreadable") {
    panel.append(el("div", { class: "hint warn" }, payload.error));
    return panel;
  }
  if (!days.length) {
    panel.append(el("div", { class: "empty" }, "暂无"));
    return panel;
  }
  const list = el("div", { class: "history-list" });
  for (const day of days) {
    const filled = day.fills.filter((row) => row.status === "filled").length;
    const rejected = day.fills.filter((row) => row.status === "rejected").length;
    const unfilled = day.fills.filter((row) => row.status === "unfilled").length;
    const details = lazyDetails(
      [
        fmtDate(day.trade_date),
        `订单 ${day.orders.length}`,
        `成交 ${filled}`,
        rejected ? `拒单 ${rejected}` : null,
        unfilled ? `未成交 ${unfilled}` : null,
        (day.corrections || []).length ? `更正 ${day.corrections.length}` : null,
      ]
        .filter(Boolean)
        .join(" · "),
      () => paperHistoryDay(day),
      day.trade_date,
    );
    details.className =
      day.orders.length || day.fills.length ? "fold history-day" : "fold history-day idle";
    details.addEventListener("toggle", () => {
      if (details.open) tradingView.openDays.add(day.trade_date);
      else tradingView.openDays.delete(day.trade_date);
    });
    if (tradingView.openDays.has(day.trade_date)) details.open = true;
    list.append(details);
  }
  panel.append(list);
  return panel;
}

/* The book's curve: the out-of-sample replay of the artifact it trades, copied
   into the book when the book was created, chained into the book's own days
   over a 「Paper 起始」 divider — a band says which half belongs to the source
   experiment, and a divider marks where its Held-out slice opens when the
   replay has one. The card's miniature and the page's chart draw this one
   payload; a book with no copied history draws its own segment alone. */
function bookCurveChart(chart, source, opts) {
  const line = ((source || {}).series || [])[0];
  if (!line || !(line.dates || []).length) return equityChart(chart, opts);
  const joined = chainEquity(source, chart);
  const paperStart = ((chart.series || [])[0] || {}).dates || [];
  // A real-fill book draws its simulated track too, chained on the same
  // source history, so the two lines part only where execution did.
  const simulated = (chart.series || []).find((entry) => entry.key === "simulated");
  return equityChart(
    {
      // One strategy across two regimes: the legend says so, and the account
      // pane stays the book's own (the experiment has no account).
      series: [
        ...joined.series.map((entry) => ({
          ...entry,
          label: simulated ? "源实验 → 实际成交" : "源实验 → 模拟账户",
        })),
        simulated
          ? { ...chainSeries(line, simulated), key: "simulated", label: "源实验 → 按模拟成交" }
          : null,
      ].filter(Boolean),
      benchmark: joined.benchmark,
      account: chart.account,
    },
    {
      ...opts,
      bands: [
        {
          from: line.dates[0],
          to: line.dates[line.dates.length - 1],
          label: "源实验 · 样本外回测",
        },
      ],
      markers: [
        source.heldout_start ? { date: source.heldout_start, label: "Held-out" } : null,
        paperStart.length ? { date: paperStart[0], label: "Paper 起始" } : null,
      ].filter(Boolean),
    },
  );
}

/* The book's return: the tiles it has measured, one chart continuing the
   source experiment's out-of-sample replay into the book's own days, and what
   the trading cost. The statistics the day count still gates, and a benchmark
   that does not cover the book, say so in one caption instead of leaving a
   dash behind; the benchmark is always named as the book froze it. The first
   tile is the same return in CNY, from the P&L panel's payload. */
function paperEquityPanel(payload, pnl) {
  const stats = payload.statistics;
  const head = panelHead(
    "收益曲线",
    stats ? el("span", { class: "mode-note" }, `模拟账户 ${stats.days} 个交易日`) : null,
  );
  if (payload.state !== "ok")
    return el(
      "div",
      { class: "panel section-gap" },
      head,
      payload.state === "unreadable"
        ? el("div", { class: "hint warn" }, payload.error)
        : el("div", { class: "empty" }, "暂无"),
    );
  if (stats.days < payload.min_days)
    head.querySelector(".mode-note").title =
      `年化、Sharpe 与最大回撤自第 ${payload.min_days} 个交易日起给出`;
  const benchmark = payload.benchmark_label;
  const notes = [
    payload.benchmark_error
      ? `${benchmark} 读取失败：${payload.benchmark_error}`
      : !payload.benchmark_days
        ? `无${benchmark} 数据`
        : payload.benchmark_days < stats.days
          ? `${benchmark} 覆盖 ${payload.benchmark_days}/${stats.days} 日`
          : null,
    payload.source_error ? `源实验历史读取失败：${payload.source_error}` : null,
  ].filter(Boolean);
  const cost = [
    stats.fees === null ? null : `佣金 ${fmtAmount(stats.fees)}`,
    stats.stamp_duty === null ? null : `印花税 ${fmtAmount(stats.stamp_duty)}`,
    stats.dividend_tax ? `股息税 ${fmtAmount(stats.dividend_tax)}` : null,
    `成交 ${stats.fills} 笔`,
  ].filter(Boolean);
  const tiles = presentTiles([
    {
      label: "累计盈亏",
      value: pnl.total_pnl,
      fmt: fmtAmount,
      signed: true,
      title: `总资产 − 初始资金，按 ${fmtDate(pnl.mark_date)} 收盘价计；账户没有出入金`,
    },
    { label: "累计收益", value: stats.total_return, fmt: fmtPct, signed: true },
    { label: benchmark, value: stats.benchmark_return, fmt: fmtPct, signed: true },
    { label: "超额", value: stats.excess_return, fmt: fmtPct, signed: true },
    { label: "年化", value: stats.annualized_return, fmt: fmtPct, signed: true },
    { label: "Sharpe", value: stats.sharpe, fmt: fmtSharpe, signed: true },
    { label: "最大回撤", value: stats.max_drawdown, fmt: fmtPct },
    {
      label: "换手",
      value: stats.turnover,
      fmt: fmtSharpe,
      title: "成交名义额 / 初始资金",
    },
  ]);
  return el(
    "div",
    { class: "panel section-gap" },
    head,
    tiles.length ? statTilesRow(tiles) : null,
    notes.length ? el("div", { class: "meta-line section-gap" }, notes.join(" · ")) : null,
    payload.chart
      ? el(
          "div",
          { class: "section-gap" },
          bookCurveChart(payload.chart, payload.source, { width: 980, height: 240, ddH: 80 }),
        )
      : null,
    el("div", { class: "meta-line section-gap" }, cost.join(" · ")),
  );
}

function paperPositionsPanel(payload) {
  const account = payload.snapshot;
  const panel = el(
    "div",
    { class: "panel section-gap" },
    panelHead(
      "当前持仓",
      account && account.settled_through
        ? el("span", { class: "mode-note" }, `${fmtDate(account.settled_through)} 收盘`)
        : null,
    ),
  );
  if (!account) {
    panel.append(el("div", { class: "empty" }, "暂无快照"));
    return panel;
  }
  const positions = account.positions || [];
  const unmapped = positions.filter((row) => row.unmapped).length;
  panel.append(
    ...[
      el(
        "div",
        { class: "meta-line" },
        [
          `总资产 ${fmtAmountOpt(account.equity)}`,
          `现金 ${fmtAmountOpt(account.cash)}`,
          `持仓市值 ${fmtAmountOpt(account.market_value)}`,
          account.pending_order_count ? `待成交 ${account.pending_order_count} 笔` : null,
        ]
          .filter(Boolean)
          .join(" · "),
      ),
      unmapped ? el("div", { class: "hint warn" }, `${unmapped} 行无法映射`) : null,
      positions.length
        ? dataTable(
            [
              { label: "代码" },
              { label: "股数", num: true },
              { label: "可用", num: true },
              { label: "成本", num: true },
              { label: "最新价", num: true },
              { label: "市值", num: true },
              { label: "浮动盈亏", num: true },
              { label: "权重", num: true },
            ],
            positions.map((row) => [
              row.symbol,
              fmtShares(row.quantity),
              fmtShares(row.available_quantity),
              fmtPrice(row.average_cost),
              fmtPrice(row.last_price),
              fmtAmountOpt(row.market_value),
              { value: fmtAmountOpt(row.pnl), cls: signCls(row.pnl) },
              weightCell(row.weight, largestWeight(positions)),
            ]),
            { box: "limit section-gap" },
          )
        : el("div", { class: "empty" }, "无持仓"),
    ].filter(Boolean),
  );
  return panel;
}

/* What the book has made or lost, in CNY, and each name it ever traded with
   its share of it, best first. The figures are the Broker's own bookkeeping:
   a name's total is its unrealized P&L against the average cost plus what its
   sells realized. That cost carries the buy fees and is lowered by ex-date
   cash, and a sale is realized net of its fees, so the fee and dividend
   columns are already inside the total, as the caption says. The total leads,
   next to the name it sorts, so a phone reads it without scrolling sideways.
   The last line reconciles the names with the account; a gap there is a
   warning. */
function paperPnlPanel(payload) {
  const head = panelHead(
    "盈亏",
    payload.mark_date
      ? el("span", { class: "mode-note" }, `按 ${fmtDate(payload.mark_date)} 收盘价`)
      : null,
  );
  const panel = el("div", { class: "panel section-gap" }, head);
  if (payload.state !== "ok") {
    panel.append(
      payload.state === "unreadable"
        ? el("div", { class: "hint warn" }, payload.error)
        : el("div", { class: "empty" }, "暂无"),
    );
    return panel;
  }
  const signed = (value) => ({ value: fmtAmountOpt(value), cls: value ? signCls(value) : "" });
  panel.append(
    el(
      "div",
      { class: "meta-line" },
      "账户累计盈亏 ",
      el(
        "span",
        { class: signCls(payload.total_pnl) },
        `${fmtAmount(payload.total_pnl)}（${fmtPct(payload.total_return)}）`,
      ),
      " · 总资产 − 初始资金，账户没有出入金",
    ),
  );
  const rows = payload.instruments;
  if (!rows) {
    panel.append(el("div", { class: "hint warn" }, `分证券盈亏不可用：${payload.instruments_error}`));
    return panel;
  }
  panel.append(
    dataTable(
      [
        { label: "代码" },
        { label: "名称" },
        { label: "合计", num: true, title: "浮动盈亏 + 已实现" },
        { label: "股数", num: true },
        { label: "成本", num: true, title: "移动加权平均成本：含买入费用，扣除分红" },
        { label: "最新价", num: true },
        { label: "市值", num: true },
        { label: "浮动盈亏", num: true },
        { label: "已实现", num: true, title: "卖出部分对成本的盈亏，已扣卖出费用" },
        { label: "佣金", num: true, title: "佣金与过户费，已含在盈亏里" },
        { label: "印花税", num: true, title: "已含在盈亏里" },
        { label: "股息税", num: true, title: "卖出时按持有期补缴的股息红利税，已含在已实现盈亏里" },
        { label: "分红", num: true, title: "除权除息日入账的现金，已从成本中扣除" },
      ],
      rows.map((row) => [
        row.symbol,
        row.name,
        signed(row.total_pnl),
        row.quantity ? fmtShares(row.quantity) : "已清仓",
        fmtPrice(row.average_cost),
        fmtPrice(row.last_price),
        fmtAmountOpt(row.market_value),
        signed(row.unrealized_pnl),
        signed(row.realized_pnl),
        fmtAmount(row.commission),
        fmtAmount(row.stamp_duty),
        fmtAmount(row.dividend_tax),
        fmtAmount(row.dividends),
      ]),
      { box: "limit section-gap" },
    ),
    el(
      "div",
      { class: "meta-line section-gap" },
      "合计 = 浮动盈亏 + 已实现。成本含买入费用并扣除分红，已实现已扣卖出费用与股息税，所以佣金、印花税、股息税与分红都已含在盈亏里，单列只供参考。",
    ),
    el(
      "div",
      {
        class: payload.residual ? "hint warn" : "meta-line",
        title: "引擎没有利息等不归属到证券的现金项，差额只来自舍入",
      },
      `分证券合计 ${fmtAmount(payload.instruments_pnl)} · 与账户累计盈亏相差 ${fmtAmount(payload.residual)}`,
      payload.residual ? " · 流水与账户不一致" : null,
    ),
  );
  return panel;
}

function renderQmtPage() {
  tradingView = null;
  $topbarRight.replaceChildren();
  const unavailable = el(
    "span",
    { class: "badge state-stopped" },
    "后端未连接",
  );
  const page = el(
    "div",
    { id: "trading-page" },
    el("div", { class: "page-head" }, el("h2", {}, "实盘交易", unavailable)),
    statTilesRow([
      { label: "总资产", value: "—" },
      { label: "可用资金", value: "—" },
      { label: "持仓市值", value: "—" },
      { label: "持仓数", value: "—" },
      { label: "今日成交笔数", value: "—" },
      { label: "今日成交额", value: "—" },
    ]),
    qmtChartsPanel(),
    qmtEmptyPanel("持仓"),
    qmtEmptyPanel("成交"),
    qmtOrdersPanel(),
  );
  $main.replaceChildren(page);
}

function qmtChartsPanel() {
  return el(
    "div",
    { class: "panel section-gap" },
    el(
      "div",
      { class: "charts-row" },
      el(
        "div",
        { class: "chart-cell" },
        el("h4", { class: "subsection-title" }, "账户权益曲线"),
        el("div", { class: "empty" }, "后端未连接"),
      ),
      el(
        "div",
        { class: "chart-cell" },
        el("h4", { class: "subsection-title" }, "日成交额"),
        el("div", { class: "empty" }, "后端未连接"),
      ),
    ),
  );
}

function qmtEmptyPanel(title) {
  return el(
    "div",
    { class: "panel section-gap" },
    el("h4", {}, title),
    el("div", { class: "empty" }, "后端未连接"),
  );
}

function qmtOrdersPanel() {
  return el(
    "div",
    { class: "panel section-gap" },
    el(
      "details",
      { class: "fold" },
      el("summary", { class: "panel-summary" }, "委托"),
      el("div", { class: "empty" }, "后端未连接"),
    ),
  );
}
