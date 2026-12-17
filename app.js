'use strict';
/* LOTTO AI 모바일: 화면·저장·채점은 여기서, 번호 선정(파이썬 엔진)은 worker.js 에서 한다 */

const STORE_KEY = 'lotto.state.v1';
const RULE = 'duel-1.3';                        // 번호 선정 규칙 버전: 다른 규칙의 기록은 성적에 섞지 않는다
const EXPECTED = 0.8;                       // 무작위 세트 1개의 기대 일치 개수
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

let draws = [];                             // [회차, 번호1..번호6, 보너스]
let records = {};                           // 회차 -> {sets, random, detail}  (추천 기록)
let busy = false;
let loadedKey = '';
let rewindStop = false;

/* ---------------------------------------------------------------- 저장 */
function persist() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify({ draws, records })); } catch (e) { /* 저장 불가 환경: 이번 실행에서만 유지 */ }
}

async function loadState() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
    if (s && Array.isArray(s.draws) && s.draws.length) { draws = s.draws; records = s.records || {}; return; }
  } catch (e) { /* 저장본이 없거나 깨짐 -> 기본 데이터 사용 */ }
  draws = await (await fetch('seed_draws.json')).json();
  records = {};
  persist();
}

const lastRound = () => draws[draws.length - 1][0];
const drawKey = () => `${draws.length}/${draws[draws.length - 1].join(',')}`;

/* ---------------------------------------------------------------- 공 그리기 */
function ballColor(n) {
  if (n <= 10) return ['#FFC107', '#212529'];
  if (n <= 20) return ['#1976D2', '#fff'];
  if (n <= 30) return ['#D32F2F', '#fff'];
  if (n <= 40) return ['#616161', '#fff'];
  return ['#388E3C', '#fff'];
}
function balls(nums, hit) {
  return '<div class="balls">' + nums.map((n) => {
    const [bg, fg] = ballColor(n);
    return `<span class="ball${hit && hit.has(n) ? ' hit' : ''}" style="background:${bg};color:${fg}">${n}</span>`;
  }).join('') + '</div>';
}

/* ---------------------------------------------------------------- 엔진(worker) */
let worker = null;
const waiting = new Map();
let seq = 0;
let onEngineStatus = null;

/* 작업 스레드는 처음 필요할 때 만든다: 서비스 워커가 켜진 뒤에 만들어야 내려받은 엔진이 오프라인용으로 저장된다 */
async function getWorker() {
  if (worker) return worker;
  if ('serviceWorker' in navigator) {
    try {
      await Promise.race([navigator.serviceWorker.ready, new Promise((r) => setTimeout(r, 5000))]);
      for (let i = 0; i < 20 && !navigator.serviceWorker.controller; i++) await new Promise((r) => setTimeout(r, 100));
    } catch (e) { /* 서비스 워커 없이도 동작 */ }
  }
  worker = new Worker('worker.js');
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'status') { if (onEngineStatus) onEngineStatus(m.text); return; }
    const w = waiting.get(m.id);
    if (!w) return;
    if (m.type === 'progress') { if (w.onProgress) w.onProgress(m.pct); return; }
    waiting.delete(m.id);
    if (m.type === 'result') w.resolve(m.data); else w.reject(new Error(m.message));
  };
  worker.onerror = (e) => { for (const w of waiting.values()) w.reject(new Error(e.message || '엔진 오류')); waiting.clear(); };
  return worker;
}

async function call(type, payload, onProgress) {
  const w = await getWorker();
  return new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { resolve, reject, onProgress });
    w.postMessage({ id, type, payload });
  });
}

async function ensureLoaded() {
  if (loadedKey === drawKey()) return;
  await call('load', draws);
  loadedKey = drawKey();
}

/* ---------------------------------------------------------------- 과거 당첨 이력 */
/* 이 6개 번호가 지난 모든 회차에서 1~5등(6개 / 5개+보너스 / 5개 / 4개 / 3개 일치)에 해당했을 횟수 */
function prizeCounts(nums) {
  const mine = new Set(nums), cnt = [0, 0, 0, 0, 0];
  for (const d of draws) {
    let m = 0;
    for (let i = 1; i <= 6; i++) if (mine.has(d[i])) m++;
    if (m === 6) cnt[0]++;
    else if (m === 5) cnt[mine.has(d[7]) ? 1 : 2]++;
    else if (m === 4) cnt[3]++;
    else if (m === 3) cnt[4]++;
  }
  return cnt;
}
function prizeHtml(nums) {
  const c = prizeCounts(nums);
  return `<div class="prize${c[0] ? ' first' : ''}">과거 ${c.map((v, i) => `${i + 1}등 ${v}`).join(' · ')}</div>`;
}

/* ---------------------------------------------------------------- 채점 */
const matches = (sets, actual) => { const a = new Set(actual); return sets.map((s) => s.filter((n) => a.has(n)).length); };
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;

/* 세트별 등급: 6개=7, 5개+보너스=6, 그 밖에는 일치 개수. d = [회차, 번호6개, 보너스] */
function setTiers(sets, d) {
  const win = new Set(d.slice(1, 7));
  return sets.map((s) => { const m = s.filter((n) => win.has(n)).length; return m === 6 ? 7 : m === 5 && s.includes(d[7]) ? 6 : m; });
}
/* 승패: 가장 높은 등급의 세트부터 차례로 비교. 모델 승 1 · 무 0 · 대항 승 -1 */
function judge(a, b) {
  const x = a.slice().sort((p, q) => q - p), y = b.slice().sort((p, q) => q - p);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i] > y[i] ? 1 : -1;
  return 0;
}
function decidedBy(a, b) {
  for (let level = 7; level > 0; level--) {
    const p = a.filter((t) => t === level).length, q = b.filter((t) => t === level).length;
    if (p !== q) return `${level === 7 ? '6개' : level === 6 ? '5개+보너스' : level + '개'} 맞힌 세트 모델 ${p} : 대항 ${q}`;
  }
  return '맞힌 세트 구성이 같음';
}
function judged(aiSets, randSets, d) {
  const aiTier = setTiers(aiSets, d), randTier = setTiers(randSets, d);
  return { aiTier, randTier, win: judge(aiTier, randTier) };
}

/* 성적에 넣는 기록: 현재 규칙 + duel-1.2 로 이미 치른 1254회까지 */
const counts = (round, rec) => rec.rule === RULE || (rec.rule === 'duel-1.2' && round <= 1254);

function scoredRows() {
  const byRound = new Map(draws.map((d) => [d[0], d]));
  const rows = [];
  for (const key of Object.keys(records).map(Number).sort((a, b) => a - b)) {
    const d = byRound.get(key);
    if (!d) continue;
    const rec = records[key];
    if (!counts(key, rec)) continue;
    const actual = d.slice(1, 7);
    rows.push({ round: key, actual, ai: matches(rec.sets, actual), rand: matches(rec.random, actual), rec, ...judged(rec.sets, rec.random, d) });
  }
  return rows;
}

function summary(rows) {
  if (!rows.length) return '';
  const ai = rows.map((r) => mean(r.ai));
  const rd = rows.map((r) => mean(r.rand));
  const win = rows.filter((r) => r.win > 0).length;
  const lose = rows.filter((r) => r.win < 0).length;
  const hit3 = rows.reduce((s, r) => s + r.ai.filter((m) => m >= 3).length, 0);
  const hit3r = rows.reduce((s, r) => s + r.rand.filter((m) => m >= 3).length, 0);
  return `모델별 5세트 ${rows.length}회 · 세트당 평균 일치 ${mean(ai).toFixed(2)}개 (같은 회차 대항 ${mean(rd).toFixed(2)}개)\n` +
    `회차별 대항과 비교 ${win}승 ${rows.length - win - lose}무 ${lose}패\n` +
    `3개 이상 맞힌 세트 ${hit3}개 (대항 ${hit3r}개)\n` +
    `기록이 쌓일수록 순위가 선명해집니다. 연승에 도전해 보세요!`;
}

const sd = (a) => { if (a.length < 2) return 0; const m = mean(a); return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1)); };

/* 모델 5개 + 대항(5세트 평균)의 누적 순위표: 평균이 같으면 공동 순위, 이긴 주는 그 모델의 세트가 대항 5세트의 최고보다 높았던 주 */
function league(rows, names) {
  const rm = rows.map((r) => mean(r.rand));
  const out = names.map((name, j) => {
    const a = rows.map((r) => r.ai[j]);
    let run = 0, best = 0, wins = 0;
    rows.forEach((r) => { if (r.aiTier[j] > Math.max(...r.randTier)) { wins++; run++; best = Math.max(best, run); } else run = 0; });
    return { name, mean: mean(a), se: sd(a) / Math.sqrt(a.length), hit3: a.filter((x) => x >= 3).length, wins, cur: run, best };
  });
  out.push({ name: '대항(5세트 평균)', mean: mean(rm), se: sd(rm) / Math.sqrt(rm.length), hit3: null, wins: null, cur: null, best: null, rand: true });
  out.sort((x, y) => y.mean - x.mean);
  out.forEach((g) => { g.rank = 1 + out.filter((h) => h.mean > g.mean + 1e-9).length; });
  return out;
}

function leagueHtml(rows) {
  if (!rows.length) return '';
  const names = rows[rows.length - 1].rec.detail.map((d) => d.title);
  const lg = league(rows, names);
  const models = lg.filter((g) => !g.rand);
  const spread = Math.max(...models.map((g) => g.mean)) - Math.min(...models.map((g) => g.mean));
  const maxSe = Math.max(...models.map((g) => g.se));
  const note = rows.length < 2 ? '회차가 적어 아직 우열을 가릴 수 없습니다.'
    : spread < 2 * maxSe ? `모델 사이의 순위 차이(${spread.toFixed(2)}개)가 오차 범위 안입니다. 아직 승부는 알 수 없으니 기록을 더 쌓아 보세요!`
      : `모델 사이의 순위 차이(${spread.toFixed(2)}개)가 오차 범위를 넘습니다.`;
  const tr = lg.map((g) => `<tr><td>${g.rank}위</td><td style="text-align:left">${esc(g.name)}</td><td>${g.mean.toFixed(2)}<span class="muted"> ±${g.se.toFixed(2)}</span></td>` +
    `<td>${g.rand ? '-' : g.hit3}</td><td>${g.rand ? '-' : g.wins}</td><td>${g.rand ? '-' : g.cur + '/' + g.best}</td></tr>`).join('');
  return `<h2 style="margin-top:12px">모델 순위표</h2><div class="muted">모델 5개끼리 경쟁하고 대항은 5세트 평균으로 함께 비교합니다.</div>
    <table><tr><th>순위</th><th>참가자</th><th>평균(±오차)</th><th>3개↑</th><th>대항 최고 넘은 주</th><th>연승(현재/최장)</th></tr>${tr}</table>
    <div class="muted" style="margin-top:4px">${note} (승패는 가장 많이 맞힌 세트부터 차례로 비교합니다. 평균은 순위 참고용입니다)</div>`;
}

function weeklyLine(rows) {
  const r = rows[rows.length - 1];
  const names = r.rec.detail.map((d) => d.title);
  const best = Math.max(...r.ai);
  const top = names.filter((_, i) => r.ai[i] === best);
  const res = r.win > 0 ? '승' : r.win < 0 ? '패' : '무';
  const who = top.length === names.length ? `모든 모델 ${best}개 일치` : `가장 많이 맞힌 모델 ${top.join(', ')} (${best}개 일치)`;
  return `${r.round}회 결과: ${who} · ${decidedBy(r.aiTier, r.randTier)} (${{ 승: '승! 기분 좋은 한 주', 패: '아쉽지만 다음 주가 기다려져요', 무: '팽팽한 무승부' }[res]})`;
}

function resultCell(w) { return w > 0 ? ['모델 승', 'win'] : w < 0 ? ['대항 승', 'lose'] : ['무승부', '']; }

function scoreTable(rows, withDetail) {
  if (!rows.length) return '';
  let h = '';
  for (const r of rows.slice().reverse()) {
    const a = mean(r.ai), b = mean(r.rand), [txt, cls] = resultCell(r.win);
    const cell = (ms, avg) => `최고 ${Math.max(...ms)}<div class="muted">평균 ${avg.toFixed(1)}</div>`;
    const head = `<table><tr><td style="width:22%">${r.round}회</td><td style="width:26%">${cell(r.ai, a)}</td><td style="width:26%">${cell(r.rand, b)}</td><td class="${cls}" style="width:26%">${txt}</td></tr>` +
      `<tr><td colspan="4" class="muted" style="border-top:0;padding-top:0">${esc(decidedBy(r.aiTier, r.randTier))}</td></tr></table>`;
    if (!withDetail) { h += head; continue; }
    const hit = new Set(r.actual);
    const block = (sets, ms, names) => sets.map((s, i) =>
      `<div class="set"><div class="ttl">${esc(names[i])} · ${ms[i]}개 일치</div>${balls(s, hit)}</div>`).join('');
    const aiNames = r.rec.detail.map((d) => d.title);
    h += `<details><summary>${head}</summary>
      <div class="muted">당첨번호</div>${balls(r.actual)}
      <div class="muted">모델별 5세트</div>${block(r.rec.sets, r.ai, aiNames)}
      <div class="muted">대항 5세트</div>${block(r.rec.random, r.rand, r.rand.map((_, i) => `대항 ${i + 1}`))}
    </details>`;
  }
  return '<table><tr><th style="width:22%">회차</th><th style="width:26%">모델</th><th style="width:26%">대항</th><th style="width:26%">결과</th></tr></table>' + h;
}

/* ---------------------------------------------------------------- 화면 */
function renderHeader() {
  const d = draws[draws.length - 1];
  $('#last').textContent = `최근 ${d[0]}회 당첨 : ${d.slice(1, 7).join(', ')} + 보너스 ${d[7]}`;
  $('#go').textContent = `추천 받기 (${d[0] + 1}회)`;
}

function renderResult(round, detail, sets, random, note, pool) {
  const used = [...new Set(sets.flat())].sort((a, b) => a - b);
  const usedR = [...new Set(random.flat())].sort((a, b) => a - b);
  const aiHtml = sets.map((nums, i) => {
    const d = detail[i];
    const prob = d.metric && d.metric.length ? `<div class="prob">${esc(d.mt)}: ${d.metric.map((m) => `${m[0]} ${esc(m[1])}`).join(' · ')}</div>` : '';
    return `<div class="set"><div class="ttl">[SET ${i + 1}] ${esc(d.title)}</div>${balls(nums)}${prizeHtml(nums)}<div class="rule">${esc(d.rule)}</div>${prob}</div>`;
  }).join('');
  const rdHtml = random.map((nums, i) => `<div class="set"><div class="ttl">[SET ${i + 1}] 대항 ${i + 1}</div>${balls(nums)}${prizeHtml(nums)}</div>`).join('');
  const both = used.filter((n) => usedR.includes(n));
  $('#result').innerHTML =
    `<div class="card"><h2>${round}회 모델별 5세트</h2><div class="muted">${esc(note)}</div>${aiHtml}
       <div class="used">사용 번호 ${used.length}개: ${used.join(', ')}</div>
       ${pool && pool.length ? `<div class="muted" style="margin-top:4px">풀 ${pool.length}개 (최근 52회 최빈수): 풀에서 빠진 번호 ${Array.from({ length: 45 }, (_, i) => i + 1).filter((n) => !pool.includes(n)).join(', ')}</div>` : ''}</div>
     <div class="card"><h2>${round}회 대항 5세트</h2><div class="muted">모델에 맞서는 번호, 같은 제외 조건</div>${rdHtml}
       <div class="used">사용 번호 ${usedR.length}개: ${usedR.join(', ')}</div></div>
     <div class="muted" style="margin:0 4px 12px">둘 다 사용한 번호 ${both.length}개: ${both.join(', ') || '없음'}</div>`;
}

function renderSaved() {
  const rec = records[lastRound() + 1];
  if (rec && rec.rule === RULE) renderResult(lastRound() + 1, rec.detail, rec.sets, rec.random, '저장된 추천입니다. 새 회차가 입력되기 전에는 같은 번호가 나옵니다.', rec.pool);
  else $('#result').innerHTML = '';
}

function renderScore() {
  const rows = scoredRows();
  $('#sum').textContent = rows.length ? weeklyLine(rows) + '\n\n' + summary(rows) : '아직 채점된 기록이 없습니다.';
  $('#league').innerHTML = leagueHtml(rows);
  const old = Object.keys(records).map(Number).filter((r) => !counts(r, records[r]) && r <= lastRound()).length;
  if (old) $('#sum').textContent += `
이전 규칙으로 만든 기록 ${old}회는 성적에서 제외됩니다.`;
  const pending = Object.keys(records).map(Number).filter((r) => r > lastRound() && records[r].rule === RULE);
  if (pending.length) $('#sum').textContent += `\n채점 대기: ${pending.join('회, ')}회 (해당 회차를 입력하면 자동 채점)`;
  $('#scoreRows').innerHTML = scoreTable(rows, true);
  const avail = draws.length - 150;
  $('#rwMax').textContent = `회차 (최대 ${Math.max(avail, 0)})`;
  $('#rwN').max = Math.max(avail, 1);
}

function renderData() {
  $('#inRound').value = lastRound() + 1;
  const small = draws.slice(-8).reverse().map((d) =>
    `<div class="set"><div class="ttl">${d[0]}회</div>${balls(d.slice(1, 7))}<div class="muted">보너스 ${d[7]}</div></div>`).join('');
  $('#recent').innerHTML = small;
}

function renderAll() { renderHeader(); renderSaved(); renderScore(); renderData(); }

function setBusy(v) {
  busy = v;
  for (const id of ['#go', '#rwGo', '#addDraw', '#delLast', '#imp']) $(id).disabled = v;
}

function setBar(pct) {
  $('#bar').style.display = pct == null ? 'none' : 'block';
  if (pct != null) $('#barfill').style.width = `${pct}%`;
}

/* ---------------------------------------------------------------- 추천 */
async function recommend() {
  if (busy) return;
  setBusy(true);
  setBar(3);
  $('#status').style.color = 'var(--blue)';
  onEngineStatus = (t) => { $('#status').textContent = t; };
  const t0 = Date.now();
  try {
    $('#status').textContent = '엔진 준비 중...';
    await ensureLoaded();
    $('#status').textContent = '학습 중...';
    const res = await call('recommend', null, (p) => { setBar(p); $('#status').textContent = `학습 중 ${p}%`; });
    const detail = res.sets.map((s) => ({ title: s.title, rule: s.rule, mt: s.metric_title, metric: s.metric }));
    records[res.round] = { sets: res.sets.map((s) => s.nums), random: res.random, detail, pool: res.pool, rule: RULE };
    persist();
    renderResult(res.round, detail, records[res.round].sets, res.random, `추첨까지 설레는 기다림을 즐기세요 · 대항 5세트와 함께 기록됨 (${((Date.now() - t0) / 1000).toFixed(0)}초)`, res.pool);
    renderScore();
    $('#status').style.color = 'var(--green)';
    $('#status').textContent = `${res.round}회 추천 완료 · 행운을 응원합니다!`;
  } catch (e) {
    $('#status').style.color = 'var(--red)';
    $('#status').textContent = `오류: ${e.message}`;
  } finally {
    onEngineStatus = null;
    setBar(null);
    setBusy(false);
  }
}

/* ---------------------------------------------------------------- 되감기 */
async function rewind() {
  if (busy) return;
  const T = draws.length;
  const avail = T - 150;
  if (avail < 1) { $('#rwStatus').textContent = '되감을 수 있는 회차가 없습니다.'; return; }
  const n = Math.max(1, Math.min(avail, parseInt($('#rwN').value, 10) || 5));
  setBusy(true);
  rewindStop = false;
  $('#rwStop').disabled = false;
  $('#rwRows').innerHTML = '';
  $('#rwSum').textContent = '';
  onEngineStatus = (t) => { $('#rwStatus').textContent = t; };
  const rows = [];
  try {
    await ensureLoaded();
    for (let i = 1, t = T - n; t < T; t++, i++) {
      if (rewindStop) break;
      $('#rwStatus').textContent = `${i}/${n}회 진행 중 · ${draws[t][0]}회 학습·추천...`;
      const r = await call('rewind', { t });
      rows.push({ round: r.round, actual: r.actual, ai: r.ai, rand: r.rand, ...judged(r.ai_sets, r.rand_sets, draws[t]) });
      $('#rwRows').innerHTML = scoreTable(rows, false);
      $('#rwSum').textContent = summary(rows);
    }
    $('#rwStatus').textContent = (rewindStop ? '중단됨 · ' : '완료 · ') + `${rows.length}회 채점`;
  } catch (e) {
    $('#rwStatus').textContent = `오류: ${e.message}`;
  } finally {
    onEngineStatus = null;
    $('#rwStop').disabled = true;
    setBusy(false);
  }
}

/* ---------------------------------------------------------------- 데이터 입력·백업 */
function addDraw() {
  const round = parseInt($('#inRound').value, 10);
  const vals = [...document.querySelectorAll('#inNums input')].map((i) => parseInt(i.value, 10));
  const nums = vals.slice(0, 6), bonus = vals[6];
  if (!Number.isInteger(round) || round < 1) return alert('회차를 입력하세요.');
  if (vals.some((v) => !Number.isInteger(v) || v < 1 || v > 45)) return alert('번호는 1~45 사이 숫자 7개(번호 6개 + 보너스)여야 합니다.');
  if (new Set(nums).size !== 6) return alert('번호 6개가 서로 달라야 합니다.');
  if (nums.includes(bonus)) return alert('보너스는 번호 6개와 달라야 합니다.');
  const idx = draws.findIndex((d) => d[0] === round);
  if (idx < 0 && round !== lastRound() + 1) return alert(`다음 회차는 ${lastRound() + 1}회입니다. 회차를 확인하세요.`);
  if (idx >= 0 && !confirm(`${round}회가 이미 있습니다. 바꿀까요?`)) return;
  const row = [round, ...nums.slice().sort((a, b) => a - b), bonus];
  if (idx >= 0) draws[idx] = row; else draws.push(row);
  persist();
  document.querySelectorAll('#inNums input').forEach((i) => { i.value = ''; });
  renderAll();
  alert(`${round}회를 저장했습니다.`);
}

function delLast() {
  if (draws.length <= 151) return alert('더 이상 삭제할 수 없습니다.');
  if (!confirm(`${lastRound()}회를 삭제할까요?`)) return;
  draws.pop();
  persist();
  renderAll();
}

function exportData() {
  const blob = new Blob([JSON.stringify({ version: 1, draws, records })], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `lotto_backup_${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function importData(file) {
  try {
    const s = JSON.parse(await file.text());
    const ok = Array.isArray(s.draws) && s.draws.length > 150 && s.draws.every((d) => Array.isArray(d) && d.length === 8 && d.every(Number.isInteger));
    if (!ok) return alert('올바른 백업 파일이 아닙니다.');
    if (!confirm(`현재 데이터를 백업 파일(${s.draws[s.draws.length - 1][0]}회까지)로 바꿀까요?`)) return;
    draws = s.draws;
    records = s.records || {};
    persist();
    renderAll();
    alert('가져왔습니다.');
  } catch (e) {
    alert('파일을 읽지 못했습니다.');
  }
}

/* ---------------------------------------------------------------- 시작 */
function setup() {
  const box = $('#inNums');
  ['1', '2', '3', '4', '5', '6', '보너스'].forEach((p) => {
    box.insertAdjacentHTML('beforeend', `<input type="number" inputmode="numeric" min="1" max="45" placeholder="${p}">`);
  });
  document.querySelectorAll('nav button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach((x) => x.classList.toggle('on', x === b));
    document.querySelectorAll('section').forEach((s) => s.classList.toggle('on', s.id === `tab-${b.dataset.tab}`));
    window.scrollTo(0, 0);
  }));
  $('#go').addEventListener('click', recommend);
  $('#rwGo').addEventListener('click', rewind);
  $('#rwStop').addEventListener('click', () => { rewindStop = true; $('#rwStatus').textContent = '중단하는 중... (진행 중인 회차까지만 마칩니다)'; });
  $('#addDraw').addEventListener('click', addDraw);
  $('#delLast').addEventListener('click', delLast);
  $('#exp').addEventListener('click', exportData);
  $('#imp').addEventListener('click', () => $('#impFile').click());
  $('#impFile').addEventListener('change', (e) => { if (e.target.files[0]) importData(e.target.files[0]); e.target.value = ''; });

  let installEvt = null;
  window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); installEvt = e; $('#install').style.display = 'block'; });
  $('#install').addEventListener('click', async () => { if (installEvt) { installEvt.prompt(); installEvt = null; $('#install').style.display = 'none'; } });

  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => { /* 오프라인 저장 없이도 동작 */ });
}

setup();
loadState().then(renderAll).catch((e) => { $('#last').textContent = `데이터를 불러오지 못했습니다: ${e.message}`; });
