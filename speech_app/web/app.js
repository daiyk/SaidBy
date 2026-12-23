'use strict';

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Everything shown comes from file names, transcripts or the server, so it is
// escaped before it is put into the page.
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

const svg = (body) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
const ICONS = {
  mic: svg('<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>'),
  box: svg('<path d="M21 8 12 3 3 8v8l9 5 9-5V8z"/><path d="m3 8 9 5 9-5M12 13v8"/>'),
  sliders: svg('<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>'),
  info: svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>'),
  upload: svg('<path d="M12 16V4M7 9l5-5 5 5M5 20h14"/>'),
  audio: svg('<path d="M9 18V6l10-2v12"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="16.5" cy="16" r="2.5"/>'),
  video: svg('<rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/>'),
  x: svg('<path d="M6 6l12 12M18 6 6 18"/>'),
  play: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6.5" y="5" width="4" height="14" rx="1"/><rect x="13.5" y="5" width="4" height="14" rx="1"/></svg>',
  back: svg('<path d="M15 5l-7 7 7 7"/>'),
  download: svg('<path d="M12 4v12M7 11l5 5 5-5M5 20h14"/>'),
  copy: svg('<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>'),
  folder: svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/>'),
  retry: svg('<path d="M4 12a8 8 0 1 0 2.5-5.8M4 4v4h4"/>'),
  check: svg('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
};
const icon = (name, extra = '') => `<span class="icon ${extra}">${ICONS[name] || ''}</span>`;

function setHTML(element, html) {
  // Re-rendering identical markup would drop focus and restart animations.
  if (element && element.__html !== html) {
    element.innerHTML = html;
    element.__html = html;
  }
}

function fmtTime(seconds) {
  seconds = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = String(seconds % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
}

function fmtTook(seconds) {
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
}

function fmtBytes(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

// "90", "1:30" or "1:02:03" as seconds; null when empty; NaN when not a time.
function parseTime(text) {
  text = String(text || '').trim();
  if (!text) return null;
  if (!/^\d+(\.\d+)?(:\d{1,2}(\.\d+)?){0,2}$/.test(text)) return NaN;
  return text.split(':').reduce((total, part) => total * 60 + Number(part), 0);
}

const LANGUAGES = {
  af: 'Afrikaans', am: 'Amharic', ar: 'Arabic', as: 'Assamese', az: 'Azerbaijani', ba: 'Bashkir',
  be: 'Belarusian', bg: 'Bulgarian', bn: 'Bengali', bo: 'Tibetan', br: 'Breton', bs: 'Bosnian',
  ca: 'Catalan', cs: 'Czech', cy: 'Welsh', da: 'Danish', de: 'German', el: 'Greek', en: 'English',
  es: 'Spanish', et: 'Estonian', eu: 'Basque', fa: 'Persian', fi: 'Finnish', fo: 'Faroese',
  fr: 'French', gl: 'Galician', gu: 'Gujarati', ha: 'Hausa', haw: 'Hawaiian', he: 'Hebrew',
  hi: 'Hindi', hr: 'Croatian', ht: 'Haitian Creole', hu: 'Hungarian', hy: 'Armenian',
  id: 'Indonesian', is: 'Icelandic', it: 'Italian', ja: 'Japanese', jw: 'Javanese', ka: 'Georgian',
  kk: 'Kazakh', km: 'Khmer', kn: 'Kannada', ko: 'Korean', la: 'Latin', lb: 'Luxembourgish',
  ln: 'Lingala', lo: 'Lao', lt: 'Lithuanian', lv: 'Latvian', mg: 'Malagasy', mi: 'Maori',
  mk: 'Macedonian', ml: 'Malayalam', mn: 'Mongolian', mr: 'Marathi', ms: 'Malay', mt: 'Maltese',
  my: 'Burmese', ne: 'Nepali', nl: 'Dutch', nn: 'Norwegian Nynorsk', no: 'Norwegian', oc: 'Occitan',
  pa: 'Punjabi', pl: 'Polish', ps: 'Pashto', pt: 'Portuguese', ro: 'Romanian', ru: 'Russian',
  sa: 'Sanskrit', sd: 'Sindhi', si: 'Sinhala', sk: 'Slovak', sl: 'Slovenian', sn: 'Shona',
  so: 'Somali', sq: 'Albanian', sr: 'Serbian', su: 'Sundanese', sv: 'Swedish', sw: 'Swahili',
  ta: 'Tamil', te: 'Telugu', tg: 'Tajik', th: 'Thai', tk: 'Turkmen', tl: 'Tagalog', tr: 'Turkish',
  tt: 'Tatar', uk: 'Ukrainian', ur: 'Urdu', uz: 'Uzbek', vi: 'Vietnamese', yi: 'Yiddish',
  yo: 'Yoruba', yue: 'Cantonese', zh: 'Chinese',
};
const languageName = (code) => LANGUAGES[code] || code;

const MODES = {
  transcribe: { label: 'Text', hint: 'Plain text, nothing else.' },
  timestamps: { label: 'Timestamps', hint: 'Text with times, ready to use as subtitles.' },
  diarize: { label: 'Speakers', hint: 'Shows who said what, with times. Uses a speaker model too.' },
};
const FORMATS = {
  txt: ['Plain text', '.txt'],
  srt: ['Subtitles', '.srt'],
  vtt: ['Web subtitles', '.vtt'],
  json: ['Data', '.json'],
  maxqda: ['MAXQDA or ATLAS.ti', '.txt'],
  nvivo: ['NVivo', '.txt'],
};
const formatOptions = (selected) => ['srt', 'vtt', 'txt', 'json', 'maxqda', 'nvivo'].map((f) => (
  `<option value="${f}"${f === selected ? ' selected' : ''}>${esc(FORMATS[f][0])} (${FORMATS[f][1]})</option>`
)).join('');
const SPEAKER_COLORS = ['#4353e0', '#d9480f', '#0c8599', '#9c36b5', '#2b8a3e', '#c2255c', '#b86e00', '#5f3dc4'];

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const ui = {
  server: null,      // latest snapshot from the app
  view: 'home',
  options: null,     // choices on the Transcribe page
  result: null,      // { job, result, formats } of the open transcript
  search: '',
  exportOpen: false,
  showLegacy: false,
  notices: null,
  tokenDraft: '',
};

async function api(method, path, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch (_) { /* no JSON body */ }
  if (!response.ok) throw new Error((data && data.error) || `The app did not answer (${response.status}).`);
  return data;
}

// Run an action and show its error, if any, instead of failing silently.
async function attempt(promise) {
  try {
    return await promise;
  } catch (error) {
    toast(error.message, { bad: true });
    return null;
  }
}

function toast(message, { bad = false, action = null, onAction = null } = {}) {
  const element = document.createElement('div');
  element.className = `toast${bad ? ' bad' : ''}`;
  element.innerHTML = `<span>${esc(message)}</span>${action ? `<button type="button">${esc(action)}</button>` : ''}`;
  if (action) $('button', element).addEventListener('click', () => { onAction(); element.remove(); });
  $('#toasts').append(element);
  setTimeout(() => element.remove(), bad ? 9000 : 6000);
}

const modelsOf = (kind, installedOnly = false) => ui.server.models.filter(
  (m) => m.kind === kind && (!installedOnly || m.installed),
);
const modelById = (id) => ui.server.models.find((m) => m.id === id);
const native = () => ui.server.app.native_dialogs;

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------

function show(view) {
  ui.view = view;
  ui.exportOpen = false;
  if (view !== 'result') {
    $('#player').pause();
  }
  for (const section of $$('.view')) section.hidden = section.id !== `view-${view}`;
  for (const item of $$('.nav-item')) {
    item.classList.toggle('active', item.dataset.nav === (view === 'result' ? 'home' : view));
  }
  $('.main').scrollTop = 0;
  if (view === 'models') api('POST', '/api/models/refresh').catch(() => {});
  render();
}

function renderNav(state) {
  $('#update-pending').hidden = !state.app.updating;
  const active = state.models.filter((m) => m.download && m.download.state === 'downloading');
  const badge = $('#nav-downloads');
  badge.hidden = active.length === 0;
  if (active.length) {
    const done = active.reduce((sum, m) => sum + m.download.done, 0);
    const total = active.reduce((sum, m) => sum + m.download.total, 0);
    badge.textContent = total ? `${Math.floor((done / total) * 100)}%` : '…';
  }
}

// ---------------------------------------------------------------------------
// Transcribe page
// ---------------------------------------------------------------------------

// What a job can run on: a device is 'cuda', 'intel', 'mps' or 'cpu'.
const DEVICE_LABELS = { cpu: 'Processor', cuda: 'NVIDIA graphics card', mps: 'Apple graphics', intel: 'Intel graphics' };
const deviceName = (state, device, other = '') => state.graphics.names[device] || other || DEVICE_LABELS[device] || device;

// The choice in the settings; automatic when it names something that is gone.
function defaultDevice(state) {
  const device = state.settings.device;
  return state.devices && !state.devices.includes(device) ? 'auto' : device;
}

function initOptions(state) {
  // Without a speaker model, start on a choice that works right away.
  const canTellSpeakers = modelsOf('diarization', true).length > 0;
  ui.options = {
    mode: state.settings.mode === 'diarize' && !canTellSpeakers ? 'timestamps' : state.settings.mode,
    asr: state.selection.asr_model,
    diar: state.selection.diarization_model,
    language: state.settings.language || 'auto',
    device: '',  // as in the settings
  };
  $('#speaker-label').value = state.settings.speaker_label || 'Speaker';
}

function fillSelect(select, options, value) {
  const html = options.map((o) => (
    `<option value="${esc(o.value)}"${o.disabled ? ' disabled' : ''}>${esc(o.label)}</option>`
  )).join('');
  setHTML(select, html);
  if (select.value !== value) select.value = value;
}

function renderOptions(state) {
  const options = ui.options;
  const speech = modelsOf('asr', true);
  const speakers = modelsOf('diarization', true);

  // Follow the app when a remembered model is gone or the first one arrives.
  if (!speech.some((m) => m.id === options.asr)) options.asr = state.selection.asr_model;
  if (!speakers.some((m) => m.id === options.diar)) options.diar = state.selection.diarization_model;

  for (const button of $$('#mode button')) {
    button.setAttribute('aria-checked', String(button.dataset.mode === options.mode));
  }
  $('#mode-hint').textContent = MODES[options.mode].hint;

  const more = { value: '__more', label: 'Get more models…' };
  fillSelect($('#asr-model'), speech.length
    ? [...speech.map((m) => ({ value: m.id, label: m.name })), more]
    : [{ value: '', label: 'No speech model yet' }, more], options.asr);
  const asr = modelById(options.asr);
  $('#asr-hint').textContent = asr ? asr.summary : 'Download one on the Models page to begin.';

  const diarize = options.mode === 'diarize';
  $('#diar-field').hidden = !diarize;
  $('#label-field').hidden = !diarize;
  fillSelect($('#diar-model'), speakers.length
    ? [...speakers.map((m) => ({ value: m.id, label: m.name })), more]
    : [{ value: '', label: 'No speaker model yet' }, more], options.diar);
  const diar = modelById(options.diar);
  $('#diar-hint').textContent = diar ? diar.summary : 'Needed to tell speakers apart.';
  $('#speakers-field').hidden = !(diarize && diar && diar.speaker_hints);

  const codes = asr && asr.languages ? asr.languages : Object.keys(LANGUAGES);
  const sorted = [...codes].sort((a, b) => languageName(a).localeCompare(languageName(b)));
  if (options.language !== 'auto' && !codes.includes(options.language)) options.language = 'auto';
  fillSelect($('#language'), [
    { value: 'auto', label: 'Detect automatically' },
    ...sorted.map((code) => ({ value: code, label: languageName(code) })),
  ], options.language);

  const devices = state.devices || [];
  if (options.device && state.devices && !devices.includes(options.device)) options.device = '';
  const usual = defaultDevice(state) === 'auto' ? devices[0] : defaultDevice(state);
  fillSelect($('#device'), [
    { value: '', label: usual ? `As in the settings (${deviceName(state, usual)})` : 'As in the settings' },
    ...devices.map((d) => ({ value: d, label: deviceName(state, d) })),
  ], options.device);
  $('#device-hint').textContent = state.devices
    ? 'A choice here counts for the next job only.'
    : 'Checking what this computer has…';
  const used = options.device || usual;
  setHTML($('#runs-on'), used ? `${used === 'cpu' ? 'Runs on the processor' : `Uses ${esc(deviceName(state, used))}`} · <button class="link" type="button" data-nav="settings" data-part="graphics">Change</button>` : '');

  const ready = state.staged.filter((item) => !item.error).length;
  let reason = '';
  if (state.app.updating) reason = 'Wait for the update to finish.';
  else if (!asr) reason = 'Download a speech model to begin.';
  else if (diarize && !diar) reason = 'Download a speaker model, or choose Text or Timestamps.';
  else if (!ready) reason = 'Add a file to begin.';
  const start = $('#start');
  start.disabled = Boolean(reason);
  start.textContent = ready > 1 ? `Transcribe ${ready} files` : ready === 1 ? 'Transcribe 1 file' : 'Transcribe';
  $('#start-hint').textContent = reason;
}

function mediaMeta(item) {
  const parts = [];
  if (item.duration) parts.push(fmtTime(item.duration));
  parts.push(item.kind === 'video' ? 'Video' : 'Audio');
  return parts;
}

function jobMeta(job) {
  const parts = [];
  if (job.duration) parts.push(fmtTime(job.duration));
  if (job.status === 'done' && job.options.mode === 'diarize') {
    parts.push(`${job.summary.speakers} speaker${job.summary.speakers === 1 ? '' : 's'}`);
  } else {
    parts.push(MODES[job.options.mode].label);
  }
  if (job.status === 'done' && job.summary.language) parts.push(languageName(job.summary.language));
  const speech = modelById(job.options.asr_model);
  if (speech) parts.push(speech.name);
  if (job.status === 'done' && job.summary.seconds) parts.push(`took ${fmtTook(job.summary.seconds)}`);
  return parts;
}

const metaHTML = (parts) => `<span class="parts">${parts.map((p) => `<span>${esc(p)}</span>`).join('')}</span>`;

function stagedRow(item) {
  const meta = item.error
    ? `<span class="bad">${esc(item.error)}</span>`
    : metaHTML(mediaMeta(item));
  return `<div class="row">
    <div class="row-icon">${icon(item.kind === 'video' ? 'video' : 'audio')}</div>
    <div><div class="row-title" title="${esc(item.path)}">${esc(item.name)}</div><div class="row-meta">${meta}</div></div>
    <div class="row-actions"><button class="btn quiet icon-only" data-unstage="${esc(item.id)}" title="Remove from the list" aria-label="Remove ${esc(item.name)}">${icon('x')}</button></div>
  </div>`;
}

function activeRow(job) {
  const running = job.status === 'running';
  const percent = Math.round(job.progress * 100);
  const status = job.stopping ? 'Stopping…'
    : running ? `${esc(job.stage_label || 'Working')} · ${percent}%` : 'Waiting for its turn';
  return `<div class="row">
    <div class="row-icon">${icon(job.kind === 'video' ? 'video' : 'audio')}</div>
    <div>
      <div class="row-title">${esc(job.name)}</div>
      <div class="row-meta"><strong>${status}</strong>${metaHTML(jobMeta(job))}</div>
      <div class="progress${running && percent < 2 ? ' waiting' : ''}"><i style="width:${running ? percent : 0}%"></i></div>
    </div>
    <div class="row-actions"><button class="btn small" data-cancel="${esc(job.id)}"${job.stopping ? ' disabled' : ''}>Stop</button></div>
  </div>`;
}

function finishedRow(job) {
  const done = job.status === 'done';
  const chip = done
    ? `<span class="chip good">${icon('check', 'small')}Done</span>`
    : job.status === 'error' ? '<span class="chip bad">Failed</span>' : '<span class="chip">Stopped</span>';
  const error = job.error ? `<div class="row-meta"><span class="bad">${esc(job.error)}</span></div>` : '';
  const note = done && job.summary.note ? `<div class="row-meta">${esc(job.summary.note)}</div>` : '';
  const actions = done
    ? `<button class="btn small" data-open="${esc(job.id)}">Open</button>`
    : `<button class="btn small" data-retry="${esc(job.id)}">${icon('retry', 'small')}Try again</button>`;
  return `<div class="row${done ? ' clickable' : ''}"${done ? ` data-open="${esc(job.id)}"` : ''}>
    <div class="row-icon">${icon(job.kind === 'video' ? 'video' : 'audio')}</div>
    <div>
      <div class="row-head"><div class="row-title">${esc(job.name)}</div>${chip}</div>
      <div class="row-meta">${metaHTML(jobMeta(job))}</div>
      ${error}${note}
    </div>
    <div class="row-actions">${actions}<button class="btn quiet icon-only" data-remove="${esc(job.id)}" title="Remove from the list" aria-label="Remove ${esc(job.name)}">${icon('x')}</button></div>
  </div>`;
}

function listBlock(title, count, rows, actions = '') {
  if (!rows.length) return '';
  return `<div class="list">
    <div class="list-head"><h2>${esc(title)}<span class="count">${count}</span></h2>${actions}</div>
    <div class="rows card">${rows.join('')}</div>
  </div>`;
}

function renderWelcome(state) {
  const element = $('#welcome');
  const hasSpeech = modelsOf('asr', true).length > 0;
  element.hidden = hasSpeech;
  if (hasSpeech) return;
  const picks = ['whisper-large-v3-turbo', 'whisper-small', 'whisper-large-v3', 'cohere-transcribe-2-nano']
    .map(modelById).filter(Boolean);
  const cards = picks.map((m) => {
    const d = m.download;
    const busy = d && d.state === 'downloading';
    const status = busy
      ? `<div class="progress"><i style="width:${d.total ? (d.done / d.total) * 100 : 0}%"></i></div><span>${fmtBytes(d.done)} of ${fmtBytes(d.total)}</span>`
      : d && d.state === 'error' ? `<span class="bad">${esc(d.error)}</span>` : `<span>${fmtBytes(m.size_bytes)} download</span>`;
    return `<button class="pick" type="button" data-download="${esc(m.id)}"${busy ? ' disabled' : ''}>
      <strong>${esc(m.name)}</strong>${m.recommended ? '<span class="chip accent">Recommended</span>' : ''}
      <span>${esc(m.summary)}</span>${status}
    </button>`;
  }).join('');
  setHTML(element, `<div class="card welcome">
    <h2>Welcome. First, pick a speech model</h2>
    <p class="lead">A model is what turns speech into text. It is downloaded once and then works without the internet. You can add or remove models at any time.</p>
    <div class="welcome-grid">${cards}</div>
    <button class="link" type="button" data-nav="models">See all models, including speaker models</button>
  </div>`);
}

// ---------------------------------------------------------------------------
// The NVIDIA add-on (Windows)
// ---------------------------------------------------------------------------

const NVIDIA_STAGES = { verify: 'Checking the download', unpack: 'Unpacking', test: 'Trying it out' };

function nvidiaProgress(n) {
  const percent = n.total ? (n.done / n.total) * 100 : 0;
  const text = NVIDIA_STAGES[n.stage]
    ? `${NVIDIA_STAGES[n.stage]}…`
    : n.done ? `${fmtBytes(n.done)} of ${fmtBytes(n.total)}` : 'Starting…';
  return `<div class="grow"><div class="progress${percent ? '' : ' waiting'}"><i style="width:${percent}%"></i></div>
    <small>${text}</small></div>
    ${n.stage === 'test' ? '' : '<button class="btn small" data-nvidia="cancel">Cancel</button>'}`;
}

const restartButton = (state) => (state.app.can_restart
  ? '<button class="btn primary small" data-nvidia="restart">Restart now</button>' : '');

// Asked once on the Transcribe page. Afterwards only what needs an answer shows up there.
function renderNvidiaOffer(state) {
  const n = state.nvidia;
  const element = $('#nvidia-offer');
  let body = '';
  if (n && n.state === 'installing') {
    body = `<div class="setting"><div class="grow"><strong>Installing the NVIDIA add-on</strong><small>You can keep working meanwhile.</small></div></div>
      <div class="setting">${nvidiaProgress(n)}</div>`;
  } else if (n && n.state === 'ready') {
    body = `<div class="setting"><div class="grow"><strong>The NVIDIA add-on is installed</strong><small>${state.app.can_restart ? 'It is used after a restart.' : 'Close the app and open it again to use it.'}</small></div>${restartButton(state)}</div>`;
  } else if (n && n.state === 'failed') {
    body = `<div class="setting"><div class="grow"><strong>Your NVIDIA card is not used</strong><small>${esc(n.problem)} The app works without it.</small></div><button class="btn small" data-nav="settings" data-part="graphics">Settings</button></div>`;
  } else if (n && n.error) {
    body = `<div class="setting"><div class="grow"><strong>The NVIDIA add-on was not installed</strong><small class="bad">${esc(n.error)}</small></div>
      <button class="btn quiet small" data-nvidia="cancel">Close</button><button class="btn small" data-nvidia="install">Try again</button></div>`;
  } else if (n && n.offer) {
    body = `<div class="setting"><div class="grow"><strong>Transcribe faster with your ${esc(n.card)}</strong>
      <small>A free add-on lets the app use the card. It is a ${fmtBytes(n.download_bytes)} download from PyTorch and takes ${fmtBytes(n.disk_bytes)} of disk space. ${(state.devices || [])[0] === 'intel' ? `Without it, the app uses your ${esc(deviceName(state, 'intel'))}, which is slower.` : 'You can also add it later in the settings.'}</small></div>
      <button class="btn quiet small" data-nvidia="dismiss">No, thanks</button><button class="btn primary small" data-nvidia="install">${icon('download', 'small')}Get the add-on</button></div>`;
  }
  element.hidden = !body;
  setHTML(element, body ? `<div class="card panel offer">${body}</div>` : '');
}

// One row of the settings; with a choice in front when `device` is given.
function graphicsRow(state, { device = '', title, text, buttons = '' }) {
  const words = `<span class="grow"><strong>${esc(title)}</strong><small>${esc(text)}</small></span>`;
  if (!device) return `<div class="setting">${words}${buttons}</div>`;
  const usable = device === 'auto' || (state.devices || []).includes(device);
  const chosen = device === defaultDevice(state);
  return `<div class="setting"><label class="choice grow${usable ? '' : ' off'}">
    <input type="radio" name="device-setting" value="${device}" data-setting="device"${chosen ? ' checked' : ''}${usable ? '' : ' disabled'}>${words}</label>${buttons}</div>`;
}

function hardwareText(state) {
  const found = state.graphics.hardware;
  if (!found.length) {  // on Linux, only what the models can use is known
    return Object.values(state.graphics.names).join('\n')
      || (state.devices ? 'No graphics hardware was found.' : 'Looking…');
  }
  return found.map((g) => {
    const notes = [];
    if (g.maker !== 'apple') notes.push(g.memory >= 2 ** 30 ? `${Math.round(g.memory / 2 ** 30)} GB of memory` : "shares the computer's memory");
    if (!['nvidia', 'intel', 'apple'].includes(g.maker)) notes.push('not supported by this app');
    return [g.name, ...notes].join(' · ');
  }).join('\n');
}

function nvidiaRow(state, card) {
  const n = state.nvidia;
  const row = (text, buttons = '') => graphicsRow(state, { device: 'cuda', title: (n && n.card) || card || deviceName(state, 'cuda'), text, buttons });
  if (!n) {
    if ((state.devices || []).includes('cuda')) return row('Ready to use.');
    return card && state.devices ? row('Cannot be used: this version of the app or the driver of the card does not support it.') : '';
  }
  const remove = '<button class="btn quiet small danger" data-nvidia="remove">Remove</button>';
  const size = `${fmtBytes(n.disk_bytes)} on disk`;
  if (n.state === 'installing') return `${row('The add-on is being installed.')}<div class="setting">${nvidiaProgress(n)}</div>`;
  if (n.state === 'active') return row(`Ready to use with the add-on · ${size}`, remove);
  if (n.state === 'ready') return row(`The add-on is installed. Restart the app to use it · ${size}`, remove + restartButton(state));
  if (n.state === 'failed') return row(`${n.problem} The app works without it.`, remove);
  if (n.state === 'removing') return row('The add-on is removed. Its files are deleted when the app is opened the next time.', restartButton(state));
  if (n.can_install) {
    return row(`The fastest choice. Needs an add-on from PyTorch: ${fmtBytes(n.download_bytes)} download, ${size}.`,
      `<button class="btn primary small" data-nvidia="install">${icon('download', 'small')}Get the add-on</button>`);
  }
  return n.card || card ? row(n.problem || 'Cannot be used.') : '';
}

function intelRow(state, name) {
  const devices = state.devices || [];
  const row = (text) => graphicsRow(state, { device: 'intel', title: deviceName(state, 'intel', name), text });
  if (!devices.includes('intel')) {
    return name && state.devices ? row('Cannot be used by this app. A newer graphics driver from Intel may help.') : '';
  }
  return row(devices.indexOf('intel') < devices.indexOf('cpu')
    ? 'Ready to use, nothing to install. Small models and some others stay on the processor.'
    : 'Ready to use, but the processor of this computer is probably faster.');
}

function graphicsPanel(state) {
  const n = state.nvidia;
  const devices = state.devices || [];
  const named = (maker) => (state.graphics.hardware.find((g) => g.maker === maker) || {}).name || '';
  const leftover = n && n.leftover_bytes && !['installing', 'removing'].includes(n.state)
    ? graphicsRow(state, {
      title: 'Unfinished or older files of the NVIDIA add-on',
      text: `${fmtBytes(n.leftover_bytes)} on disk. An unfinished download continues where it stopped.`,
      buttons: n.state === 'none' ? '<button class="btn quiet small danger" data-nvidia="remove">Delete</button>' : '',
    }) : '';
  const whisper = state.settings.whisper_apple_gpu;
  return `<div class="card panel" id="graphics">
    <h2>Graphics acceleration</h2>
    <p>Graphics hardware can make transcripts several times faster. Your choice counts for every job, unless you pick something else for one under “More options”.</p>
    <div class="setting"><div class="grow"><strong>Found in this computer</strong><small class="lines">${esc(hardwareText(state))}</small></div></div>
    ${n && n.error ? `<p class="bad">${esc(n.error)}</p>` : ''}
    <div role="radiogroup" aria-label="Graphics acceleration">
    ${graphicsRow(state, {
    device: 'auto', title: 'Automatic (recommended)',
    text: devices.length ? `Picks the fastest. Now: ${deviceName(state, devices[0])}` : 'Checking what this computer has…',
  })}
    ${nvidiaRow(state, named('nvidia'))}
    ${intelRow(state, named('intel'))}
    ${devices.includes('mps') ? graphicsRow(state, { device: 'mps', title: deviceName(state, 'mps'), text: 'Ready to use.' }) : ''}
    ${graphicsRow(state, { device: 'cpu', title: 'Processor only', text: 'Works on every computer. Graphics hardware is not used.' })}
    </div>
    ${leftover}
    ${devices.includes('mps') ? `<div class="setting"><div class="grow"><strong>Run Whisper models on the Apple GPU</strong><small>Several times faster on Apple Silicon Macs. The technology behind it is still marked experimental: switch it off if a transcript looks wrong.</small></div><label class="switch"><input type="checkbox" data-setting="whisper_apple_gpu"${whisper ? ' checked' : ''}><span></span></label></div>` : ''}
  </div>`;
}

function nvidiaAction(action) {
  if (action === 'restart') attempt(api('POST', '/api/restart'));
  else if (action === 'remove') {
    const n = ui.server.nvidia;
    confirmDialog('Remove the NVIDIA add-on?', 'The app then works without the card. You can download the add-on again in the settings.', 'Remove',
      () => attempt(api('DELETE', '/api/nvidia')).then((done) => {
        if (done && n.state !== 'active') toast('The add-on was removed.');
      }));
  } else attempt(api('POST', `/api/nvidia/${action}`));
}

function renderHome(state) {
  renderWelcome(state);
  renderNvidiaOffer(state);
  renderOptions(state);

  const active = state.jobs.filter((j) => j.status === 'queued' || j.status === 'running').reverse();
  const finished = state.jobs.filter((j) => !['queued', 'running'].includes(j.status));
  const anything = state.staged.length + state.jobs.length > 0;
  $('#dropzone').classList.toggle('compact', anything);
  const types = [...state.extensions.audio, ...state.extensions.video].map((e) => e.slice(1)).join(', ');
  $('#dropzone-types').textContent = `Works with ${types}`;

  const saveAll = native() && finished.some((j) => j.status === 'done')
    ? '<button class="btn small" data-export-all>Save all…</button>' : '';
  setHTML($('#lists'), [
    listBlock('Ready to start', state.staged.length, state.staged.map(stagedRow),
      state.staged.length > 1 ? '<button class="btn quiet small" data-unstage-all>Remove all</button>' : ''),
    listBlock('In progress', active.length, active.map(activeRow)),
    listBlock('Finished', finished.length, finished.map(finishedRow),
      `${saveAll}<button class="btn quiet small" data-clear>Clear list</button>`),
  ].join(''));
}

async function startJobs() {
  const start = parseTime($('#clip-start').value);
  const length = parseTime($('#clip-length').value);
  if (Number.isNaN(start) || Number.isNaN(length)) {
    toast('Write times as minutes:seconds, for example 12:30.', { bad: true });
    return;
  }
  const options = ui.options;
  const button = $('#start');
  button.disabled = true;
  const answer = await attempt(api('POST', '/api/start', {
    mode: options.mode,
    asr_model: options.asr,
    diarization_model: options.diar,
    language: options.language,
    device: options.device,
    min_speakers: $('#min-speakers').value,
    max_speakers: $('#max-speakers').value,
    start: start || 0,
    duration: length,
    speaker_label: $('#speaker-label').value,
  }));
  if (answer) {
    options.device = '';
    render();
  }
}

async function uploadFiles(files) {
  // Only used in a web browser. The desktop window hands over file paths
  // instead, which needs no copy.
  for (const file of files) {
    toast(`Adding ${file.name}…`);
    try {
      const response = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
        method: 'POST', body: file,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => null);
        throw new Error((data && data.error) || `Could not add ${file.name}.`);
      }
    } catch (error) {
      toast(error.message, { bad: true });
    }
  }
}

// ---------------------------------------------------------------------------
// Result page
// ---------------------------------------------------------------------------

async function openResult(jobId) {
  const data = await attempt(api('GET', `/api/jobs/${jobId}/result`));
  if (!data) return;
  ui.result = data;
  ui.search = '';
  const player = $('#player');
  player.pause();
  if (data.job.has_audio) {
    player.src = `/api/jobs/${jobId}/audio`;
  } else {
    player.removeAttribute('src');
    player.load();
  }
  show('result');
  renderResult();
}

const speakerColor = (name) => {
  const index = ui.result.result.speakers.indexOf(name);
  return index < 0 ? 'var(--faint)' : SPEAKER_COLORS[index % SPEAKER_COLORS.length];
};

function highlight(text, query) {
  if (!query) return esc(text);
  const lower = text.toLowerCase();
  const needle = query.toLowerCase();
  let out = '';
  let from = 0;
  for (let at = lower.indexOf(needle); at >= 0; at = lower.indexOf(needle, from)) {
    out += `${esc(text.slice(from, at))}<mark>${esc(text.slice(at, at + needle.length))}</mark>`;
    from = at + needle.length;
  }
  return out + esc(text.slice(from));
}

function transcriptHTML() {
  const { job, result } = ui.result;
  const query = ui.search.trim();
  const timed = job.options.mode !== 'transcribe';
  const playable = job.has_audio;
  const rows = [];
  result.segments.forEach((segment, index) => {
    if (query && !segment.text.toLowerCase().includes(query.toLowerCase())) return;
    const speaker = segment.speaker
      ? `<div class="seg-speaker" style="--c:${speakerColor(segment.speaker)}"><span class="swatch"></span>${esc(segment.speaker)}</div>` : '';
    rows.push(`<div class="seg${timed ? '' : ' plain'}" data-seg="${index}"${playable ? ' title="Click to play from here"' : ''}>
      ${timed ? `<div class="seg-time">${fmtTime(segment.start)}</div>` : ''}
      <div>${speaker}<div class="seg-text">${highlight(segment.text, query)}</div></div>
    </div>`);
  });
  if (!result.segments.length) return '<div class="empty">No speech was found in this recording.</div>';
  if (!rows.length) return '<div class="empty">Nothing matches your search.</div>';
  return rows.join('');
}

function renderResult() {
  if (!ui.result) return;
  const { job, result, formats } = ui.result;
  const facts = [fmtTime(result.total_duration), MODES[job.options.mode].label];
  if (result.language) facts.push(languageName(result.language));
  const speech = modelById(job.options.asr_model);
  if (speech) facts.push(speech.name);
  if (result.offset) facts.push(`From ${fmtTime(result.offset)}`);

  const totals = {};
  for (const segment of result.segments) {
    if (segment.speaker) totals[segment.speaker] = (totals[segment.speaker] || 0) + (segment.end - segment.start);
  }
  const spoken = Object.values(totals).reduce((a, b) => a + b, 0) || 1;
  const speakerChips = result.speakers.map((name) => (
    `<button class="speaker-chip" type="button" data-rename="${esc(name)}" style="--c:${speakerColor(name)}" title="Rename this speaker">
      <span class="swatch"></span>${esc(name)}<small>${Math.round(((totals[name] || 0) / spoken) * 100)}%</small>
    </button>`
  )).join('');

  const menu = ui.exportOpen ? `<div class="menu-list">${formats.map((f) => (
    `<button type="button" data-export="${f}"><span>${esc(FORMATS[f][0])}</span><small>${esc(FORMATS[f][1])}</small></button>`
  )).join('')}${formats.includes('nvivo') ? '<button type="button" class="menu-help" data-research-help>How to import into research software</button>' : ''}</div>` : '';

  const player = job.has_audio ? `<div class="player card">
      <button class="btn icon-only" id="play" type="button" aria-label="Play or pause">${icon('play')}</button>
      <span class="time" id="clock">0:00 / ${fmtTime(result.total_duration)}</span>
      <input type="range" id="seek" min="0" max="${result.total_duration}" step="0.1" value="0" aria-label="Position">
      <select id="speed" aria-label="Playback speed">
        ${[0.75, 1, 1.25, 1.5, 2].map((r) => `<option value="${r}"${r === 1 ? ' selected' : ''}>${r}×</option>`).join('')}
      </select>
    </div>` : '';

  setHTML($('#result'), `
    <div class="result-head">
      <button class="btn quiet" type="button" data-nav="home">${icon('back')}Back</button>
      <div class="titles">
        <h1>${esc(job.name)}</h1>
        <p class="lead">${facts.map(esc).join(' · ')}</p>
      </div>
      <div class="result-actions">
        <button class="btn" type="button" id="copy">${icon('copy')}Copy text</button>
        <div class="menu">
          <button class="btn primary" type="button" id="export">${icon('download')}Save as…</button>
          ${menu}
        </div>
      </div>
    </div>
    ${player}
    ${result.speakers.length ? `<div class="speakers">${speakerChips}</div>` : ''}
    <div class="toolbar">
      <input type="search" id="search" placeholder="Search in the transcript" value="${esc(ui.search)}">
      <span class="count" id="match-count"></span>
    </div>
    <div class="transcript card" id="transcript">${transcriptHTML()}</div>
  `);
  showMatchCount();
  syncPlayer();
}

function showMatchCount() {
  const query = ui.search.trim();
  $('#match-count').textContent = query
    ? `${$$('#transcript .seg').length} of ${ui.result.result.segments.length} lines` : '';
}

function syncPlayer() {
  const player = $('#player');
  const play = $('#play');
  if (!play || !ui.result) return;
  const { result } = ui.result;
  setHTML(play, icon(player.paused ? 'play' : 'pause'));
  $('#clock').textContent = `${fmtTime(player.currentTime + result.offset)} / ${fmtTime(result.total_duration + result.offset)}`;
  const seek = $('#seek');
  if (document.activeElement !== seek) seek.value = player.currentTime;

  // Times in the transcript are on the original file's timeline; the saved
  // audio starts at the clip's beginning.
  const now = player.currentTime + result.offset;
  let current = -1;
  if (!player.paused || player.currentTime > 0) {
    for (let i = 0; i < result.segments.length; i += 1) {
      if (result.segments[i].start <= now + 0.05) current = i; else break;
    }
  }
  for (const element of $$('.seg.current')) {
    if (Number(element.dataset.seg) !== current) element.classList.remove('current');
  }
  const target = current >= 0 ? $(`.seg[data-seg="${current}"]`) : null;
  if (target && !target.classList.contains('current')) {
    target.classList.add('current');
    if (!player.paused) target.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
}

async function exportResult(format) {
  const jobId = ui.result.job.id;
  ui.exportOpen = false;
  renderResult();
  if (native()) {
    const answer = await attempt(api('POST', `/api/jobs/${jobId}/export`, { format }));
    if (answer && answer.path) {
      toast('Saved.', { action: 'Show file', onAction: () => attempt(api('POST', '/api/reveal', { path: answer.path })) });
    }
    return;
  }
  const data = await attempt(api('GET', `/api/jobs/${jobId}/export?format=${format}`));
  if (!data) return;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data.text], { type: 'text/plain;charset=utf-8' }));
  link.download = data.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

async function copyText() {
  const data = await attempt(api('GET', `/api/jobs/${ui.result.job.id}/export?format=txt`));
  if (!data) return;
  try {
    await navigator.clipboard.writeText(data.text);
  } catch (_) {
    // Older web views only allow copying from a selected text field.
    const area = document.createElement('textarea');
    area.value = data.text;
    document.body.append(area);
    area.select();
    document.execCommand('copy');
    area.remove();
  }
  toast('Copied to the clipboard.');
}

// ---------------------------------------------------------------------------
// Dialogs
// ---------------------------------------------------------------------------

function openDialog(html, onSubmit) {
  const dialog = $('#dialog');
  dialog.innerHTML = `<form method="dialog">${html}</form>`;
  dialog.onclose = null;
  $('form', dialog).addEventListener('submit', (event) => {
    event.preventDefault();
    if (onSubmit(new FormData(event.target)) !== false) dialog.close();
  });
  for (const button of $$('[data-close]', dialog)) button.addEventListener('click', () => dialog.close());
  dialog.showModal();
  const first = $('input', dialog);
  if (first) { first.focus(); first.select(); }
}

function renameSpeaker(name) {
  openDialog(`
    <h2>Rename speaker</h2>
    <p>The new name replaces “${esc(name)}” everywhere in this transcript.</p>
    <input type="text" name="name" value="${esc(name)}" maxlength="60" autocomplete="off" required>
    <div class="dialog-actions">
      <button class="btn" type="button" data-close>Cancel</button>
      <button class="btn primary" type="submit">Rename</button>
    </div>`, (form) => {
    const next = String(form.get('name') || '').trim();
    if (!next || next === name) return true;
    attempt(api('POST', `/api/jobs/${ui.result.job.id}/speaker`, { old: name, new: next })).then((data) => {
      if (data) { ui.result = data; renderResult(); }
    });
    return true;
  });
}

function askToken(model) {
  const page = `https://huggingface.co/${model.repo}`;
  openDialog(`
    <h2>${esc(model.name)} needs a free account</h2>
    <p>Its makers ask everyone to accept their terms once on Hugging Face, the site that hosts it. This takes about two minutes.</p>
    <ol>
      <li>Open the <a href="#" data-link="${esc(page)}">model page</a>, sign in or create an account, and accept the terms.</li>
      <li>Create an access token of type “Read” on the <a href="#" data-link="https://huggingface.co/settings/tokens">tokens page</a>.</li>
      <li>Paste the token here.</li>
    </ol>
    <input type="password" name="token" placeholder="hf_…" autocomplete="off" required>
    <p class="hint">The token stays on this computer and is only sent to Hugging Face when downloading.</p>
    <div class="dialog-actions">
      <button class="btn" type="button" data-close>Cancel</button>
      <button class="btn primary" type="submit">Download</button>
    </div>`, (form) => {
    const token = String(form.get('token') || '').trim();
    if (!token) return false;
    attempt(api('POST', `/api/models/${model.id}/download`, { token }));
    return true;
  });
}

function confirmDialog(title, text, action, onConfirm) {
  openDialog(`
    <h2>${esc(title)}</h2>
    <p>${esc(text)}</p>
    <div class="dialog-actions">
      <button class="btn" type="button" data-close>Cancel</button>
      <button class="btn primary" type="submit">${esc(action)}</button>
    </div>`, () => { onConfirm(); return true; });
}

function researchHelp() {
  openDialog(`
    <h2>Import into research software</h2>
    <p>The saved file carries the times, so clicking a passage plays the recording from there. Keep the original recording at hand: each program asks for it.</p>
    <h3>MAXQDA</h3>
    <ol><li>Save as “MAXQDA or ATLAS.ti”.</li><li>In MAXQDA, open the Import tab, choose Transcripts, then transcripts with timestamps, and pick the file.</li><li>Select the recording when asked.</li></ol>
    <h3>ATLAS.ti</h3>
    <ol><li>Save as “MAXQDA or ATLAS.ti”.</li><li>Choose Add Documents, then Import Transcript, and pick the file and the recording.</li></ol>
    <h3>NVivo</h3>
    <ol><li>Save as “NVivo”, and import the recording into your project.</li><li>Open the recording, turn on edit mode, and on the Edit tab click Import Rows.</li><li>Create one row for each Tab Delimited Line, and untick “File includes header row”.</li><li>Map the columns in order: Timespan, Speaker (type the name), Content. Without speakers there are only Timespan and Content.</li></ol>
    <div class="dialog-actions"><button class="btn primary" type="submit">Close</button></div>`, () => true);
}

function exportAllDialog() {
  openDialog(`
    <h2>Save all finished transcripts</h2>
    <p>Choose a format, then the folder to save into. Plain-text results are always saved as .txt.</p>
    <select name="format">${formatOptions('srt')}</select>
    <div class="dialog-actions">
      <button class="btn" type="button" data-close>Cancel</button>
      <button class="btn primary" type="submit">Choose folder…</button>
    </div>`, (form) => {
    attempt(api('POST', '/api/export-all', { format: form.get('format') })).then((answer) => {
      if (answer && answer.folder) {
        toast(`Saved ${answer.saved} file${answer.saved === 1 ? '' : 's'}.`, {
          action: 'Show folder', onAction: () => attempt(api('POST', '/api/reveal', { path: answer.folder })),
        });
      }
    });
    return true;
  });
}

function requestDownload(modelId) {
  const model = modelById(modelId);
  if (!model) return;
  if (model.gated && !ui.server.settings.has_token) askToken(model);
  else attempt(api('POST', `/api/models/${modelId}/download`, {}));
}

// ---------------------------------------------------------------------------
// Models page
// ---------------------------------------------------------------------------

const meter = (value) => `<span class="meter">${[1, 2, 3, 4, 5].map((i) => `<i${i <= value ? ' class="on"' : ''}></i>`).join('')}</span>`;

function modelCard(model) {
  const d = model.download;
  const languages = model.kind !== 'asr' ? ''
    : `<span>${model.languages ? `${model.languages.length} languages` : 'About 100 languages'}</span>`;
  const limit = model.max_speakers ? `<span>Up to ${model.max_speakers} speakers</span>` : '';
  const facts = `<div class="model-facts">
    <span>Accuracy${meter(model.accuracy)}</span><span>Speed${meter(model.speed)}</span>
    ${languages}${limit}
    <a href="#" data-link="${esc(model.license_url)}">${esc(model.license)} licence</a>
  </div>`;

  let foot;
  if (d && d.state === 'downloading') {
    const percent = d.total ? (d.done / d.total) * 100 : 0;
    foot = `<div class="grow"><div class="progress${d.done ? '' : ' waiting'}"><i style="width:${percent}%"></i></div>
      <div class="status">${d.done ? `${fmtBytes(d.done)} of ${fmtBytes(d.total)}` : 'Starting…'}</div></div>
      <button class="btn small" data-cancel-download="${esc(model.id)}">Cancel</button>`;
  } else if (model.installed) {
    const where = { bundled: 'Included with the app', cache: 'Already on this computer', downloaded: 'Downloaded' }[model.source];
    foot = `<span class="chip good">${icon('check', 'small')}Ready</span><span class="status grow">${where}</span>
      ${model.removable ? `<button class="btn quiet small danger" data-remove-model="${esc(model.id)}">Remove</button>` : ''}`;
  } else {
    foot = `<span class="status grow">${fmtBytes(model.size_bytes)}${model.gated ? ' · needs a free account' : ''}</span>
      <button class="btn primary small" data-download="${esc(model.id)}">${icon('download', 'small')}Download</button>`;
  }
  const error = d && d.state === 'error'
    ? `<div class="error">${esc(d.error)} <button class="link" data-cancel-download="${esc(model.id)}">Dismiss</button></div>` : '';

  return `<div class="card model">
    <div class="model-top"><h3>${esc(model.name)}</h3>${model.recommended ? '<span class="chip accent">Recommended</span>' : ''}</div>
    <p>${esc(model.summary)}</p>
    ${facts}${error}
    <div class="model-foot">${foot}</div>
  </div>`;
}

function renderModels(state) {
  const section = (kind, title, text) => {
    const all = modelsOf(kind);
    const main = all.filter((m) => !m.legacy || m.installed || m.download);
    const legacy = all.filter((m) => m.legacy && !m.installed && !m.download);
    const shown = ui.showLegacy ? [...main, ...legacy] : main;
    const toggle = legacy.length && !ui.showLegacy
      ? '<div class="legacy-toggle"><button class="link" data-show-legacy>Show older models</button></div>' : '';
    return `<div class="model-section"><h2>${title}</h2><p>${text}</p>
      <div class="model-grid">${shown.map(modelCard).join('')}</div>${toggle}</div>`;
  };
  setHTML($('#models'), [
    section('asr', 'Speech models', 'Turn speech into text. You need one. Larger models are more accurate and slower.'),
    section('diarization', 'Speaker models', 'Tell speakers apart. Only needed for transcripts that show who spoke.'),
    `<p class="hint">Models are kept in ${esc(state.app.models_dir)}</p>`,
  ].join(''));
}

// ---------------------------------------------------------------------------
// Settings and About
// ---------------------------------------------------------------------------

function renderSettings(state) {
  const chosen = document.activeElement && document.activeElement.name === 'device-setting';
  const s = state.settings;
  const toggle = (name, on) => `<label class="switch"><input type="checkbox" data-setting="${name}"${on ? ' checked' : ''}><span></span></label>`;
  const folder = s.auto_save_folder
    ? `<small>${esc(s.auto_save_folder)}</small>` : '<small>Next to the original file</small>';
  const folderButtons = native()
    ? `<button class="btn small" data-choose-folder>Choose folder…</button>${s.auto_save_folder ? '<button class="btn quiet small" data-reset-folder>Use original location</button>' : ''}`
    : '';
  setHTML($('#settings'), `
    <div class="card panel">
      <h2>Saving</h2>
      <p>Finished transcripts stay in the app until you remove them. You can also have a file written straight away.</p>
      <div class="setting"><div class="grow"><strong>Save a file when a transcript is finished</strong><small>Otherwise, use “Save as…” on a transcript.</small></div>${toggle('auto_save', s.auto_save)}</div>
      <div class="setting"><div class="grow"><strong>Format</strong><small>Plain-text results are always saved as .txt.</small></div>
        <select data-setting="auto_save_format">${formatOptions(s.auto_save_format)}</select></div>
      <div class="setting"><div class="grow"><strong>Where</strong>${folder}</div>${folderButtons}</div>
      ${native() ? '' : `<div class="setting"><div class="grow"><strong>Folder</strong><small>Leave empty to save next to the original file.</small></div><input type="text" data-setting="auto_save_folder" value="${esc(s.auto_save_folder)}" placeholder="Full path of a folder"></div>`}
      <div class="setting"><div class="grow"><strong>Keep audio for playback</strong><small>Stores a small copy of the sound with each transcript, so you can click a line and listen.</small></div>${toggle('keep_preview_audio', s.keep_preview_audio)}</div>
    </div>
    ${graphicsPanel(state)}
    <div class="card panel">
      <h2>Hugging Face token</h2>
      <p>Only needed to download models that ask you to accept their terms. It is stored on this computer and sent nowhere except Hugging Face, during such a download.</p>
      <div class="setting"><div class="grow"><strong>${s.has_token ? 'A token is saved' : 'No token saved'}</strong></div>
        <input type="password" id="token-input" placeholder="hf_…" autocomplete="off">
        <button class="btn small" data-save-token>Save</button>
        ${s.has_token ? '<button class="btn quiet small danger" data-clear-token>Forget</button>' : ''}</div>
    </div>
    <div class="card panel">
      <h2>Storage</h2>
      <div class="setting"><div class="grow"><strong>Models</strong><small>${esc(state.app.models_dir)}</small></div><button class="btn small" data-reveal="${esc(state.app.models_dir)}">Show</button></div>
      <div class="setting"><div class="grow"><strong>Transcripts and settings</strong><small>${esc(state.app.data_dir)}</small></div><button class="btn small" data-reveal="${esc(state.app.data_dir)}">Show</button></div>
    </div>`);
  // Arrow keys move through the choices, so the new page must keep the focus there.
  if (chosen) $('input[name="device-setting"]:checked')?.focus();
  const tokenInput = $('#token-input');
  if (tokenInput && tokenInput.value !== ui.tokenDraft) tokenInput.value = ui.tokenDraft;
}

function renderAbout(state) {
  const credits = state.models.filter((m) => m.credit).map((m) => m.credit);
  const unique = [...new Set(credits)];
  setHTML($('#about'), `
    <div class="card panel">
      <h2>${esc(state.app.name)}</h2>
      <p>Transcripts that show who said what, made on your own computer.</p>
      <p>Version ${esc(state.app.version)}</p>
      <p><button class="btn small" data-check-updates>${state.app.can_update ? 'Check for updates' : 'Open the download page'}</button></p>
      <p>Everything runs on this computer. Your recordings and transcripts are never uploaded, and the app sends no usage statistics. The internet is only used when you ask for it: to download a model or an add-on, or to check for a new version.</p>
    </div>
    <div class="card panel">
      <h2>Credits</h2>
      <p>This app is built on the work of others.</p>
      <ul class="credits">
        ${unique.map((c) => `<li>${esc(c)}</li>`).join('')}
        <li>Includes pyannote.audio, Copyright (c) 2020 CNRS, MIT License.</li>
        <li>Audio and video decoding by FFmpeg, through PyAV.</li>
        <li>Runs on PyTorch, CTranslate2, faster-whisper and Hugging Face Transformers.</li>
      </ul>
    </div>
    <div class="card panel">
      <h2>Licences</h2>
      <div class="notices">${esc(ui.notices === null ? 'Loading…' : ui.notices || 'No notices file was found.')}</div>
    </div>`);
  if (ui.notices === null) {
    api('GET', '/api/notices').then((data) => { ui.notices = data.text; if (ui.view === 'about') render(); })
      .catch(() => { ui.notices = ''; });
  }
}

// ---------------------------------------------------------------------------
// Rendering and events
// ---------------------------------------------------------------------------

function render() {
  const state = ui.server;
  if (!state) return;
  if (!ui.options) initOptions(state);
  renderNav(state);
  if (ui.view === 'home') renderHome(state);
  else if (ui.view === 'models') renderModels(state);
  else if (ui.view === 'settings') renderSettings(state);
  else if (ui.view === 'about') renderAbout(state);
}

document.addEventListener('click', (event) => {
  const on = (selector) => event.target.closest(selector);
  let target;

  if (ui.exportOpen && !on('.menu')) { ui.exportOpen = false; renderResult(); }

  if ((target = on('[data-link]'))) {
    event.preventDefault();
    attempt(api('POST', '/api/open-link', { url: target.dataset.link }));
  } else if ((target = on('[data-nav]'))) {
    show(target.dataset.nav);
    if (target.dataset.part) $(`#${target.dataset.part}`).scrollIntoView();
  } else if ((target = on('#mode button'))) {
    ui.options.mode = target.dataset.mode;
    render();
  } else if (on('#pick-files') || (on('#dropzone') && !on('button'))) {
    if (native()) attempt(api('POST', '/api/staged/pick'));
    else $('#file-input').click();
  } else if ((target = on('[data-unstage]'))) {
    attempt(api('DELETE', `/api/staged/${target.dataset.unstage}`));
  } else if (on('[data-unstage-all]')) {
    attempt(api('DELETE', '/api/staged'));
  } else if (on('#start')) {
    startJobs();
  } else if ((target = on('[data-cancel]'))) {
    attempt(api('POST', `/api/jobs/${target.dataset.cancel}/cancel`));
  } else if ((target = on('[data-retry]'))) {
    attempt(api('POST', `/api/jobs/${target.dataset.retry}/retry`));
  } else if ((target = on('[data-remove]'))) {
    attempt(api('DELETE', `/api/jobs/${target.dataset.remove}`));
  } else if (on('[data-clear]')) {
    confirmDialog('Clear the finished list?', 'This removes the finished transcripts from the app. Files you saved stay where they are.', 'Clear',
      () => attempt(api('POST', '/api/jobs/clear')));
  } else if (on('[data-export-all]')) {
    exportAllDialog();
  } else if ((target = on('[data-open]'))) {
    openResult(target.dataset.open);
  } else if ((target = on('[data-download]'))) {
    requestDownload(target.dataset.download);
  } else if ((target = on('[data-cancel-download]'))) {
    attempt(api('POST', `/api/models/${target.dataset.cancelDownload}/cancel`));
  } else if ((target = on('[data-remove-model]'))) {
    const model = modelById(target.dataset.removeModel);
    confirmDialog(`Remove ${model.name}?`, `This frees ${fmtBytes(model.size_bytes)}. You can download it again later.`, 'Remove',
      () => attempt(api('DELETE', `/api/models/${model.id}`)));
  } else if (on('[data-show-legacy]')) {
    ui.showLegacy = true;
    render();
  } else if (on('#export')) {
    ui.exportOpen = !ui.exportOpen;
    renderResult();
  } else if (on('[data-research-help]')) {
    ui.exportOpen = false;
    renderResult();
    researchHelp();
  } else if ((target = on('[data-export]'))) {
    exportResult(target.dataset.export);
  } else if (on('#copy')) {
    copyText();
  } else if ((target = on('[data-rename]'))) {
    renameSpeaker(target.dataset.rename);
  } else if (on('#play')) {
    const player = $('#player');
    if (player.paused) player.play().catch(() => toast('This recording cannot be played here.', { bad: true }));
    else player.pause();
  } else if ((target = on('.seg'))) {
    // Let people select text without starting playback.
    if (ui.result.job.has_audio && !String(window.getSelection())) {
      const segment = ui.result.result.segments[Number(target.dataset.seg)];
      const player = $('#player');
      player.currentTime = Math.max(0, segment.start - ui.result.result.offset);
      player.play().catch(() => {});
    }
  } else if (on('[data-choose-folder]')) {
    attempt(api('POST', '/api/choose-folder')).then((answer) => {
      if (answer && answer.folder) attempt(api('POST', '/api/settings', { auto_save_folder: answer.folder }));
    });
  } else if (on('[data-reset-folder]')) {
    attempt(api('POST', '/api/settings', { auto_save_folder: '' }));
  } else if (on('[data-save-token]')) {
    const token = $('#token-input').value.trim();
    if (token) {
      ui.tokenDraft = '';
      attempt(api('POST', '/api/settings', { huggingface_token: token })).then(() => toast('Token saved.'));
    }
  } else if (on('[data-clear-token]')) {
    attempt(api('POST', '/api/settings', { huggingface_token: '' }));
  } else if ((target = on('[data-nvidia]'))) {
    nvidiaAction(target.dataset.nvidia);
  } else if (on('[data-check-updates]')) {
    attempt(api('POST', '/api/updates/check'));
  } else if ((target = on('[data-reveal]'))) {
    attempt(api('POST', '/api/reveal', { path: target.dataset.reveal }));
  }
});

document.addEventListener('change', (event) => {
  const target = event.target;
  if (target.id === 'asr-model' || target.id === 'diar-model') {
    if (target.value === '__more') { show('models'); return; }
    ui.options[target.id === 'asr-model' ? 'asr' : 'diar'] = target.value;
    render();
  } else if (target.id === 'language') {
    ui.options.language = target.value;
  } else if (target.id === 'device') {
    ui.options.device = target.value;
    render();
  } else if (target.id === 'file-input') {
    uploadFiles(Array.from(target.files));
    target.value = '';
  } else if (target.id === 'speed') {
    $('#player').playbackRate = Number(target.value);
  } else if (target.dataset.setting) {
    const value = target.type === 'checkbox' ? target.checked : target.value;
    attempt(api('POST', '/api/settings', { [target.dataset.setting]: value }));
  }
});

document.addEventListener('input', (event) => {
  const target = event.target;
  if (target.id === 'search') {
    ui.search = target.value;
    setHTML($('#transcript'), transcriptHTML());
    showMatchCount();
    syncPlayer();
  } else if (target.id === 'seek') {
    $('#player').currentTime = Number(target.value);
  } else if (target.id === 'token-input') {
    ui.tokenDraft = target.value;
  }
});

document.addEventListener('keydown', (event) => {
  if (event.target.id === 'dropzone' && (event.key === 'Enter' || event.key === ' ')) {
    event.preventDefault();
    event.target.click();
  }
});

for (const type of ['timeupdate', 'play', 'pause', 'ended', 'seeked', 'loadedmetadata']) {
  $('#player').addEventListener(type, syncPlayer);
}

// Dragging files over the window. In the desktop window the app itself
// receives the dropped files' locations; in a browser they are sent as copies.
let dragDepth = 0;
const hasFiles = (event) => Array.from(event.dataTransfer?.types || []).includes('Files');
window.addEventListener('dragenter', (event) => {
  if (!hasFiles(event)) return;
  dragDepth += 1;
  $('#drag-veil').hidden = false;
});
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $('#drag-veil').hidden = true;
});
window.addEventListener('dragover', (event) => { if (hasFiles(event)) event.preventDefault(); });
// In the capture phase: the app window's own drop handler (speech_app/__main__.py)
// ends the event at the document, and the veil would stay.
window.addEventListener('drop', (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  $('#drag-veil').hidden = true;
  if (ui.view !== 'home') show('home');
  if (ui.server && !native()) uploadFiles(Array.from(event.dataTransfer.files));
}, true);

for (const element of $$('[data-icon]')) element.innerHTML = ICONS[element.dataset.icon] || '';

async function poll() {
  let revision = 0;
  let failures = 0;
  for (;;) {
    try {
      ui.server = await api('GET', `/api/state?since=${revision}`);
      revision = ui.server.rev;
      failures = 0;
      render();
    } catch (_) {
      failures += 1;
      await sleep(Math.min(5000, 400 * failures));
    }
  }
}

show('home');
poll();
