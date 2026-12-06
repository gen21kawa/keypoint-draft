import {setupVideoPicker} from './video.mjs';
import {fittedScale, formatLandmarks, parseLandmarks, pixelPoint, zoomCenter} from './geometry.mjs';
import {projectCostText, runCostText} from './costs.mjs';
import {readPromptFile} from './prompt.mjs';

const $ = id => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
const palette = ['#5b9bff', '#f5a524', '#34d399', '#a78bfa', '#f472b6', '#38bdf8', '#fb923c'];
const CHECK_THRESHOLD = 0.70;
const confidenceStops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
$('confidence-gradient').style.background = 'linear-gradient(to right, ' +
  confidenceStops.map(channels => `rgb(${channels.join(', ')})`).join(', ') + ')';
const views = ['setup', 'review', 'export'];
let state = {project: null, job: {}};
let providers = [];
let models = [];
let modelRequest = 0;
let requestedModels = false;
let customModelChosen = false;
let view = 'setup';
let frame = null;
let frameOptionIds = null;
let selected = null;
let dirty = false;
let formConfigId = null;
let formEdges = [];
let busy = false;
let zoom = 1;
let viewCenter = null;
let drag = null;
let panMode = false;
let labelMode = 'auto';
let frameFilter = 'all';
let shadowsLifted = false;
let expandedKpIndex = 0;
let kpTextMode = false;
let imageReady = false;
let pollTimer, noticeTimer;
const picker = $('folder-picker');
const nativeWait = $('native-picker-wait');
const batchDialog = $('batch-dialog');
let batchRequest = null;
let currentFolder = null;
let folderRequest = 0;
let nativeRequest = 0;
let pickerKind = 'folder';

async function request(path, body) {
  const file = body instanceof File;
  const options = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': file ? 'application/octet-stream' : 'application/json'},
    body: file ? body : JSON.stringify(body)
  };
  const response = await fetch(path, {...options, cache: 'no-store'});
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error || `Request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function showError(error) {
  $('error-text').textContent = error.message || String(error);
  $('error').hidden = false;
  $('error').scrollIntoView({block: 'nearest'});
}

function notice(text) {
  clearTimeout(noticeTimer);
  $('notice').textContent = text;
  $('notice').hidden = false;
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 2900);
}

async function act(operation) {
  if (busy) return;
  busy = true;
  document.documentElement.setAttribute('aria-busy', 'true');
  // Prevent a second gesture against an outdated frame while its save is in flight.
  document.querySelector('main').inert = true;
  document.querySelector('.topbar').inert = true;
  try {
    await operation();
  } catch (error) {
    showError(error);
    if (error.status === 409) {
      try { await refresh(); } catch (refreshError) { showError(refreshError); }
    }
  } finally {
    busy = false;
    document.querySelector('main').inert = false;
    document.querySelector('.topbar').inert = false;
    document.documentElement.removeAttribute('aria-busy');
    syncActions();
  }
}

const project = () => state.project;
const framePath = id => `/api/frame/${id}?project_id=${encodeURIComponent(project().id)}`;
const selection = name => document.querySelector(`input[name="${name}"]:checked`).value;
function itemList() {
  const frames = project()?.frames || [];
  if (frameFilter === 'check') return frames.filter(f => f.needs_attention);
  if (frameFilter === 'unreviewed') return frames.filter(f => !f.reviewed);
  return frames;
}
const frameLabel = f => Number.isInteger(f.source_frame_idx) ? `Frame ${f.source_frame_idx}` : f.name;
const countText = (n, noun = 'frame') => `${n} ${noun}${n === 1 ? '' : 's'}`;

function setView(next) {
  const entering = view !== next;
  view = next;
  for (const id of views) $(id).hidden = id !== view;
  for (const tab of document.querySelectorAll('.nav')) {
    const current = tab.dataset.view === view;
    tab.classList.toggle('active', current);
    if (current) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  }
  if (view === 'review') requestAnimationFrame(layoutStage);
  if (view === 'setup' && project() && (entering || !requestedModels)) void refreshModels();
  if (view === 'export') updateExport();
  window.scrollTo(0, 0);
}

async function go(next) {
  if (!project() && next !== 'setup') return;
  if (view === 'setup' && next !== view && dirty) await saveSettings();
  setView(next);
  if (next === 'review') await selectFrame(frame?.id);
}

async function applyState(newState, startedRun = false) {
  const previousJob = state.job;
  const job = newState.job;
  const completed = (previousJob.running || startedRun) && !job.running && job.mode != null;
  const changed = (project()?.id ?? null) !== (newState.project?.id ?? null);
  state = newState;
  if (changed) {
    frame = null;
    frameOptionIds = null;
    selected = null;
    dirty = false;
    resetCamera();
    frameFilter = 'all';
    $('attention').checked = false;
    $('api-key').value = '';
    $('export-result').hidden = true;
    if (project()) fillSettings();
  }
  $('setup').classList.toggle('has-project', !!project());
  $('settings').hidden = !project();
  $('left-settings').hidden = !project();
  $('setup-footer').hidden = !project();
  $('folder-summary').hidden = !project();
  if (project()) {
    $('image-dir').value = project().image_dir;
    const video = project().video_source?.path;
    const projBase = project().project_dir.split(/[\\/]/).pop();
    const summaryEl = $('folder-summary');
    summaryEl.replaceChildren();
    const strong = document.createElement('strong');
    strong.textContent = projBase;
    summaryEl.append(strong, document.createTextNode(video ? ` · Extracted from ${video}` : ' Saved next to the frame folder'));
    updateSetupFramesCard();
    const summary = `${countText(project().frames.length)} · ${project().counts.all} annotated · ${project().counts.reviewed} reviewed`;
    $('review-summary').textContent = video ? video.split(/[\\/]/).pop() + ' · ' + summary : summary;
    const totalFrames = project().frames.length;
    const fill = $('review-progress-fill');
    if (fill) fill.style.width = totalFrames ? `${Math.round((project().counts.reviewed / totalFrames) * 100)}%` : '0%';
  } else {
    setView('setup');
  }
  updateCosts();
  updateSetupReadiness();
  updateFrameOptions();
  renderFilmstrip();
  updateExport();
  syncActions();
  updateProgress();
  if (job.mode === 'all' && !changed && view === 'review' && (completed || job.done !== previousJob.done)) {
    // Several frames can finish between polls. Keep the current frame when it still matches the filter.
    await selectFrame(frame?.id);
  }
  if (completed && !changed) {
    if (job.mode === 'one' && view === 'review' && frame?.id === job.frame_id) await selectFrame(frame.id);
    if (job.error) showError(new Error(job.error));
    else if (job.mode === 'one') {
      const image = project().frames.find(f => f.id === job.frame_id);
      const lastRun = project().costs?.last_run;
      const details = lastRun?.frame_id === job.frame_id ? ' · ' + runCostText(lastRun) : '';
      notice(`Model run finished for ${image ? frameLabel(image) : 'the selected frame'}${details}.`);
    }
  }
}

function updateCosts() {
  const costs = project()?.costs;
  const lastRun = costs?.last_run;
  const pending = lastRun?.pending && state.job.running && state.job.frame_id === lastRun.frame_id;
  const total = costs ? projectCostText(costs, pending) : '';
  for (const summary of document.querySelectorAll('.project-cost')) {
    summary.hidden = !costs;
    summary.textContent = total;
    if (costs?.estimated_runs) {
      const note = document.createElement('small');
      note.textContent = 'Estimates use standard API rates. Free tiers, credits and discounts can change your bill.';
      summary.append(note);
    }
  }
  $('last-run-cost').hidden = !lastRun;
  if (lastRun) {
    const image = project().frames.find(item => item.id === lastRun.frame_id);
    $('run-cost-amount').textContent = pending ? 'Awaiting cost' : runCostText(lastRun);
    $('run-cost-source').textContent = [image && frameLabel(image), lastRun.model].filter(Boolean).join(' · ');
  }
}

function syncActions() {
  const running = !!state.job?.running;
  for (const tab of document.querySelectorAll('.nav')) tab.disabled = tab.dataset.view !== 'setup' && !project();
  for (const id of ['open-btn', 'open-video', 'browse-btn', 'demo', 'save-settings', 'start-annotation', 'change-model']) $(id).disabled = running;
  $('run-model').disabled = running || !imageReady || !frame;
  $('run-all').disabled = running || !project()?.frames.length;
  const hasSkeleton = !!project()?.config.edges?.length;
  $('show-skeleton').disabled = !hasSkeleton;
  $('skeleton-toggle').title = hasSkeleton ? 'Show connections between placed keypoints' : 'Import a skeleton in Setup to show connections';
  const index = itemList().findIndex(f => f.id === frame?.id);
  $('prev').disabled = index <= 0;
  $('next').disabled = index < 0 || index >= itemList().length - 1;
  $('accept').disabled = !imageReady || !frame?.annotated;
  const point = frame?.points[selected];
  const restore = removedPosition(selected);
  const pointAction = $('invisible');
  pointAction.textContent = restore ? 'Restore point' : hasXY(point) ? 'Remove point' : 'Mark invisible';
  pointAction.disabled = !imageReady || !point || (point.visibility === 'invisible' && !restore);
  if (restore) pointAction.removeAttribute('aria-keyshortcuts');
  else pointAction.setAttribute('aria-keyshortcuts', 'Delete Backspace');
  $('zoom-out').disabled = !frame || zoom <= 1;
  $('zoom-in').disabled = !frame || zoom >= 8;
  $('zoom-fit').disabled = !frame;
  $('pan').disabled = !frame || zoom <= 1;
}

function parseKeypointDraft(text) {
  const items = [];
  for (const raw of text.split('\n')) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    try {
      const [kp] = parseLandmarks(trimmed);
      if (kp) { items.push({name: kp.name, definition: kp.definition || ''}); continue; }
    } catch { /* Fall back to raw line split while user is typing. */ }
    const sep = trimmed.indexOf(':');
    if (sep > 0) items.push({name: trimmed.slice(0, sep).trim(), definition: trimmed.slice(sep + 1).trim()});
    else items.push({name: trimmed, definition: ''});
  }
  return items;
}

function updateSetupFramesCard() {
  const proj = project();
  if (!proj) return;
  const sourcePath = proj.video_source?.path || proj.image_dir || '';
  const baseName = sourcePath.split(/[\\/]/).filter(Boolean).pop() || 'Project frames';
  $('setup-folder-name').textContent = baseName;
  const countLabel = countText(proj.frames.length);
  $('setup-frame-meta').textContent = countLabel;
  const thumb = $('setup-thumb');
  const first = proj.frames[0];
  if (first) {
    const url = `/api/image/${first.id}?project_id=${encodeURIComponent(proj.id)}`;
    if (thumb.dataset.src !== url) {
      thumb.dataset.src = url;
      thumb.hidden = true;
      thumb.onload = () => {
        if (thumb.dataset.src !== url) return;
        thumb.hidden = false;
        if (thumb.naturalWidth && thumb.naturalHeight) {
          $('setup-frame-meta').textContent = `${countLabel} · ${thumb.naturalWidth} × ${thumb.naturalHeight} px`;
        }
      };
      thumb.onerror = () => { thumb.hidden = true; };
      thumb.src = url;
    } else if (thumb.complete && thumb.naturalWidth) {
      thumb.hidden = false;
      $('setup-frame-meta').textContent = `${countLabel} · ${thumb.naturalWidth} × ${thumb.naturalHeight} px`;
    }
  } else {
    thumb.hidden = true;
    thumb.removeAttribute('src');
    delete thumb.dataset.src;
  }
}

function updateSetupReadiness() {
  const proj = project();
  if (!proj) return;
  const frameCount = proj.frames.length;
  $('ready-frames-text').textContent = countText(frameCount);
  $('ready-frames').classList.toggle('is-warn', frameCount === 0);

  const provId = $('provider').value || proj.config.provider;
  const modelId = selectedModelId();
  const offline = provId === 'mock';
  $('model-connection-badge').hidden = !offline && !$('api-key').value.trim();
  $('model-connection-badge').classList.toggle('is-offline', offline);
  $('model-connection-text').textContent = offline ? 'Offline demo' : 'Key entered';
  $('ready-model-text').textContent = offline ? 'Offline demo' : (modelId ? 'Model selected' : 'Select model');
  $('ready-model').classList.toggle('is-warn', !offline && !modelId);

  const kps = parseKeypointDraft($('keypoints').value);
  $('setup-kp-count').textContent = String(kps.length);
  $('ready-kps-text').textContent = countText(kps.length, 'keypoint');
  $('ready-kps').classList.toggle('is-warn', kps.length === 0);
}

function renderKeypointAccordion() {
  const container = $('kp-accordion');
  if (!container) return;
  const items = parseKeypointDraft($('keypoints').value);
  if (expandedKpIndex >= items.length) expandedKpIndex = items.length ? 0 : -1;

  const chevronSvg = '<svg class="kp-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.2 6.2L8 10l3.8-3.8"/></svg>';

  const syncFromItems = () => {
    $('keypoints').value = formatLandmarks(items.filter(item => item.name.trim()));
    dirty = true;
    updateSetupReadiness();
  };

  container.replaceChildren(...items.map((item, i) => {
    const open = i === expandedKpIndex;
    const row = document.createElement('div');
    row.className = 'kp-item' + (open ? ' is-open' : '');

    if (!open) {
      const summary = document.createElement('button');
      summary.type = 'button';
      summary.className = 'kp-summary-btn';
      summary.setAttribute('aria-expanded', 'false');
      const num = document.createElement('span');
      num.className = 'kp-row-num';
      num.textContent = String(i + 1);
      const nameEl = document.createElement('span');
      nameEl.className = 'kp-row-name';
      nameEl.textContent = item.name || 'unnamed';
      const preview = document.createElement('span');
      preview.className = 'kp-row-preview' + (item.definition ? '' : ' is-empty');
      preview.textContent = item.definition || 'No definition';
      summary.append(num, nameEl, preview);
      summary.insertAdjacentHTML('beforeend', chevronSvg);
      summary.addEventListener('click', () => {
        expandedKpIndex = i;
        renderKeypointAccordion();
      });
      row.append(summary);
    } else {
      const head = document.createElement('div');
      head.className = 'kp-open-head';
      const num = document.createElement('span');
      num.className = 'kp-row-num';
      num.textContent = String(i + 1);
      const nameInput = document.createElement('input');
      nameInput.type = 'text';
      nameInput.className = 'kp-editor-name';
      nameInput.value = item.name;
      nameInput.spellcheck = false;
      nameInput.placeholder = 'landmark_name';
      nameInput.setAttribute('aria-label', `Keypoint ${i + 1} name`);
      nameInput.addEventListener('input', () => {
        item.name = nameInput.value;
        syncFromItems();
      });
      const collapseBtn = document.createElement('button');
      collapseBtn.type = 'button';
      collapseBtn.className = 'icon-button kp-collapse-btn';
      collapseBtn.setAttribute('aria-expanded', 'true');
      collapseBtn.setAttribute('aria-label', `Collapse ${item.name || 'keypoint'}`);
      collapseBtn.insertAdjacentHTML('beforeend', chevronSvg);
      collapseBtn.addEventListener('click', () => {
        expandedKpIndex = -1;
        renderKeypointAccordion();
      });
      head.append(num, nameInput, collapseBtn);

      const editor = document.createElement('div');
      editor.className = 'kp-editor';
      const defInput = document.createElement('textarea');
      defInput.className = 'kp-editor-def';
      defInput.rows = 3;
      defInput.value = item.definition;
      defInput.placeholder = 'Optional anatomical definition sent to the model…';
      defInput.setAttribute('aria-label', `Keypoint ${i + 1} definition`);
      defInput.addEventListener('input', () => {
        item.definition = defInput.value.replace(/\r?\n/g, ' ');
        syncFromItems();
      });

      const actions = document.createElement('div');
      actions.className = 'kp-editor-actions';
      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'secondary kp-remove-btn';
      removeBtn.textContent = 'Remove keypoint';
      removeBtn.disabled = items.length <= 1;
      removeBtn.addEventListener('click', () => {
        items.splice(i, 1);
        expandedKpIndex = Math.min(i, items.length - 1);
        syncFromItems();
        renderKeypointAccordion();
      });
      actions.append(removeBtn);
      editor.append(defInput, actions);
      row.append(head, editor);
    }
    return row;
  }));
  updateSetupReadiness();
}

function fillSettings() {
  const config = project().config;
  formConfigId = project().config_id;
  $('target').value = config.target || '';
  $('prompt').value = config.prompt || '';
  $('estimate-occluded').checked = config.estimate_occluded === true;
  $('report-confidence').checked = config.report_confidence === true;
  $('keypoints').value = formatLandmarks(config.keypoints);
  expandedKpIndex = 0;
  formEdges = config.edges || [];
  $('provider').replaceChildren(...providers.map(p => new Option(p.name, p.id)));
  if (project().demo) $('provider').append(new Option('Offline demo', 'mock'));
  $('provider').value = config.provider;
  configureModel(config.model, config.effort);
  renderKeypointAccordion();
}

async function importSkeleton(file) {
  const skeleton = await request('/api/skeleton?name=' + encodeURIComponent(file.name), file);
  const definitions = new Map();
  for (const line of $('keypoints').value.split('\n')) {
    // Import also works when the researcher has an unfinished line in the editor.
    try {
      const [keypoint] = parseLandmarks(line);
      if (keypoint) definitions.set(keypoint.name, keypoint.definition);
    } catch { /* Only complete entries have a definition we can carry over. */ }
  }
  const keypoints = skeleton.keypoints.map(k => ({name: k.name, definition: definitions.get(k.name) || k.definition}));
  $('keypoints').value = formatLandmarks(keypoints);
  formEdges = skeleton.edges;
  dirty = true;
  $('error').hidden = true;
  expandedKpIndex = 0;
  renderKeypointAccordion();
  notice(`Imported ${countText(keypoints.length, 'keypoint')} from ${file.name}.`);
}

function provider() {
  return providers.find(p => p.id === $('provider').value) ||
    {id: 'mock', models: [{id: 'demo', efforts: []}], efforts: [], env: ''};
}

function configureModel(value, effort) {
  const p = provider();
  modelRequest++;
  requestedModels = false;
  models = p.models;
  customModelChosen = false;
  $('catalog-status').textContent = '';
  $('refresh-models').hidden = p.id === 'mock';
  const id = value || p.default_model || models[0]?.id || '';
  $('custom-model').value = '';
  renderModelOptions(id);
  $('model').disabled = p.id === 'mock';
  $('api-key').disabled = p.id === 'mock';
  $('key-help').textContent = p.env ?
    `Use a session key or set ${p.env} before launching. After entering a key, choose Refresh models.` : 'The demo runs without a key.';
  updateEfforts(effort, true);
}

function renderModelOptions(id) {
  const menu = $('model');
  menu.replaceChildren(...models.map(m => {
    const date = Number.isFinite(m.released) ? new Date(m.released * 1000).toISOString().slice(0, 10) : '';
    return new Option(date ? `${m.id} · ${date}` : m.id, m.id);
  }));
  if (provider().id !== 'mock') menu.add(new Option('Custom model…', '__custom__'));
  if (customModelChosen || !models.some(m => m.id === id)) {
    menu.value = '__custom__';
    if (!customModelChosen) $('custom-model').value = id;
  } else {
    menu.value = id;
  }
  showCustomModel();
}

async function refreshModels(force = false) {
  const p = provider();
  if (p.id === 'mock') return;
  const ticket = ++modelRequest;
  const projectId = project().id;
  requestedModels = true;
  $('catalog-status').textContent = 'Loading available models…';
  const body = {provider: p.id, force};
  if (force && $('api-key').value.trim()) body.api_key = $('api-key').value.trim();
  try {
    const result = await request('/api/models', body);
    if (ticket !== modelRequest || project()?.id !== projectId) return;
    const id = selectedModelId();
    const effort = $('effort').value;
    models = result.models;
    renderModelOptions(id);
    updateEfforts(effort, true);
    const ordering = models.every(m => m.released == null) ? 'Release dates unavailable.' :
      models.some(m => m.released == null) ? 'Newest first, then undated models.' : 'Newest first.';
    $('catalog-status').textContent = result.message || (result.source === 'fallback'
      ? 'Showing bundled models.' : `${countText(models.length, 'model')}. ${ordering}`);
  } catch {
    if (ticket === modelRequest && project()?.id === projectId) {
      $('catalog-status').textContent = 'Could not refresh the list. Try again or enter a custom model.';
    }
  }
}

function showCustomModel() {
  const custom = $('model').value === '__custom__';
  $('custom-model-field').hidden = !custom;
  $('custom-model').disabled = !custom;
  $('custom-model').required = custom;
}

function selectedModelId() {
  return $('model').value === '__custom__' ? $('custom-model').value.trim() : $('model').value;
}

function updateEfforts(current, keepSelection = false) {
  const p = provider();
  const id = selectedModelId();
  const levels = models.find(m => m.id === id)?.efforts ?? p.models.find(m => m.id === id)?.efforts ?? p.efforts;
  const menu = $('effort');
  menu.replaceChildren(new Option('Provider default', ''), ...levels.map(e => new Option(e, e)));
  if (keepSelection && current && !levels.includes(current)) menu.add(new Option(`${current} (current setting)`, current));
  menu.value = current || '';
  if (menu.selectedIndex === -1) menu.value = '';
  menu.disabled = menu.length === 1;
}

async function saveSettings() {
  if (!$('settings').reportValidity()) throw new Error('Complete the highlighted annotation settings.');
  const keypoints = parseLandmarks($('keypoints').value);
  if (!keypoints.length) throw new Error('Enter at least one keypoint.');
  const names = new Set(keypoints.map(k => k.name));
  const edges = formEdges.filter(([a, b]) => names.has(a) && names.has(b));
  const config = {target: $('target').value.trim(), prompt: $('prompt').value.trim(), keypoints, edges,
    provider: $('provider').value, model: selectedModelId(), effort: $('effort').value || null,
    estimate_occluded: $('estimate-occluded').checked, report_confidence: $('report-confidence').checked};
  const body = {project_id: project().id, config_id: formConfigId, config};
  if ($('api-key').value.trim()) body.api_key = $('api-key').value.trim();
  await applyState(await request('/api/settings', body));
  formConfigId = project().config_id;
  formEdges = project().config.edges || [];
  $('api-key').value = '';
  updateSetupReadiness();
  dirty = false;
}

async function openProject(demo, path = $('image-dir').value.trim(), previousProjectId = project()?.id ?? null) {
  const data = await request(demo ? '/api/demo' : '/api/open', demo ? {} : {
    image_dir: path, previous_project_id: previousProjectId
  });
  if (picker.open) picker.close();
  await showOpenedProject(data, demo);
}

async function showOpenedProject(data, demo = false) {
  await applyState(data);
  fillSettings();
  dirty = false;
  $('api-key').value = '';
  $('error').hidden = true;
  if (demo || project().counts.all > 0) await go('review');
  else {
    setView('setup');
    requestAnimationFrame(() => $('target').focus());
  }
}

function folderMessage(message, problem = false) {
  $('folder-status').textContent = message;
  $('folder-status').classList.toggle('problem', problem);
}

async function listFolders(path, focusList = false) {
  const ticket = ++folderRequest;
  currentFolder = null;
  $('choose-folder').disabled = true;
  $('folder-up').disabled = true;
  $('folder-list').replaceChildren();
  $('folder-path').value = path || '';
  folderMessage('Loading folders…');
  try {
    const query = new URLSearchParams();
    if (path) query.set('path', path);
    if (pickerKind === 'video') query.set('kind', 'video');
    const result = await request('/api/folders' + (query.size ? '?' + query : ''));
    if (!picker.open || ticket !== folderRequest) return;
    currentFolder = result;
    $('folder-path').value = result.path;
    $('folder-up').disabled = !result.parent;
    $('choose-folder').disabled = pickerKind === 'video';
    const locations = $('folder-location');
    locations.length = 1;
    for (const location of result.locations) locations.add(new Option(location.name, location.path));
    locations.selectedIndex = 0;
    const rows = document.createDocumentFragment();
    for (const folder of result.folders) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = folder.name;
      button.setAttribute('aria-label', folder.name);
      button.onclick = () => listFolders(folder.path, true);
      rows.append(button);
    }
    const videos = result.videos || [];
    for (const video of videos) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'video-entry';
      button.textContent = video.name;
      button.setAttribute('aria-label', video.name);
      button.onclick = () => { picker.close(); void videoPicker.inspect(video.path); };
      rows.append(button);
    }
    $('folder-list').replaceChildren(rows);
    folderMessage(result.folders.length || videos.length ? '' :
      pickerKind === 'video' ? 'No videos or subfolders here.' : 'No subfolders here.');
    if (focusList) ($('folder-list').firstElementChild || $('choose-folder')).focus();
  } catch (error) {
    if (picker.open && ticket === folderRequest) folderMessage(error.message, true);
  }
}

function browseFolders() {
  if (busy || state.job.running) return;
  if (nativeWait.open) nativeWait.close();
  const video = pickerKind === 'video';
  $('folder-title').textContent = video ? 'Choose a video file' : 'Choose an image folder';
  $('choose-folder').hidden = video;
  $('folder-list').setAttribute('aria-label', video ? 'Videos and subfolders' : 'Subfolders');
  picker.showModal();
  const path = $('video-path').value;
  const parent = path.slice(0, Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\')) + 1);
  void listFolders(video ? parent : $('image-dir').value.trim());
}

async function chooseSystemPath(kind) {
  if (busy || state.job.running || nativeWait.open || picker.open) return;
  pickerKind = kind;
  const video = kind === 'video';
  const ticket = ++nativeRequest;
  const previousProjectId = project()?.id ?? null;
  $('native-picker-title').textContent = video ? 'Choose a video on your computer' : 'Choose a folder on your computer';
  $('native-picker-status').textContent = video ? 'Waiting for the system file picker…' : 'Waiting for the system folder picker…';
  nativeWait.showModal();
  try {
    const result = await request(video ? '/api/videos/choose' : '/api/folders/choose',
      {initial: $(video ? 'video-path' : 'image-dir').value.trim() || null});
    // The researcher may already have dismissed the wait or switched to the in-app browser.
    if (ticket !== nativeRequest || !nativeWait.open) return;
    nativeWait.close();
    if (result.status === 'unavailable') browseFolders();
    if (result.status === 'selected') {
      if (video) await videoPicker.inspect(result.path);
      else await act(() => openProject(false, result.path, previousProjectId));
    }
  } catch (error) {
    if (ticket === nativeRequest && nativeWait.open) {
      nativeWait.close();
      showError(error);
    }
  }
}

async function chooseFolder() {
  if (!currentFolder) return;
  const path = currentFolder.path;
  $('folder-controls').inert = true;
  $('cancel-folder').disabled = true;
  $('choose-folder').disabled = true;
  folderMessage('Opening folder…');
  try {
    await openProject(false, path);
  } catch (error) {
    folderMessage(error.message, true);
  } finally {
    $('folder-controls').inert = false;
    $('cancel-folder').disabled = false;
    $('choose-folder').disabled = false;
  }
}

async function startAnnotation() {
  await saveSettings();
  await go('review');
}

async function runModel() {
  if (view !== 'review' || !frame || !imageReady || state.job.running) return;
  const body = {project_id: project().id, config_id: project().config_id, frame_id: frame.id, revision: frame.revision};
  $('error').hidden = true;
  await applyState(await request('/api/run', body), true);
}

async function previewBatch() {
  if (view !== 'review' || state.job.running) return;
  const {id, config_id, config, video_source} = project();
  const preview = await request('/api/run-all/preview', {project_id: id, config_id});
  const scope = video_source ? countText(preview.total, 'selected video frame') : countText(preview.total, 'image') + ' in this folder';
  $('batch-summary').textContent = `${scope} · ${preview.pending} to process · ${preview.current} already up to date`;
  const provider = providers.find(p => p.id === config.provider)?.name || 'Offline demo';
  $('batch-model').textContent = [provider, config.model, config.effort].filter(Boolean).join(' · ');
  $('batch-cost').textContent = !preview.pending ? 'All frames already have predictions for these settings.' :
    config.provider === 'mock' ? 'The offline demo runs locally for $0.' :
    `Up to ${countText(preview.pending, 'API request')} may be sent to ${provider}. Provider charges apply. Saved predictions are reused when available.`;
  $('batch-edits').hidden = !preview.pending;
  $('cancel-batch').textContent = preview.pending ? 'Cancel' : 'Close';
  $('confirm-batch').hidden = !preview.pending;
  $('confirm-batch').disabled = !preview.pending;
  $('confirm-batch').textContent = 'Run ' + countText(preview.pending);
  batchRequest = preview.pending ? {project_id: id, config_id, token: preview.token} : null;
  batchDialog.showModal();
}

async function startBatch() {
  if (!batchDialog.open || !batchRequest) return;
  const body = batchRequest;
  batchDialog.close();
  $('error').hidden = true;
  await applyState(await request('/api/run-all', body), true);
}

function updateProgress() {
  clearTimeout(pollTimer);
  const job = state.job || {};
  const batch = job.mode === 'all';
  $('progress').hidden = !job.running && !batch;
  $('progress').querySelector('.spinner').hidden = !job.running;
  $('stop-batch').hidden = !(job.running && batch);
  $('stop-batch').disabled = !!job.stopping;
  const image = project()?.frames.find(f => f.id === job.frame_id);
  if (batch) {
    let status;
    if (job.running) {
      status = job.stopping ? 'Stopping after the current frame' : image ? `Processing ${frameLabel(image)}` : 'Starting batch';
    } else {
      status = job.error ? `Batch interrupted${image ? ' on ' + frameLabel(image) : ''}` :
        job.stopped ? 'Batch stopped' : 'Batch finished';
    }
    const retry = !job.running && (job.stopped || job.error) ? ' · Choose Run all to resume.' : '';
    $('progress-text').textContent = `${status} · ${job.done} of ${countText(job.total)} complete${retry}`;
  } else if (job.running) {
    $('progress-text').textContent = `Running model on ${image ? frameLabel(image) : 'the selected frame'}…`;
  }
  if (job.running) pollTimer = setTimeout(poll, 550);
}

async function poll() {
  if (busy || drag) { pollTimer = setTimeout(poll, 450); return; }
  await act(async () => { await applyState(await request('/api/state')); });
  if (state.job?.running) {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, 650);
  }
}

async function refresh() {
  await applyState(await request('/api/state'));
  if (view === 'review') await selectFrame(frame?.id);
}

function updateFrameOptions() {
  const visible = itemList();
  const menu = $('frames');
  if (visible.length !== frameOptionIds?.length || visible.some((f, i) => f.id !== frameOptionIds[i])) {
    const options = document.createDocumentFragment();
    for (const f of visible) options.append(new Option(frameLabel(f), String(f.id)));
    menu.replaceChildren(options);
    frameOptionIds = visible.map(f => f.id);
  }
  const index = visible.findIndex(f => f.id === frame?.id);
  if (index >= 0 && menu.selectedIndex !== index) menu.selectedIndex = index;
  menu.disabled = !visible.length;
  $('frame-count').textContent = visible.length ? `${Math.max(index + 1, 1)} / ${visible.length}` : '0 / 0';
}

async function selectFrame(id) {
  const visible = itemList();
  const next = visible.find(f => f.id === id) || visible[0];
  const changed = next?.id !== frame?.id;
  frame = next ? await request(framePath(next.id)) : null;
  if (changed) {
    selected = null;
    resetCamera();
  }
  renderFrame();
}

function renderFrame() {
  $('stage').hidden = !frame;
  $('stage').style.display = frame ? 'block' : 'none';
  $('no-frame').hidden = !!frame;
  $('no-frame').textContent = "No frames match this filter.";
  $('dimensions').textContent = frame ? `${frame.width} × ${frame.height} px` : '';
  $('save-status').textContent = frame?.reviewed ? 'Reviewed' : '';
  const config = project().config;
  $('confidence-legend').hidden = !config.report_confidence;
  $('confidence-title').textContent = config.provider === 'mock' ? 'Simulated confidence' : 'Model confidence';
  const providerName = providers.find(p => p.id === config.provider)?.name || 'Offline demo';
  $('active-model').textContent = [providerName, config.model, config.effort].filter(Boolean).join(' · ');
  const source = frame?.model_current ? 'Reuses the saved prediction for this frame.' :
    config.provider === 'mock' ? 'Runs on this frame offline.' : `Only this image may be sent to ${providerName}.`;
  $('model-hint').textContent = frame ? source + (frame.annotated ? ' Predicted positions replace existing points.' : '') : '';
  const points = frame?.points || {};
  if (!selected || !Object.hasOwn(points, selected)) selected = orderedNames()[0] || null;
  if (frame) {
    $('viewport').style.setProperty('--frame-aspect', `${frame.width} / ${frame.height}`);
    $('stage').setAttribute('viewBox', `-0.5 -0.5 ${frame.width} ${frame.height}`);
    $('stage').setAttribute('aria-label', 'Editable landmarks on ' + frameLabel(frame));
    if ($('frame-image').getAttribute('href') !== frame.image_url) loadImage(frame);
    else $('no-frame').hidden = imageReady;
  } else {
    imageReady = false;
    $('frame-image').removeAttribute('href');
    $('stage').classList.remove('loading');
  }
  updateFrameOptions();
  renderFilmstrip();
  renderList();
  layoutStage();
  syncActions();
}

function loadImage(current) {
  imageReady = false;
  const image = svgEl('image', {id: 'frame-image', x: -0.5, y: -0.5,
    width: current.width, height: current.height, preserveAspectRatio: 'none'});
  $('frame-image').replaceWith(image);
  $('stage').classList.add('loading');
  $('no-frame').textContent = 'Loading image…';
  $('no-frame').hidden = false;
  image.addEventListener('load', () => {
    if (image !== $('frame-image') || frame?.image_url !== current.image_url) return;
    imageReady = true;
    $('stage').classList.remove('loading');
    $('no-frame').hidden = true;
    renderList(); layoutStage(); syncActions();
  }, {once: true});
  image.addEventListener('error', () => {
    if (image !== $('frame-image') || frame?.image_url !== current.image_url) return;
    $('no-frame').textContent = 'Could not load this image. Reopen the folder to refresh its files.';
    $('no-frame').hidden = false;
    syncActions();
  }, {once: true});
  image.setAttribute('href', current.image_url);
}

function hasXY(point) {
  return point?.valid && Number.isFinite(point.x) && Number.isFinite(point.y);
}

function currentPoint(name) {
  return drag?.name === name && drag.point ? drag.point : frame.points[name];
}

function modelConfidence(point) {
  const score = point?.confidence;
  return point?.valid && Number.isFinite(score) && score >= 0 && score <= 1 ? score : null;
}

function pointColor(point, index) {
  if (!project().config.report_confidence) return palette[index % palette.length];
  const score = modelConfidence(point);
  if (score === null) return 'var(--unscored)';
  const step = score * (confidenceStops.length - 1);
  const lower = Math.min(Math.floor(step), confidenceStops.length - 2);
  const a = confidenceStops[lower], b = confidenceStops[lower + 1];
  const rgb = a.map((value, channel) => Math.round(value + (b[channel] - value) * (step - lower)));
  return `rgb(${rgb.join(', ')})`;
}

function orderedNames() {
  const points = frame?.points || {};
  return (project()?.config.keypoints || []).map(k => k.name).filter(name => Object.hasOwn(points, name));
}

function isLowConfidence(point) {
  if (!project()?.config.report_confidence) return false;
  const score = modelConfidence(point);
  return score !== null && score < CHECK_THRESHOLD;
}

function pointNeedsCheck(point) {
  if (!frame || !point) return false;
  if (isLowConfidence(point)) return true;
  if (!point.valid) return true;
  return frame.annotated && !hasXY(point) && point.visibility !== 'invisible';
}

function keypointPrefix(name) {
  const idx = name.indexOf('_');
  return idx > 0 ? name.slice(0, idx) : '';
}

function renderFilmstrip() {
  const strip = $('filmstrip');
  if (!strip) return;
  const frames = project()?.frames || [];
  const unreviewedCount = frames.filter(f => !f.reviewed).length;
  const checkCount = frames.filter(f => f.needs_attention).length;
  $('filter-all-count').textContent = frames.length;
  $('filter-unreviewed-count').textContent = unreviewedCount;
  $('filter-check-count').textContent = checkCount;

  $('filter-all').classList.toggle('active', frameFilter === 'all');
  $('filter-all').setAttribute('aria-pressed', String(frameFilter === 'all'));
  $('filter-unreviewed').classList.toggle('active', frameFilter === 'unreviewed');
  $('filter-unreviewed').setAttribute('aria-pressed', String(frameFilter === 'unreviewed'));

  const nodes = itemList().map(item => {
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'frame-tile' +
      (item.needs_attention ? ' is-check' : item.reviewed ? ' is-reviewed' : '') +
      (item.id === frame?.id ? ' is-current' : '');
    const stateLabel = item.needs_attention ? 'missing or invalid points' : item.reviewed ? 'reviewed' : 'to review';
    tile.title = `${frameLabel(item)} · ${stateLabel}`;
    tile.setAttribute('aria-label', `${frameLabel(item)}, ${stateLabel}`);
    if (item.id === frame?.id) tile.setAttribute('aria-current', 'true');
    tile.addEventListener('click', () => {
      if (busy || drag) return;
      void act(() => selectFrame(item.id));
    });
    return tile;
  });
  strip.replaceChildren(...nodes);
  strip.querySelector('.is-current')?.scrollIntoView({block: 'nearest', inline: 'nearest'});
}

function renderLoupe() {
  const name = selected;
  const point = frame && name ? currentPoint(name) : null;
  $('loupe-name').textContent = name || '—';
  const loupeSvg = $('loupe-svg');
  const loupeImage = $('loupe-image');
  const empty = $('loupe-empty');
  if (frame && imageReady && hasXY(point)) {
    if (loupeImage.getAttribute('href') !== frame.image_url) {
      loupeImage.setAttribute('href', frame.image_url);
      loupeImage.setAttribute('width', frame.width);
      loupeImage.setAttribute('height', frame.height);
    }
    const span = Math.max(20, Math.min(96, Math.min(frame.width, frame.height) / 3));
    loupeSvg.setAttribute('viewBox', `${point.x - span / 2} ${point.y - span / 2} ${span} ${span}`);
    empty.hidden = true;
    $('loupe-coords').textContent = `x ${Math.round(point.x)} · y ${Math.round(point.y)} px`;
  } else {
    empty.hidden = false;
    $('loupe-coords').textContent = !frame ? 'No frame' : !point ? 'No landmark' :
      point.visibility === 'invisible' ? 'Marked invisible' : 'Not placed';
  }
  const conf = $('loupe-conf');
  if (frame && point && project()?.config.report_confidence && hasXY(point)) {
    const score = modelConfidence(point);
    const low = score !== null && score < CHECK_THRESHOLD;
    conf.hidden = false;
    conf.classList.toggle('is-low', low);
    conf.textContent = score === null ? 'Manual placement · No score' :
      low ? `Confidence ${score.toFixed(2)}, below ${CHECK_THRESHOLD.toFixed(2)}` : `Confidence ${score.toFixed(2)}`;
  } else {
    conf.hidden = true;
  }
}

function renderList() {
  const names = imageReady ? orderedNames() : [];
  const reportConf = !!project()?.config.report_confidence;
  const placedCount = names.filter(n => hasXY(frame.points[n])).length;
  $('point-count').textContent = `${placedCount} of ${names.length} placed`;
  $('threshold-label').hidden = !reportConf;
  const maxShortcut = Math.min(names.length, 9);
  $('shortcut-range').textContent = maxShortcut > 1 ? `1 to ${maxShortcut} select a point` : 'Click canvas to place';

  const checkNames = names.filter(n => pointNeedsCheck(currentPoint(n)));
  const checkBadge = $('check-badge');
  checkBadge.hidden = !checkNames.length;
  if (checkNames.length) {
    $('check-badge-text').textContent = `${checkNames.length} ${checkNames.length === 1 ? 'point' : 'points'} to check`;
  }

  const prefixCounts = new Map();
  for (const n of names) {
    const p = keypointPrefix(n);
    if (p) prefixCounts.set(p, (prefixCounts.get(p) || 0) + 1);
  }
  const useGroups = [...prefixCounts.values()].some(c => c >= 2);
  let lastGroup = null;
  const listNodes = [];

  names.forEach((name, i) => {
    if (useGroups) {
      const p = keypointPrefix(name);
      const group = (p && prefixCounts.get(p) >= 2) ? p : (p || name);
      if (group !== lastGroup) {
        lastGroup = group;
        const heading = document.createElement('div');
        heading.className = 'point-group-label';
        heading.textContent = group.toUpperCase();
        listNodes.push(heading);
      }
    }
    const point = currentPoint(name);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'point-row' + (name === selected ? ' active' : '');
    button.dataset.name = name;
    button.setAttribute('aria-pressed', String(name === selected));
    button.addEventListener('click', () => {
      if (busy || drag) return;
      selected = name;
      renderList(); drawMarkers(); syncActions();
      $('point-list').querySelector(`button[data-name="${CSS.escape(name)}"]`)?.focus({preventScroll: true});
    });

    const idx = document.createElement('span');
    idx.className = 'kp-index';
    idx.textContent = String(i + 1);
    const dot = document.createElement('i');
    dot.className = 'swatch';
    dot.style.background = pointColor(point, i);
    const title = document.createElement('span');
    title.className = 'kp-name';
    title.textContent = name;

    const right = document.createElement('span');
    right.className = 'point-row-right';
    const stateWord = !frame.annotated ? 'Pending' : !point.valid ? 'Invalid' : hasXY(point) ? (point.visibility === 'occluded' ? 'Estimated' : 'Placed') :
      point.visibility === 'unknown' ? 'Missing' : point.visibility;

    if (reportConf) {
      const score = modelConfidence(point);
      const low = score !== null && score < CHECK_THRESHOLD;
      const detail = score === null ? 'No score' : `Confidence ${score}`;
      button.setAttribute('aria-label', `${name}, ${stateWord}, ${detail}`);
      if (low) {
        const checkTag = document.createElement('span');
        checkTag.className = 'kp-check-tag';
        checkTag.textContent = 'Check';
        right.append(checkTag);
      }
      if (score !== null) {
        const track = document.createElement('span');
        track.className = 'conf-bar-track';
        const fill = document.createElement('i');
        fill.className = 'conf-bar-fill' + (low ? ' is-low' : '');
        fill.style.width = `${Math.max(4, Math.round(score * 100))}%`;
        track.append(fill);
        right.append(track);
      }
      const status = document.createElement('small');
      status.className = 'point-state is-conf';
      const word = document.createElement('span');
      word.className = 'point-state-word';
      word.textContent = stateWord;
      const value = document.createElement('span');
      value.className = 'confidence-value' + (low ? ' is-low' : '');
      value.textContent = score === null ? 'No score' : score.toFixed(2);
      value.title = detail;
      status.append(word, value);
      right.append(status);
    } else {
      const status = document.createElement('small');
      status.className = 'point-state';
      status.textContent = stateWord;
      right.append(status);
    }

    button.append(idx, dot, title, right);
    listNodes.push(button);
  });

  $('point-list').replaceChildren(...listNodes);
  renderLoupe();
}

function imageCenter() {
  return {x: (frame.width - 1) / 2, y: (frame.height - 1) / 2};
}

function stageScale() {
  const viewport = $('viewport');
  return fittedScale(frame.width, frame.height, viewport.clientWidth, viewport.clientHeight, zoom);
}

function positionStage(scale) {
  const center = viewCenter || imageCenter();
  const stage = $('stage'), viewport = $('viewport');
  // The first pixel center lies half an image pixel in from the SVG edge.
  stage.style.left = (viewport.clientWidth / 2 - (center.x + 0.5) * scale) + 'px';
  stage.style.top = (viewport.clientHeight / 2 - (center.y + 0.5) * scale) + 'px';
}

function layoutStage() {
  if (!frame || view !== 'review') return;
  const scale = stageScale();
  const stage = $('stage');
  stage.style.width = frame.width * scale + 'px';
  stage.style.height = frame.height * scale + 'px';
  positionStage(scale);
  $('zoom-fit').textContent = zoom === 1 ? 'Fit' : Math.round(zoom * 100) + '%';
  drawMarkers();
}

function svgEl(type, attrs) {
  const el = document.createElementNS(ns, type);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function drawMarkers() {
  const markers = $('markers');
  const connections = $('skeleton-edges');
  markers.replaceChildren();
  connections.replaceChildren();
  if (!frame) return;
  const scale = $('stage').getBoundingClientRect().width / frame.width;
  if (!scale) return;
  const edges = $('show-skeleton').checked ? (project().config.edges || []) : [];
  for (const [source, target] of edges) {
    const a = currentPoint(source), b = currentPoint(target);
    if (hasXY(a) && hasXY(b)) connections.append(svgEl('line', {x1: a.x, y1: a.y, x2: b.x, y2: b.y}));
  }
  const reportConf = !!project().config.report_confidence;
  orderedNames().forEach((name, i) => {
    const point = currentPoint(name);
    if (!hasXY(point)) return;
    const score = reportConf ? modelConfidence(point) : null;
    const low = reportConf && score !== null && score < CHECK_THRESHOLD;
    const isSel = name === selected;
    const g = svgEl('g', {'data-name': name, transform: `translate(${point.x} ${point.y}) scale(${1 / scale})`});
    if (reportConf) {
      const tooltip = svgEl('title', {});
      tooltip.textContent = name + ' · ' + (score === null ? 'No score' : `Confidence ${score}`);
      g.append(tooltip);
    }
    g.append(svgEl('circle', {r: 12, fill: 'transparent'}));
    if (isSel) {
      g.append(svgEl('circle', {r: 8.5, fill: 'rgba(59, 130, 246, 0.16)', stroke: '#5b9bff', 'stroke-width': 1.5}));
    } else if (low) {
      g.append(svgEl('polygon', {
        points: '0,-7.2 7.2,0 0,7.2 -7.2,0',
        fill: 'rgba(245, 165, 36, 0.14)', stroke: '#f5a524', 'stroke-width': 1.35
      }));
    } else {
      g.append(svgEl('circle', {r: 5.5, fill: 'none', stroke: 'rgba(241, 245, 249, 0.82)', 'stroke-width': 1.15}));
    }
    g.append(svgEl('circle', {
      class: 'marker-dot', r: isSel || low ? 3.2 : 2.8,
      fill: pointColor(point, i), stroke: '#060709', 'stroke-width': 1
    }));
    const showLabel = labelMode === 'all' || (labelMode === 'auto' && (isSel || low));
    if (showLabel) {
      const scoreText = reportConf && score !== null ? score.toFixed(2) : '';
      const fullLen = name.length + (scoreText ? scoreText.length + 1 : 0);
      const pillW = Math.max(28, fullLen * 6.4 + 14);
      const pillH = 19;
      const left = (frame.width - point.x) * scale < pillW + 16 && point.x * scale > pillW + 12;
      const pillX = left ? -12 - pillW : 12;
      const pillY = point.y * scale < 26 ? 7 : -10;
      g.append(svgEl('rect', {
        x: pillX, y: pillY, width: pillW, height: pillH, rx: 4.5,
        fill: 'rgba(11, 13, 17, 0.88)',
        stroke: low ? 'rgba(245, 165, 36, 0.42)' : isSel ? 'rgba(91, 155, 255, 0.65)' : 'rgba(255, 255, 255, 0.16)',
        'stroke-width': 1
      }));
      const label = svgEl('text', {
        x: pillX + 7, y: pillY + 12.8,
        'text-anchor': 'start', fill: '#f1f5f9',
        'font-size': 10.5, 'font-weight': 580,
        'font-family': "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"
      });
      label.textContent = name;
      if (scoreText) {
        const tspan = svgEl('tspan', {dx: 5, fill: low ? '#f5a524' : '#94a3b8', 'font-weight': 600});
        tspan.textContent = scoreText;
        label.append(tspan);
      }
      g.append(label);
    }
    markers.append(g);
  });
}

function eventPoint(event) {
  const matrix = $('stage').getScreenCTM();
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return pixelPoint(p.x, p.y, frame.width, frame.height);
}

function setPan(on) {
  panMode = on;
  $('pan').setAttribute('aria-pressed', String(on));
  $('stage').classList.toggle('pan-mode', on);
}

function resetCamera() {
  zoom = 1;
  viewCenter = null;
  setPan(false);
}

function pointerStart(event) {
  if (busy || drag || !frame || !imageReady || event.ctrlKey || (event.button !== 0 && event.button !== 1)) return;
  const stage = $('stage');
  const onImage = stage.contains(event.target);
  const hit = event.target.closest('[data-name]')?.getAttribute('data-name');
  if (event.altKey && event.button === 0 && onImage) {
    const box = svgEl('rect', {fill: '#ffffff28', stroke: '#fff', 'stroke-width': 1.5,
      'stroke-dasharray': '5 3', 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none'});
    stage.append(box);
    drag = {mode: 'region', origin: eventPoint(event), box};
  } else if (panMode || event.button === 1 || !onImage) {
    if (zoom <= 1) return;
    drag = {mode: 'pan', center: viewCenter};
  } else if (!hit) {
    // A simple click places a point. A background drag pans without changing any label.
    drag = {mode: 'background', center: viewCenter};
  } else {
    selected = hit;
    const p = eventPoint(event);
    // Preserve the offset when grabbing a point by its label or outer ring.
    drag = {mode: 'point', name: hit, offset: {x: frame.points[hit].x - p.x, y: frame.points[hit].y - p.y}};
    renderList(); drawMarkers(); syncActions();
  }
  drag.startX = event.clientX;
  drag.startY = event.clientY;
  drag.pointerId = event.pointerId;
  stage.classList.add('dragging');
  $('viewport').focus({preventScroll: true});
  $('viewport').setPointerCapture(event.pointerId);
  event.preventDefault();
}

function pointerMove(event) {
  if (!drag || drag.pointerId !== event.pointerId) return;
  const dx = event.clientX - drag.startX, dy = event.clientY - drag.startY;
  if (drag.mode === 'background' && Math.hypot(dx, dy) >= 4) drag.mode = 'pan';
  if (drag.mode === 'pan') {
    if (zoom > 1) {
      const scale = stageScale();
      viewCenter = pixelPoint(drag.center.x - dx / scale, drag.center.y - dy / scale, frame.width, frame.height);
      positionStage(scale);
    }
    return;
  }
  if (drag.mode === 'background') return;
  const p = eventPoint(event);
  if (drag.mode === 'region') {
    const {box, origin} = drag;
    box.setAttribute('x', Math.min(origin.x, p.x));
    box.setAttribute('y', Math.min(origin.y, p.y));
    box.setAttribute('width', Math.abs(origin.x - p.x));
    box.setAttribute('height', Math.abs(origin.y - p.y));
    return;
  }
  const firstMove = !drag.point;
  drag.point = {...pixelPoint(p.x + drag.offset.x, p.y + drag.offset.y, frame.width, frame.height),
    valid: true, visibility: frame.points[drag.name].visibility};
  if (firstMove && project().config.report_confidence) renderList();
  drawMarkers();
  renderLoupe();
}

function pointerEnd(event, cancel = false) {
  if (!drag || drag.pointerId !== event.pointerId) return;
  if (!cancel) pointerMove(event);
  const finished = drag;
  drag = null;
  $('stage').classList.remove('dragging');
  if ($('viewport').hasPointerCapture(event.pointerId)) $('viewport').releasePointerCapture(event.pointerId);
  finished.box?.remove();
  if (cancel) { renderList(); drawMarkers(); return; }
  const dx = Math.abs(event.clientX - finished.startX), dy = Math.abs(event.clientY - finished.startY);
  if (finished.mode === 'region') {
    if (dx >= 4 && dy >= 4) zoomToRegion(finished.origin, eventPoint(event));
    return;
  }
  if (finished.mode === 'pan') return;
  if (finished.mode === 'background') {
    if (selected) void act(() => edit({points: {[selected]: {...eventPoint(event), visibility: 'visible'}}}));
    return;
  }
  if (Math.hypot(dx, dy) < 1) { renderList(); drawMarkers(); return; }
  const {x, y, visibility} = finished.point;
  void act(() => edit({points: {[finished.name]: {x, y, visibility}}}));
}

async function edit(change) {
  const id = frame.id;
  $('save-status').textContent = 'Saving…';
  try {
    frame = await request('/api/frame/' + id,
      {project_id: project().id, revision: frame.revision, ...change});
  } catch (error) {
    renderList(); drawMarkers();
    $('save-status').textContent = 'Save failed';
    throw error;
  }
  await applyState(await request('/api/state'));
  if (itemList().some(f => f.id === id)) renderFrame();
  else await selectFrame();
  if (frame?.id === id) $('save-status').textContent = frame.reviewed ? 'Reviewed' : 'Saved';
}

function removedPosition(name) {
  const removed = frame?.removed_points;
  return removed && Object.hasOwn(removed, name) ? removed[name] : null;
}

function removePoint(name) {
  if (!imageReady || !frame || !Object.hasOwn(frame.points, name) || frame.points[name].visibility === 'invisible') return;
  return edit({points: {[name]: {x: null, y: null, visibility: 'invisible'}}});
}

function togglePoint(name) {
  selected = name;
  const prior = removedPosition(name);
  return prior ? edit({points: {[name]: prior}}) : removePoint(name);
}

function toggleAtEvent(event) {
  if (busy || drag || !frame || !imageReady) return;
  let name = event.target.closest('[data-name]')?.getAttribute('data-name');
  if (!name && event.currentTarget === $('stage')) {
    // A removed marker no longer draws or intercepts ordinary placement clicks.
    const transform = $('stage').getScreenCTM();
    let nearest = 12;
    for (const [candidate, position] of Object.entries(frame.removed_points || {})) {
      const p = new DOMPoint(position.x, position.y).matrixTransform(transform);
      const distance = Math.hypot(event.clientX - p.x, event.clientY - p.y);
      if (distance <= nearest) { name = candidate; nearest = distance; }
    }
  }
  if (!name) return;
  event.preventDefault();
  void act(() => togglePoint(name));
}

async function navigate(direction) {
  const visible = itemList();
  const index = visible.findIndex(f => f.id === frame?.id);
  if (index >= 0 && visible[index + direction]) await selectFrame(visible[index + direction].id);
}

async function accept() {
  if (!frame?.annotated || !imageReady) return;
  const visible = itemList();
  const next = visible[visible.findIndex(f => f.id === frame.id) + 1];
  await edit({reviewed: true});
  if (next) await selectFrame(next.id);
  else notice('Frame reviewed. End of this selection.');
}

function toolbarAnchor() {
  const point = frame.points[selected];
  const center = viewCenter || imageCenter();
  const scale = stageScale();
  if (hasXY(point) && Math.abs(point.x - center.x) * scale < $('viewport').clientWidth / 2
      && Math.abs(point.y - center.y) * scale < $('viewport').clientHeight / 2) return point;
  return center;
}

function changeZoom(next, anchor) {
  if (!imageReady || drag) return;
  const newZoom = Math.min(8, Math.max(1, next));
  if (newZoom === zoom) return;
  if (newZoom === 1) resetCamera();
  else {
    viewCenter = zoomCenter(viewCenter || imageCenter(), anchor || toolbarAnchor(), zoom, newZoom, frame.width, frame.height);
    zoom = newZoom;
  }
  layoutStage(); syncActions();
}

function zoomToRegion(a, b) {
  const width = Math.abs(b.x - a.x), height = Math.abs(b.y - a.y);
  if (!width || !height) return;
  const viewport = $('viewport');
  const newScale = fittedScale(width, height, viewport.clientWidth, viewport.clientHeight, 1);
  zoom = Math.min(8, Math.max(1, newScale / (stageScale() / zoom)));
  if (zoom === 1) resetCamera();
  else viewCenter = {x: (b.x + a.x) / 2, y: (b.y + a.y) / 2};
  layoutStage(); syncActions();
}

function wheelZoom(event) {
  if (!imageReady || !frame || view !== 'review' || drag || !event.deltaY) return;
  if (!$('stage').contains(event.target)) return;
  if ((zoom === 1 && event.deltaY > 0) || (zoom === 8 && event.deltaY < 0)) {
    // A regular wheel can continue scrolling the page at the limit. Keep pinch confined to the image.
    if (event.ctrlKey) event.preventDefault();
    return;
  }
  event.preventDefault();
  // Wheel devices can report pixels, lines, or pages. Trackpad pinch reports Ctrl+wheel in Chromium.
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? $('viewport').clientHeight : 1;
  const delta = Math.max(-300, Math.min(300, event.deltaY * unit));
  changeZoom(zoom * 2 ** (-delta / (event.ctrlKey ? 100 : 240)), eventPoint(event));
}

function updateExport() {
  const counts = project()?.counts || {all: 0, reviewed: 0};
  $('all-count').textContent = counts.all;
  $('reviewed-count').textContent = counts.reviewed;
  const n = counts[selection('scope')];
  $('export-count').textContent = `${countText(n)} selected for export`;
  $('export-submit').disabled = !n;
}

async function exportLabels() {
  const label = $('export-submit').textContent;
  $('export-submit').textContent = 'Exporting…';
  $('export-submit').disabled = true;
  try {
    const data = await request('/api/export', {project_id: project().id, format: selection('format'), scope: selection('scope'),
      expected_count: project().counts[selection('scope')]});
    $('export-result').textContent = `Exported ${countText(data.count)} to ${data.path}`;
    $('export-result').hidden = false;
  } finally { $('export-submit').textContent = label; updateExport(); }
}

$('open-form').addEventListener('submit', e => {
  e.preventDefault();
  if ($('image-dir').value.trim()) void act(() => openProject(false));
  else void chooseSystemPath('folder');
});
const videoPicker = setupVideoPicker({
  request, project, browse: () => chooseSystemPath('video'), openProject: showOpenedProject,
  saveCurrentSettings: async () => { if (dirty) await saveSettings(); }
});
$('open-video').onclick = () => videoPicker.open();
$('browse-btn').onclick = () => chooseSystemPath('folder');
$('browse-in-app').onclick = browseFolders;
$('folder-up').onclick = () => { if (currentFolder?.parent) void listFolders(currentFolder.parent, true); };
$('folder-location').onchange = () => { void listFolders($('folder-location').value, true); };
$('folder-path-form').onsubmit = e => { e.preventDefault(); void listFolders($('folder-path').value.trim(), true); };
$('folder-path').oninput = () => {
  ++folderRequest;
  $('choose-folder').disabled = pickerKind === 'video' || $('folder-path').value !== currentFolder?.path;
};
$('cancel-folder').onclick = () => picker.close();
picker.addEventListener('cancel', event => { if ($('cancel-folder').disabled) event.preventDefault(); });
$('choose-folder').onclick = () => act(chooseFolder);
$('demo').onclick = () => act(() => openProject(true));
$('settings').addEventListener('input', event => { if (event.target.type !== 'file') dirty = true; });
$('left-settings').addEventListener('input', event => { if (event.target.type !== 'file') { dirty = true; updateSetupReadiness(); } });
$('keypoints').addEventListener('input', () => renderKeypointAccordion());
$('toggle-kp-text')?.addEventListener('click', () => {
  kpTextMode = !kpTextMode;
  $('settings').classList.toggle('text-mode', kpTextMode);
  $('toggle-kp-text').setAttribute('aria-pressed', String(kpTextMode));
  $('toggle-kp-text').textContent = kpTextMode ? 'Card view' : 'Edit as text';
  if (kpTextMode) $('keypoints').focus();
  else renderKeypointAccordion();
});
$('add-kp-btn')?.addEventListener('click', () => {
  const items = parseKeypointDraft($('keypoints').value);
  const used = new Set(items.map(item => item.name));
  let idx = items.length + 1;
  while (used.has(`point_${idx}`)) idx++;
  items.push({name: `point_${idx}`, definition: ''});
  $('keypoints').value = formatLandmarks(items);
  expandedKpIndex = items.length - 1;
  dirty = true;
  renderKeypointAccordion();
  $('kp-accordion').querySelector('.kp-editor-name')?.focus();
});
$('import-prompt').onclick = () => $('prompt-file').click();
$('prompt-file').onchange = event => {
  const [file] = event.target.files;
  event.target.value = '';
  if (file) void act(async () => {
    const settings = await readPromptFile(file);
    if (settings.keypoints) {
      $('keypoints').value = formatLandmarks(settings.keypoints);
      $('target').value = settings.target;
      $('estimate-occluded').checked = settings.estimate_occluded;
      if (Object.hasOwn(settings, 'report_confidence')) $('report-confidence').checked = settings.report_confidence;
      expandedKpIndex = 0;
      renderKeypointAccordion();
    }
    $('prompt').value = settings.prompt;
    dirty = true;
    $('error').hidden = true;
    const loaded = settings.keypoints ? `template with ${countText(settings.keypoints.length, 'keypoint')}` : 'prompt';
    notice(`Loaded ${loaded} from ${file.name}.`);
  });
};
$('import-skeleton').onclick = () => $('skeleton-file').click();
$('skeleton-file').onchange = event => {
  const [file] = event.target.files;
  event.target.value = '';
  if (file) void act(() => importSkeleton(file));
};
$('provider').onchange = () => { $('api-key').value = ''; configureModel(); updateSetupReadiness(); void refreshModels(); };
$('refresh-models').onclick = () => { void refreshModels(true); };
$('model').onchange = () => {
  customModelChosen = $('model').value === '__custom__';
  showCustomModel();
  updateEfforts($('effort').value);
  updateSetupReadiness();
  if (!$('custom-model').disabled) $('custom-model').focus();
};
$('custom-model').oninput = () => { customModelChosen = true; updateEfforts($('effort').value); updateSetupReadiness(); };
$('save-settings').onclick = () => act(async () => { await saveSettings(); notice('Settings saved.'); });
$('settings').onsubmit = e => { e.preventDefault(); void act(startAnnotation); };
$('run-model').onclick = () => act(runModel);
$('run-all').onclick = () => act(previewBatch);
$('cancel-batch').onclick = () => batchDialog.close();
batchDialog.addEventListener('close', () => { batchRequest = null; });
$('confirm-batch').onclick = () => act(startBatch);
$('stop-batch').onclick = () => act(async () => {
  const {job} = state;
  if (job.running && job.mode === 'all' && !job.stopping) {
    await applyState(await request('/api/run-all/stop', {project_id: project().id, job_id: job.id}));
  }
});
$('change-model').onclick = () => act(async () => {
  await go('setup');
  requestAnimationFrame(() => $('model').focus());
});
for (const tab of document.querySelectorAll('.nav')) tab.onclick = () => act(() => go(tab.dataset.view));
$('go-export').onclick = () => act(() => go('export'));
$('frames').onchange = () => act(() => selectFrame(Number($('frames').value)));
$('prev').onclick = () => act(() => navigate(-1));
$('next').onclick = () => act(() => navigate(1));
function setLabelMode(mode) {
  labelMode = mode;
  $('show-names').checked = mode !== 'off';
  for (const btn of document.querySelectorAll('[data-label-mode]')) {
    const active = btn.dataset.labelMode === mode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  drawMarkers();
}

function setShadowsLifted(on) {
  shadowsLifted = on;
  $('lift-shadows')?.setAttribute('aria-pressed', String(on));
  $('stage').classList.toggle('shadows-lifted', on);
  $('loupe-svg')?.classList.toggle('shadows-lifted', on);
}

async function nudgeSelected(dx, dy) {
  if (!imageReady || !frame || !selected) return;
  const point = frame.points[selected];
  if (!hasXY(point)) return;
  const next = pixelPoint(point.x + dx, point.y + dy, frame.width, frame.height);
  await edit({points: {[selected]: {...next, visibility: point.visibility}}});
}

$('attention').onchange = () => {
  frameFilter = $('attention').checked ? 'check' : 'all';
  void act(() => selectFrame(frame?.id));
};
$('filter-all')?.addEventListener('click', () => {
  frameFilter = 'all';
  $('attention').checked = false;
  void act(() => selectFrame(frame?.id));
});
$('filter-unreviewed')?.addEventListener('click', () => {
  frameFilter = 'unreviewed';
  $('attention').checked = false;
  void act(() => selectFrame(frame?.id));
});
for (const btn of document.querySelectorAll('[data-label-mode]')) {
  btn.addEventListener('click', () => setLabelMode(btn.dataset.labelMode));
}
$('show-names').onchange = () => setLabelMode($('show-names').checked ? 'all' : 'off');
$('show-skeleton').onchange = drawMarkers;
$('lift-shadows')?.addEventListener('click', () => setShadowsLifted(!shadowsLifted));
$('check-badge')?.addEventListener('click', () => {
  if (busy || drag || !frame) return;
  const checks = orderedNames().filter(n => pointNeedsCheck(currentPoint(n)));
  if (!checks.length) return;
  const idx = checks.indexOf(selected);
  selected = checks[(idx + 1) % checks.length];
  renderList(); drawMarkers(); syncActions();
});
$('invisible').onclick = () => act(() => togglePoint(selected));
for (const surface of [$('stage'), $('point-list')]) {
  let controlClick = false;
  surface.addEventListener('pointerdown', event => {
    controlClick = event.button === 0 && event.ctrlKey;
    if (controlClick) toggleAtEvent(event);
  });
  surface.addEventListener('contextmenu', event => {
    // On macOS a Control-click can also emit a native contextmenu event.
    if (controlClick && event.ctrlKey) event.preventDefault();
    else toggleAtEvent(event);
  });
}
$('accept').onclick = () => act(accept);
$('zoom-in').onclick = () => changeZoom(zoom * 2);
$('zoom-out').onclick = () => changeZoom(zoom / 2);
$('zoom-fit').onclick = () => changeZoom(1);
$('pan').onclick = () => setPan(!panMode);
$('viewport').onpointerdown = pointerStart;
$('viewport').onpointermove = pointerMove;
$('viewport').onpointerup = e => pointerEnd(e);
$('viewport').onpointercancel = e => pointerEnd(e, true);
$('viewport').onauxclick = e => { if (e.button === 1 && zoom > 1) e.preventDefault(); };
$('viewport').addEventListener('wheel', wheelZoom, {passive: false});
$('viewport').ondblclick = e => {
  if (e.altKey && imageReady && frame) {
    e.preventDefault();
    changeZoom(zoom / 2, eventPoint(e));
  }
};
new ResizeObserver(layoutStage).observe($('viewport'));
$('dismiss-error').onclick = () => { $('error').hidden = true; };
$('export-form').oninput = () => { $('export-result').hidden = true; updateExport(); };
$('export-form').onsubmit = e => { e.preventDefault(); void act(exportLabels); };
document.addEventListener('keydown', e => {
  if (view !== 'review' || busy || drag || batchDialog.open || e.altKey || e.metaKey || e.ctrlKey) return;
  if (e.target.closest('input, textarea, select, [contenteditable=true]')) return;
  if (e.shiftKey) {
    const nudge = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    if (Object.hasOwn(nudge, e.key)) {
      e.preventDefault();
      void act(() => nudgeSelected(...nudge[e.key]));
    }
    return;
  }
  if (e.repeat) return;
  if (/^[1-9]$/.test(e.key)) {
    const names = orderedNames();
    const target = names[Number(e.key) - 1];
    if (target) {
      e.preventDefault();
      selected = target;
      renderList(); drawMarkers(); syncActions();
    }
    return;
  }
  const shortcuts = {ArrowLeft: () => navigate(-1), ArrowRight: () => navigate(1), Enter: accept, a: accept,
    Delete: () => removePoint(selected), Backspace: () => removePoint(selected)};
  if (e.key === 'Enter' && e.target.closest('button, a')) return;
  if (Object.hasOwn(shortcuts, e.key)) { e.preventDefault(); void act(shortcuts[e.key]); }
});

function applyTheme(theme) {
  const dark = theme !== 'light';
  document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', dark ? '#0b0d11' : '#f4f5f7');
  $('theme-toggle')?.setAttribute('aria-pressed', String(dark));
}

try {
  const savedTheme = localStorage.getItem('keypoint-draft-theme');
  if (savedTheme === 'dark' || savedTheme === 'light') applyTheme(savedTheme);
} catch { /* Ignore storage restrictions. */ }

$('theme-toggle')?.addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  applyTheme(next);
  try { localStorage.setItem('keypoint-draft-theme', next); } catch { /* Ignore storage restrictions. */ }
});

void act(async () => {
  const [catalog, data] = await Promise.all([request('/api/providers'), request('/api/state')]);
  providers = catalog;
  await applyState(data);
  if (project()?.counts.all || state.job.mode === 'all') await go('review');
  else if (project()) setView('setup');
});
