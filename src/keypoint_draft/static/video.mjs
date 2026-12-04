// Select video frames on the local server before starting an annotation project.
export function setupVideoPicker({request, browse, project, saveCurrentSettings, openProject}) {
  const $ = id => document.getElementById(id);
  const dialog = $('video-dialog');
  let source = null;
  let previousProjectId = null;
  let operation = '';
  let inspection = 0;
  let previewTimer;

  function status(text, problem = false) {
    $('video-status').textContent = text;
    $('video-status').classList.toggle('problem', problem);
  }

  function setOperation(value) {
    operation = value;
    dialog.setAttribute('aria-busy', String(!!value));
    for (const id of ['video-path', 'browse-video', 'inspect-video', 'video-fields', 'resume-video', 'extract-video']) {
      $(id).disabled = !!value;
    }
    $('cancel-video').disabled = value === 'open';
  }

  function clearPreview() {
    clearTimeout(previewTimer);
    const image = $('video-preview');
    image.onload = null;
    image.onerror = null;
    image.hidden = true;
    image.removeAttribute('src');
    $('video-preview-status').textContent = '';
    $('add-preview').disabled = true;
  }

  function preview() {
    clearPreview();
    if (!source || $('video-method').value !== 'exact') return;
    const index = $('preview-index').valueAsNumber;
    if (!Number.isInteger(index) || index < 0 || index >= source.total_frames) return;
    $('preview-slider').value = index;
    $('video-preview-status').textContent = 'Loading frame…';
    previewTimer = setTimeout(() => {
      const image = new Image();
      image.id = 'video-preview';
      image.alt = 'Video frame ' + index;
      image.hidden = true;
      $('video-preview').replaceWith(image);
      image.onload = () => {
        image.hidden = false;
        $('video-preview-status').textContent = '';
        $('add-preview').disabled = false;
      };
      image.onerror = () => { $('video-preview-status').textContent = 'Could not load this frame preview.'; };
      image.src = '/api/video/preview?' + new URLSearchParams({path: source.path, source_id: source.source_id, frame: index});
    }, 200);
  }

  function resetSource() {
    clearPreview();
    source = null;
    $('video-selection').hidden = true;
    $('resume-video').hidden = true;
    $('video-existing').hidden = true;
    $('extract-video').hidden = true;
    $('video-indices').setCustomValidity('');
    status('');
  }

  function selectMethod() {
    const method = $('video-method').value;
    const exact = method === 'exact';
    const sample = method === 'uniform' || method === 'diverse';
    $('sample-video-frames').hidden = !sample;
    $('exact-video-frames').hidden = !exact;
    $('video-count').disabled = !sample;
    $('video-indices').disabled = !exact;
    $('preview-index').disabled = !exact;
    $('video-method-help').textContent = {
      uniform: 'Sample across the length of the recording.',
      diverse: 'Sample frames with different visual appearances.',
      exact: 'Frame numbers start at zero.',
      all: 'Extract every frame as a local image.'
    }[method];
    preview();
  }

  async function inspect(path) {
    if (!dialog.open || !path || operation) return;
    const ticket = ++inspection;
    resetSource();
    $('video-path').value = path;
    setOperation('inspect');
    status('Reading the video…');
    try {
      const result = await request('/api/video/inspect', {path});
      if (!dialog.open || inspection !== ticket) return;
      source = result;
      $('video-path').value = source.path;
      $('video-total').textContent = `${source.total_frames} frames · numbered 0 to ${source.total_frames - 1}`;
      $('video-count').max = source.total_frames;
      $('video-count').value = Math.min(20, source.total_frames);
      for (const id of ['preview-index', 'preview-slider']) {
        $(id).max = source.total_frames - 1;
        $(id).value = 0;
      }
      $('video-indices').value = '';
      $('video-method').value = 'uniform';
      selectMethod();
      const saved = source.selected.length;
      $('resume-video').hidden = !saved;
      $('video-existing').hidden = !saved;
      $('video-existing').textContent = saved ? `${saved} saved ${saved === 1 ? 'frame' : 'frames'}. New selections are added to this project.` : '';
      $('extract-video').textContent = saved ? 'Add frames' : 'Extract frames';
      $('video-selection').hidden = false;
      $('extract-video').hidden = false;
      status('');
    } catch (error) {
      if (dialog.open && inspection === ticket) status(error.message, true);
    } finally {
      if (inspection === ticket) setOperation('');
    }
  }

  function exactNumbers() {
    const input = $('video-indices');
    input.setCustomValidity('');
    const text = input.value.trim();
    if (!text) return [];
    const tokens = text.split(',').map(part => part.trim());
    if (tokens.some(t => !/^\d+$/.test(t) || Number(t) >= source.total_frames)) {
      input.setCustomValidity(`Enter frame numbers from 0 to ${source.total_frames - 1}, separated by commas.`);
      input.reportValidity();
      return null;
    }
    return [...new Set(tokens.map(Number))];
  }

  async function extract(method) {
    if (operation || !source) return;
    const body = {path: source.path, source_id: source.source_id, previous_project_id: previousProjectId, method};
    if (method === 'exact') {
      const indices = exactNumbers();
      if (!indices?.length) return;
      body.indices = indices;
    } else if (method === 'uniform' || method === 'diverse') body.count = $('video-count').valueAsNumber;
    setOperation('open');
    status(method === 'resume' ? 'Opening saved frames…' : 'Selecting and extracting frames locally…');
    try {
      if (project()?.id === previousProjectId && project()?.video_source?.path === source.path) {
        await saveCurrentSettings();
      }
      const data = await request('/api/video/open', body);
      await openProject(data);
      dialog.close();
    } catch (error) {
      status(error.message, true);
    } finally {
      setOperation('');
    }
  }

  $('browse-video').onclick = browse;
  $('video-path').oninput = resetSource;
  $('video-path-form').onsubmit = event => { event.preventDefault(); void inspect($('video-path').value.trim()); };
  $('video-method').onchange = selectMethod;
  $('preview-index').oninput = preview;
  $('preview-index').onkeydown = event => {
    if (event.key === 'Enter') { event.preventDefault(); preview(); }
  };
  $('preview-slider').oninput = () => {
    $('preview-index').value = $('preview-slider').value;
    preview();
  };
  $('add-preview').onclick = () => {
    const indices = exactNumbers();
    if (!indices) return;
    const index = $('preview-index').valueAsNumber;
    if (!indices.includes(index)) indices.push(index);
    $('video-indices').value = indices.join(', ');
  };
  $('video-indices').oninput = () => $('video-indices').setCustomValidity('');
  $('video-selection').onsubmit = event => { event.preventDefault(); void extract($('video-method').value); };
  $('resume-video').onclick = () => { void extract('resume'); };
  $('cancel-video').onclick = () => dialog.close();
  dialog.oncancel = event => { if (operation === 'open') event.preventDefault(); };
  dialog.onclose = () => { ++inspection; resetSource(); setOperation(''); };
  return {
    open() {
      previousProjectId = project()?.id ?? null;
      $('video-path').value = project()?.video_source?.path || '';
      dialog.showModal();
      if ($('video-path').value) void inspect($('video-path').value);
    },
    inspect
  };
}
