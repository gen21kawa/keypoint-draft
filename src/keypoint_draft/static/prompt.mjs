function textField(value, field, allowEmpty = false) {
  if (typeof value !== 'string') throw new Error(`The ${field} must be text.`);
  if (!allowEmpty && !value.trim()) throw new Error(`The ${field} is empty.`);
  if (/[\u0000\uD800-\uDFFF]/u.test(value)) throw new Error(`The ${field} contains invalid text characters.`);
  return value;
}

function readTemplate(data) {
  if (data.keypoint_draft_template !== 1) throw new Error('This editor supports annotation template version 1.');
  const target = textField(data.target, 'target');
  const prompt = textField(data.prompt, 'prompt');
  if (typeof data.estimate_occluded !== 'boolean') {
    throw new Error('Set "estimate_occluded" to true or false in the template.');
  }
  if ('report_confidence' in data && typeof data.report_confidence !== 'boolean') {
    throw new Error('Set "report_confidence" to true or false in the template.');
  }
  if (!Array.isArray(data.keypoints) || !data.keypoints.length) {
    throw new Error('The template needs an ordered list of keypoints.');
  }
  const seen = new Set();
  const keypoints = data.keypoints.map((point, index) => {
    const name = textField(point?.name, `name of keypoint ${index + 1}`);
    if (seen.has(name)) throw new Error(`Duplicate keypoint name: ${name}`);
    seen.add(name);
    const definition = textField(point.definition === undefined ? '' : point.definition,
                                 `definition of keypoint ${index + 1}`, true);
    return {name, definition};
  });
  const settings = {target, prompt, keypoints, estimate_occluded: data.estimate_occluded};
  if ('report_confidence' in data) settings.report_confidence = data.report_confidence;
  return settings;
}

// Ordinary files supply only prompt text. Marked templates opt in to replacing the landmark setup.
export async function readPromptFile(file) {
  const name = file.name.toLowerCase();
  if (!name.endsWith('.txt') && !name.endsWith('.json')) throw new Error('Choose a .txt or .json prompt file.');
  if (file.size > 1024 * 1024) throw new Error('Choose a prompt file of 1 MiB or less.');

  const bytes = await file.arrayBuffer();
  let prompt;
  try {
    prompt = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
  } catch {
    throw new Error('Save the prompt file as UTF-8 and try again.');
  }
  if (name.endsWith('.json')) {
    let data;
    try {
      data = JSON.parse(prompt);
    } catch {
      throw new Error('Could not read this JSON. Check the quotes and commas in your prompt file.');
    }
    if (data && Object.hasOwn(data, 'keypoint_draft_template')) return readTemplate(data);
    prompt = typeof data === 'string' ? data : data?.prompt;
    if (typeof prompt !== 'string') {
      throw new Error('Use a JSON string or an object with a text field named "prompt".');
    }
  }
  return {prompt: textField(prompt, 'prompt')};
}
