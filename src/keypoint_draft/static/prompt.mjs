// Only the extracted text becomes part of the project's annotation settings.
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
    prompt = typeof data === 'string' ? data : data?.prompt;
    if (typeof prompt !== 'string') {
      throw new Error('Use a JSON string or an object with a text field named "prompt".');
    }
  }
  if (!prompt.trim()) throw new Error('The prompt is empty. Add your annotation instructions to the file.');
  if (/[\u0000\uD800-\uDFFF]/u.test(prompt)) throw new Error('The prompt contains invalid text characters.');
  return prompt;
}
