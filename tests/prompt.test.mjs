import test from 'node:test';
import assert from 'node:assert/strict';
import {readPromptFile} from '../src/keypoint_draft/static/prompt.mjs';

test('imports multiline instructions and JSON-escaped text from UTF-8 files', async () => {
  const prompt = 'Find the 🐁.\nUse its own left and right.';
  for (const [name, content] of [
    ['mouse.TXT', '\uFEFF' + prompt],
    ['mouse.JSON', JSON.stringify(prompt)],
    ['project.json', '\uFEFF' + JSON.stringify({prompt, model: 'separate setting'})],
  ]) {
    assert.equal(await readPromptFile(new File([content], name)), prompt);
  }
});

test('rejects unreadable files, invalid JSON and empty or nontext prompts', async () => {
  for (const [name, content, error] of [
    ['notes.csv', 'nose,tail', /\.txt or .json/],
    ['notes.txt', new Uint8Array([0xff, 0xfe, 0x41, 0]), /UTF-8/],
    ['notes.txt', '  \r\n', /empty/],
    ['notes.json', '{broken}', /read this JSON/],
    ['notes.json', '{"model":"other"}', /field named "prompt"/],
    ['notes.json', '{"prompt":5}', /field named "prompt"/],
    ['notes.json', JSON.stringify('\ud800'), /invalid text/],
    ['notes.txt', new Uint8Array(1024 * 1024 + 1), /1 MiB/],
  ]) {
    await assert.rejects(readPromptFile(new File([content], name)), error);
  }
});
