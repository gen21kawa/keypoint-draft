import test from 'node:test';
import assert from 'node:assert/strict';
import {readPromptFile} from '../src/keypoint_draft/static/prompt.mjs';

test('imports multiline instructions and JSON-escaped text from UTF-8 files', async () => {
  const prompt = 'Find the 🐁.\nUse its own left and right.';
  for (const [name, content] of [
    ['mouse.TXT', '\uFEFF' + prompt],
    ['mouse.JSON', JSON.stringify(prompt)],
    ['project.json', '\uFEFF' + JSON.stringify({prompt, target: 'another target', keypoints: ['other']})],
  ]) {
    assert.deepEqual(await readPromptFile(new File([content], name)), {prompt});
  }
});

const template = {
  keypoint_draft_template: 1, target: 'mouse', prompt: 'Use anatomical left.',
  keypoints: [{name: 'right:paw', definition: 'Wrist to paw\ntip'}, {name: 'left paw'}],
  estimate_occluded: false
};

function loadTemplate(fields = {}) {
  return readPromptFile(new File([JSON.stringify({...template, ...fields})], 'template.json'));
}

test('a marked template imports exactly the annotation fields in landmark order', async () => {
  for (const estimate_occluded of [false, true]) {
    const settings = await loadTemplate({estimate_occluded, provider: 'other', model: 'unrelated', api_key: 'unused'});
    assert.deepEqual(settings, {
      target: template.target, prompt: template.prompt, estimate_occluded,
      keypoints: [template.keypoints[0], {name: 'left paw', definition: ''}]
    });
  }
});

test('invalid templates fail as a whole, including unknown versions and invalid landmarks', async () => {
  for (const fields of [
    {keypoint_draft_template: '1'}, {keypoint_draft_template: 2}, {target: ' '}, {prompt: ''},
    {estimate_occluded: undefined}, {estimate_occluded: 'false'}, {report_confidence: 'true'},
    {report_confidence: null}, {keypoints: []}, {keypoints: 'nose'},
    {keypoints: [null]}, {keypoints: [{name: '   '}]}, {keypoints: [{name: 'ear'}, {name: 'ear'}]},
    {keypoints: [{name: 'paw', definition: null}]}, {keypoints: [{name: 'ear', definition: '\ud800'}]}
  ]) {
    await assert.rejects(loadTemplate(fields));
  }
});

test('templates can opt into or out of confidence, and older templates leave the setting alone', async () => {
  assert.equal(Object.hasOwn(await loadTemplate(), 'report_confidence'), false);
  for (const enabled of [true, false]) {
    assert.equal((await loadTemplate({report_confidence: enabled})).report_confidence, enabled);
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
