# Keypoint Draft reference

[Back to the getting-started guide](../README.md)

## Launch from Git or a local copy

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once. With GitHub read access to this repository and Git HTTPS authentication configured, run the following command on macOS, Windows, or Linux. [uv Git authentication](https://docs.astral.sh/uv/concepts/authentication/git/)

```sh
uvx --python 3.12 --from "git+https://github.com/gen21kawa/keypoint-draft.git@v0.9.1" keypoint-draft
```

Your default browser opens the editor. The first launch downloads Python and the required libraries. Choose **Try demo** to review four mouse drawings and export labels without an API key. Keep the terminal open while working. Press Ctrl+C there to exit.

**Try demo** opens the high-resolution drawings in a separate project. To revisit edits you made in version 0.9.0 or earlier, paste `~/.keypoint-draft/demo/frames` into **Image folder path** and click **Open folder**. If you set `KEYPOINT_DRAFT_DEMO_DIR`, open the `frames` folder inside that location.

From a source checkout, use `uv run --python 3.12 keypoint-draft`. Add `--no-browser` to print the local URL or `--port 8080` to choose a port.

## Check an API key environment variable

If the editor asks for a key you thought you had set, run this check in the terminal you use to launch the app. It prints only **Key found** or **Key missing**. For another provider, substitute its [environment variable name](../README.md#set-an-api-key-before-launch).

**Mac or Linux (Zsh or Bash)**

```sh
printenv GEMINI_API_KEY | grep -q '[^[:space:]]' && echo 'Key found' || echo 'Key missing'
```

**Windows (PowerShell)**

```powershell
if ([string]::IsNullOrWhiteSpace($env:GEMINI_API_KEY)) { 'Key missing' } else { 'Key found' }
```

**Key missing:** follow the [key setup instructions](../README.md#set-an-api-key-before-launch). **Key found:** launch the app from this terminal, select the matching provider, and click **Refresh models** to check access to its model list. An already running app picks up a changed terminal setting when you restart it.

## Model settings

The editor runs on the loopback interface. A key entered in the browser is held in memory for the local session. Project data and exports are stored beside the input folder under `<folder>.keypoint-draft/`. Reopen the same image folder to resume your project. Human corrections and model predictions are saved separately for each target. Switching models keeps existing annotations available for review and export.

The menu uses the provider's account listing where available. OpenAI and Gemini omit some capability metadata, so the editor also uses documented model families to identify compatible models. For Gemini, the editor uses dated snapshots and Google's published release dates when available. [OpenAI model catalog](https://developers.openai.com/api/docs/models) · [Gemini release notes](https://ai.google.dev/gemini-api/docs/changelog) · [Claude Models API](https://platform.claude.com/docs/en/api/models/list) · [OpenRouter Models API](https://openrouter.ai/docs/api/api-reference/models/get-models)

## Image editor controls

| To | In the annotation editor |
| --- | --- |
| Show or hide connections | Toggle **Skeleton** in the image toolbar. It applies across frames. Saved skeletons and exports keep all connections. |
| Zoom at a spot | Move the pointer over it and scroll up or down. For a placed landmark, select it and use **+** or **−**. |
| Zoom to a region | Hold **Alt** (**Option** on Mac) and drag a box over the image. Alt/Option-double-click to zoom out one step. **Fit** brings the entire image back into view. |
| Pan while zoomed | Drag the image background. Turn on **Pan** to drag from anywhere, including over a landmark. |
| Remove a placed point | Right-click its marker or its keypoint row, or select it and press **Delete** or **Backspace**. The saved coordinates become missing for that frame. |
| Restore a removed point | Select its row and click **Restore point**, or right-click the row or the original location again. The previous position is available after reopening the project. |

The wheel, pan, region zoom, and right-click visibility gestures follow the [SLEAP mouse controls](https://docs.sleap.ai/latest/learnings/gui/#mouse-controls).

## Reuse an annotation setup

Download the example beside **Setup → Annotation prompt**. Edit the target, instructions, ordered keypoint names and definitions, and `estimate_occluded`. Set `report_confidence` to `true` to request scores. Templates that omit this field keep the checkbox’s current setting. Keep `"keypoint_draft_template": 1` so Keypoint Draft recognizes the file as a complete template. Choose **Load from file…**, then **Start annotation** to use the settings. [Example template](../src/keypoint_draft/static/prompt-template.json)

Use the prompt for camera orientation, subject identification, and anatomical cues. List each landmark in `keypoints` so the model has a named entry to return. The editor supplies the frame ID, image dimensions, coordinate system, visibility rules, and response format on every run.

## Annotation costs

After each model request, including during **Run all**, the editor shows the latest cost in USD alongside the frame and model. **Project total** adds the costs across frames and models for that image folder or video project. It is saved locally and available when you reopen the project. Reapplying a saved prediction and running the offline demo each cost $0.

OpenRouter supplies a charge in its response. If you bring your own provider key through OpenRouter, the editor combines its fee with the reported upstream inference cost when both are available. Direct OpenAI, Gemini, and Claude requests use token counts and published standard API rates to estimate cost. Account discounts, free tiers, and credits can change what you pay. [OpenRouter usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting) · [OpenAI pricing](https://developers.openai.com/api/docs/pricing) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)

The total includes priced requests even when the model returned an incomplete annotation. If usage or pricing is unavailable, the editor flags the unpriced run and shows a subtotal for the known costs. Projects created before cost tracking show totals from the upgrade onward.

## Export compatibility

- **SLEAP** writes editable user instances with embedded image pixels to a portable `.slp` file. For a video project, labeled frames share one video and retain their original frame numbers. The labeled pixels stay available after moving the .slp away from the source.
- **DeepLabCut** writes `config.yaml`, original-size PNGs, matching CSV and HDF5 label tables, and a reference to the original movie for a video project. Keep that movie available. Image-folder projects include lossless videos grouping stills by image size. `frame-map.csv` maps each exported frame to its source. Open the config in DeepLabCut. If you move the project, update its project and video paths in the config.
- Coordinates are floating-point pixel centers measured from the original image’s top-left corner. Missing landmarks are exported with NaN coordinates. SLEAP saves estimated coordinates with visibility set to false. DeepLabCut saves the coordinates in its x/y label table, which has no separate visibility field.

## Development checks

```sh
uv run --python 3.12 python -m unittest discover -s tests -v
```

For browser coordinate, keypoint parsing, prompt import, and cost display checks, run `node --test tests/geometry.test.mjs tests/prompt.test.mjs tests/costs.test.mjs`. The offline provider tests use simulated API responses. The export tests read back the written image pixels, coordinates and missing values. The following command also exercises the downstream application readers and training-data generators in an isolated environment:

```sh
uv run --isolated --python 3.12 --with deeplabcut==3.0.3 --with sleap==1.6.6 --with sleap-nn==0.3.5 python -m unittest discover -s tests -p test_exports.py -v
```

For the optional browser release check, install Playwright in the test environment and run `playwright install chromium`. Set `KEYPOINT_DRAFT_BROWSER_TEST=1` and run the unittest command above. The test drives the browser, restarts the app, and reads back the corrected landmarks from both export formats.

The package and original mouse drawings are distributed under the [MIT license](../LICENSE).
