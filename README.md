# Keypoint Draft

Draft landmarks on images or selected video frames with a vision-language model, correct them in a local browser editor, and export training labels for SLEAP or DeepLabCut.

## Launch

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once. With GitHub read access to this repository and Git HTTPS authentication configured, run the following command on macOS, Windows, or Linux. [uv Git authentication](https://docs.astral.sh/uv/concepts/authentication/git/)

```sh
uvx --python 3.12 --from "git+https://github.com/gen21kawa/keypoint-draft.git@v0.8.0" keypoint-draft
```

Your default browser opens the editor. The first launch downloads Python and the required libraries. Choose **Try demo** to review four mouse drawings and export labels without an API key. Keep the terminal open while working. Press Ctrl+C there to exit.

From a source checkout, use `uv run --python 3.12 keypoint-draft`. Add `--no-browser` to print the local URL or `--port 8080` to choose a port.

![The offline demo with nose and tail landmarks colored by simulated confidence, and each score listed beside the image](docs/review.png)

## Choose frames from a video

In Setup, choose **Open video…**, then **Browse…** to select a local recording, or paste its path and choose **Inspect**. Keypoint Draft reads the video locally, counts its frames, and remembers the count. The first scan can take time on long recordings. Common formats include MP4, MOV, MKV, AVI and WebM.

- **Evenly spaced** samples across the recording. Choose how many frames you want.
- **Exact frame numbers** accepts a comma-separated list. Frame numbering starts at 0. Use the slider or enter a number to preview a frame and add it to the list.
- **Visually diverse** compares small RGB thumbnails from across the recording. It clusters similar-looking frames and selects examples near the cluster centers. For long videos it examines up to 512 candidates. Appearance includes the background as well as the subject.
- **All frames** extracts the entire recording as local frame images.

Choose **Extract frames**, then configure the keypoints and choose **Start annotation**. The source video stays on your computer. **Run model** sends only the displayed extracted frame. Reopen the same video to resume, or add more frames to its saved selection. Frame PNGs and project data are saved beside the recording in a folder ending in `.keypoint-draft-video`. A changed recording gets its own version.

## Annotate your images

1. Click **Open folder** and select the directory containing your still images in your Mac, Windows, or Linux system folder chooser. **Browse…** lets you select another folder. On Linux, the editor uses Zenity or KDialog when available. The in-app chooser also works on systems without a desktop dialog. You can always paste a path and press Enter. Use one named target per frame, for example the white mouse in a cage with two mice. Supply single-frame images saved in their display orientation. Subfolders can contain images with the same filename.
2. Describe the target and give annotation instructions such as “Use the animal’s own left and right.” Type the instructions or choose **Load prompt file…** beside **Annotation prompt**. Select a UTF-8 `.txt` or `.json` file up to 1 MiB. JSON accepts a string or an object such as `{"prompt": "Annotate the white mouse."}`. You can edit the imported text and save it with **Save settings** or **Start annotation**. Reopening the project restores the saved text even if you move the prompt file.
   Enter one keypoint per line. A definition after a colon can distinguish sites such as `left_ear: center of the anatomical left ear base`.
   You can also choose **Import skeleton…** and open a SLEAP skeleton (JSON or YAML), a small SLEAP labels file (`.slp`), or a DeepLabCut project’s `config.yaml`. The editor imports the landmark order and body connections from one skeleton. Review or edit the names and definitions before starting. Connections appear between placed points and are included in both exports. The file limit is 2 MiB for JSON/YAML and 32 MiB for SLP. For larger labels files, export the skeleton separately from SLEAP.
3. Choose a provider. Setup loads its catalog of compatible vision models, newest first using the published creation or release date. Undated entries appear last. OpenAI, Gemini, and Claude need an API key to list models for your account. OpenRouter also offers a public list. To refresh with your account, paste a key in the masked field and click **Refresh models**, or set the environment variable before launching. Bundled choices are available offline. You can always select **Custom model…** and type an exact ID. Catalog lookups request model metadata only.
   Select a reasoning effort or keep the provider default. Changing or refreshing the list preserves your selected model.
   **Estimate occluded keypoints** is off by default. Turn it on to let the model estimate an in-frame landmark from visible anatomy. The editor labels such points **Estimated**. Out-of-view landmarks and hidden landmarks the model cannot locate stay empty.
   Turn on **Report confidence** to ask the model how certain it is about each landmark’s position, from 0 to 1. The setting applies the next time you choose **Run model** or confirm **Run all…**. The editor colors scored points from dark purple (low) through teal to yellow (high) and shows the numeric score beside each name. Gray means there is no score for the displayed position. Moving a point by hand clears its model score. These are the model’s own estimates, so use them as a guide when reviewing an image.
4. Choose **Start annotation** to open the editor locally. Place landmarks by hand or click **Run model** on the displayed frame. Run model updates points you already placed when it has a valid position for them. A missing prediction leaves your placement intact. Edits you make during a run take precedence. Repeating a single-frame run with matching settings reapplies the saved prediction without another API call. Use **Change model** to return to Setup, then **Start annotation** to resume the same frame.
   Choose **Run all…** to process every image in the folder or every extracted frame of a video, including frames outside the current review filter. The preview shows the model, the number of matching saved predictions, and the maximum number of API requests. Confirm to start. Run all keeps manual corrections and saves each new prediction for review. You can stop after the current frame. If a run stops or encounters an error, choose **Run all…** again to pick up the remaining frames.
5. In **Annotation**, select a landmark and click the image to place it, or drag its marker to adjust it. Use **Show skeleton** to toggle the connecting lines. The left and right arrow keys move between frames, and **A** accepts the frame and advances. The missing-point filter helps you find frames that need attention.
6. In **Export**, choose all annotated frames or reviewed frames only. The displayed count is the number of frames that will be written. Choose SLEAP or DeepLabCut and use the resulting local path to open your labels.

| Provider | Environment variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| Anthropic Claude | `ANTHROPIC_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |

The editor runs on the loopback interface. A key entered in the browser is held in memory for the local session. Project data and exports are stored beside the input folder under `<folder>.keypoint-draft/`. Reopen the same image folder to resume your project. Human corrections and model predictions are saved separately for each target. Switching models keeps existing annotations available for review and export.

The menu uses the provider's account listing where available. OpenAI and Gemini omit some capability metadata, so the editor also uses documented model families to identify compatible models. For Gemini, the editor uses dated snapshots and Google's published release dates when available. [OpenAI model catalog](https://developers.openai.com/api/docs/models) · [Gemini release notes](https://ai.google.dev/gemini-api/docs/changelog) · [Claude Models API](https://platform.claude.com/docs/en/api/models/list) · [OpenRouter Models API](https://openrouter.ai/docs/api/api-reference/models/get-models)

## Image editor controls

| To | In the annotation editor |
| --- | --- |
| Show or hide connections | Toggle **Show skeleton** below the image. It applies across frames. Saved skeletons and exports keep all connections. |
| Zoom at a spot | Move the pointer over it and scroll up or down. For a placed landmark, select it and use **+** or **−**. |
| Zoom to a region | Hold **Alt** (**Option** on Mac) and drag a box over the image. Alt/Option-double-click to zoom out one step. **Fit** brings the entire image back into view. |
| Pan while zoomed | Drag the image background. Turn on **Pan** to drag from anywhere, including over a landmark. |
| Remove a placed point | Right-click its marker or its keypoint row, or select it and press **Delete** or **Backspace**. The saved coordinates become missing for that frame. |
| Restore a removed point | Select its row and click **Restore point**, or right-click the row or the original location again. The previous position is available after reopening the project. |

The wheel, pan, region zoom, and right-click visibility gestures follow the [SLEAP mouse controls](https://docs.sleap.ai/latest/learnings/gui/#mouse-controls).

## Reuse an annotation setup

Download the example beside **Setup → Annotation prompt**. Edit the target, instructions, ordered keypoint names and definitions, and `estimate_occluded`. Set `report_confidence` to `true` to request scores. Templates that omit this field keep the checkbox’s current setting. Keep `"keypoint_draft_template": 1` so Keypoint Draft recognizes the file as a complete template. Choose **Load prompt file…**, then **Start annotation** to use the settings. [Example template](src/keypoint_draft/static/prompt-template.json)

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

The package and original mouse drawings are distributed under the [MIT license](LICENSE).
