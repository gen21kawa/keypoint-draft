# Keypoint Draft

Label landmarks such as a mouse’s nose, ears, or paws in photos and video frames. An AI model can place the first set of points. You can drag them into position, then open the labels in SLEAP or DeepLabCut for training.

**New here? Start with the mouse demo.** It comes with four labeled drawings you can edit for free. You only need an AI provider account when you want a model to label your own images.

## Open the app for the first time

**1. Download Keypoint Draft.** Sign in to GitHub and download the [v0.8.0 ZIP file](https://github.com/gen21kawa/keypoint-draft/archive/refs/tags/v0.8.0.zip) in your browser. If GitHub shows “404”, ask the person who shared the app to grant your GitHub account access to the private repository. Double-click the ZIP on Mac, or right-click and choose **Extract All** on Windows. On Linux, use your file manager’s **Extract Here** action. Keep the extracted folder somewhere easy to find.

**2. Install the launcher once.** The launcher is called **uv**. It downloads the right version of Python and the packages the app needs. Open **Terminal** on Mac or Linux, or **PowerShell** on Windows. Copy the line for your computer, paste it, and press **Enter**. [Official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

Mac or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows:

```powershell
winget install --id=astral-sh.uv -e
```

**3. Launch Keypoint Draft.** Open a **new terminal window in the extracted folder** (the one containing `README.md` and `pyproject.toml`). On Mac, right-click the folder in Finder and choose **Services → New Terminal at Folder**. On Windows or Linux, open the folder, right-click an empty area, and choose **Open in Terminal** if available. You can also open a fresh terminal, type `cd ` (include the space), drag the extracted folder into the window, and press **Enter**. Paste this line and press **Enter**:

```sh
uv run --python 3.12 keypoint-draft
```

Wait for the editor to open in your browser. If it doesn’t open automatically, copy the address starting with `http://127.0.0.1` from the terminal into your browser. Keep the terminal open while you work. Next time, repeat just step 3. If you already use Git and uv, you can also [launch directly from GitHub with one command](docs/reference.md#launch-from-git-or-a-local-copy).

## Try it with one mouse

1. Click **Try demo**. You’ll see a mouse with points on its nose and tail.
2. Drag the nose marker a little. Your edit saves automatically. To practice placing a missing point, select its name in the **Keypoints** list, then click its location on the image.
3. Click **Accept & next** to mark this frame as reviewed and move on.
4. To try an export, open **Export**, choose **Reviewed frames only**, select **SLEAP**, and click **Export labels**. The app shows where it saved your labeled file.

![Mouse demo in the annotation editor, with editable landmarks on the image and their names in the panel on the right](docs/review.png)

## Label your own images or video

**Choose what to label.** In **Setup**, click **Open folder** for a folder of photos. For a recording, click **Open video… → Browse…** and select the file. Choose **Evenly spaced** and enter a small number such as `5` to try frames from across the recording. Click **Extract frames**. You can also pick exact frame numbers (starting at 0), visually diverse frames, or every frame. Video selection happens on your computer.

**Describe the landmarks.** Choose one subject per image. Under **Annotation prompt**, write what you would tell another person doing the labeling. For example, “Label the white mouse. Use the mouse’s own left and right.” In **Keypoints**, enter one name per line. Add a short definition if the location needs explaining:

```text
nose: tip of the snout
left_ear: center of the mouse’s left ear base
right_ear: center of the mouse’s right ear base
```

If your lab gave you instructions in a text file or a Keypoint Draft JSON template, click **Load prompt file…**. If you already have a SLEAP skeleton or DeepLabCut project, use **Import skeleton…** to load landmark names and connections.

**Try the model on one image.** Under **Model connection**, choose OpenAI, Gemini, Claude, or OpenRouter. Paste your provider’s API key into **API key**. This is the private code that gives the app access to your provider account. For Gemini, you can get one from [Google AI Studio](https://aistudio.google.com/api-keys). Click **Refresh models**, choose a **Vision model**, and leave **Reasoning effort** at the provider default if you’re unsure. The app keeps the pasted key for this session.

Click **Start annotation** to open the editor. You can label by hand immediately. Click **Run model** when you want the provider to label the displayed frame. Review the result before running more. The editor shows the latest cost and project total when pricing is available. Running the model again on a frame can replace hand-placed points with its predictions.

**Run more when you’re ready.** Click **Run all…** to see how many images the batch will process and the maximum number of API requests. Confirm to start. This covers the folder or the frames you extracted from the video. A batch preserves manual corrections and saves each finished frame. If the connection drops, use **Run all…** again with the same settings to continue from the remaining frames.

## Review, save, and export

| What you want to do | How to do it |
| --- | --- |
| Zoom in on a feature | Point at it and scroll. Drag the background to pan. Click **Fit** to see the whole image again. |
| Remove or restore one point | Right-click the point, or select its name and press **Delete**. Choose **Restore point** to bring back its previous position. |
| Show or hide connecting lines | Toggle **Show skeleton** below the image when your project has connections. |
| Find uncertain placements | Enable **Report confidence** in Setup before a model run. Purple indicates a low model score and yellow a high one. The list shows each score. Hand-edited positions appear gray. |
| Handle hidden landmarks | Leave **Estimate occluded keypoints** off to keep hidden points empty. Turn it on to allow estimates from visible anatomy. |
| Mark a frame as reviewed | Press **A** or click **Accept & next**. |

**Come back later.** Edits save automatically beside your original images or video. Keep the source and the project folder together. Press **Ctrl+C** in the terminal to close the app. To continue, launch it again and reopen the same image folder or video.

**Take your labels into training.** Open **Export**, choose all annotated frames or reviewed frames only, check the count, and click **Export labels** for your chosen format.

- **SLEAP:** Open the exported `.slp` file. It contains the labeled images and editable points.
- **DeepLabCut:** Open the exported project’s `config.yaml`. Keep the labeled images and coordinate files together in the exported folder. For video projects, keep the original video available.

For additional shortcuts, reusable templates, API key environment variables, cost calculations, export formats, and developer tests, see the [reference guide](docs/reference.md).

[MIT license](LICENSE)
