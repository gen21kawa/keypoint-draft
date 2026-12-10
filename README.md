# Keypoint Draft

Label landmarks such as a mouse’s nose, ears, or paws in photos and video frames. An AI model can place the first set of points. You can drag them into position, then open the labels in SLEAP or DeepLabCut for training.

## 🎬 Watch the walkthrough

Watch the model place a missing tail tip, then see how to correct a nose point and export the reviewed frames to SLEAP and DeepLabCut. **1 minute 27 seconds, with captions.**

https://github.com/user-attachments/assets/4b2d0850-29eb-45a0-86d5-9dc5edc09c3d

📄 **Preprint** · Genji Kawakita, [Vision-language models as zero-shot annotators for animal pose estimation](https://arxiv.org/abs/2612.13460v1).

## 🚀 Open the app for the first time

**1. Install the launcher once.** The launcher is called **uv**. It sets up Python 3.12 and the app’s libraries in a separate environment for you. You can skip installing Python, creating a Conda environment, or setting up a GPU. Open **Terminal** on Mac or Linux, or **PowerShell** on Windows. Copy the line for your computer, paste it, and press **Enter**. [Official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

Mac or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows:

```powershell
winget install --id=astral-sh.uv -e
```

**2. Check that Git is installed.** The launcher uses Git to download Keypoint Draft. Run this command in your terminal.

```sh
git --version
```

If you see a version number, continue to step 3. If the command is missing, install Git and open a new terminal window. [Download Git](https://git-scm.com/downloads)

**3. Open Keypoint Draft.** For the demo or manual labeling, go straight to the command below. To use a model, you can paste your provider’s API key into the editor later. If you prefer to set the key in your terminal, follow [Set an API key before launch](#set-an-api-key-before-launch) first. From any folder, run:

```sh
uvx --python 3.12 --from "git+https://github.com/gen21kawa/keypoint-draft.git@v0.9.1" keypoint-draft
```

If an older version is running, press **Ctrl+C** in its terminal, then run the command above. Keep the terminal open while you work. If the browser doesn’t open automatically, copy the address starting with `http://127.0.0.1` from the terminal into your browser. Use the same launch command next time.

### Set an API key before launch

An **environment variable** is a named setting that a terminal passes to the apps it starts. Use this option if you want Keypoint Draft to pick up your key automatically. You only need a key for the provider you choose.

| Provider | Name to use |
| --- | --- |
| Google Gemini | `GEMINI_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic Claude | `ANTHROPIC_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |

<details>
<summary>Set a key in Terminal (Mac or Linux) or PowerShell (Windows)</summary>

These examples use Gemini. For another provider, replace `GEMINI_API_KEY` with its name from the table. Run the line for your computer, then paste the key **when prompted** and press **Enter**.

**Mac or Linux (Zsh or Bash)**

```sh
printf 'Paste your API key and press Enter: '; IFS= read -rs GEMINI_API_KEY && export GEMINI_API_KEY; printf '\n'
```

**Windows (PowerShell)**

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Paste your API key and press Enter' -AsSecureString)).Password
```

Run the **step 3 launch command in that same terminal window**. In **Setup → Model**, select the matching provider, leave **API key** blank, and click **Refresh models**. The setting lasts until you close that terminal.

**Already had the editor open?** Launch it from the terminal where you set the key and use the browser tab it opens. An earlier editor session keeps its original settings. [Check whether your terminal has the key](docs/reference.md#check-an-api-key-environment-variable).

</details>

## 🐭 Try it with one mouse

The offline demo comes with four labeled mouse drawings at 2048 × 1152 pixels. You can zoom in and edit them for free. You only need an AI provider account when you want a model to label your own images.

1. Click **Try demo**. You’ll see a mouse with points on its nose and tail.
2. Drag the nose marker a little. Your edit saves automatically. To practice placing a missing point, select its name in the **Keypoints** list, then click its location on the image.
3. Click **Accept & next** to mark this frame as reviewed and move on.
4. To try an export, open **Export**, choose **Reviewed frames only**, select **SLEAP**, and click **Export labels**. The app shows where it saved your labeled file.

![Mouse demo in the annotation editor, with editable landmarks on the image and their names in the panel on the right](docs/review.png)

## 📍 Label your own images or video

**Choose what to label.** In **Setup**, click **Open folder** for a folder of photos. For a recording, click **Open video… → Browse…** and select the file. Choose **Evenly spaced** and enter a small number such as `5` to try frames from across the recording. Click **Extract frames**. You can also pick exact frame numbers (starting at 0), visually diverse frames, or every frame. Video selection happens on your computer.

**Describe the landmarks.** Choose one subject per image. Under **Annotation prompt**, write what you would tell another person doing the labeling. For example, “Label the white mouse. Use the mouse’s own left and right.” Under **Keypoints**, use **+ Add keypoint** to add a name and an optional definition, or choose **Edit as text** to paste a list like this.

```text
nose: tip of the snout
left_ear: center of the mouse’s left ear base
right_ear: center of the mouse’s right ear base
```

If your lab gave you instructions in a text file or a Keypoint Draft JSON template, click **Load from file…**. If you already have a SLEAP skeleton or DeepLabCut project, use **Import skeleton…** to load landmark names and connections.

**Try the model on one image.** Under **Model**, choose OpenAI, Gemini, Claude, or OpenRouter. Paste your provider’s API key into **API key**. This is the private code that gives the app access to your provider account. For Gemini, you can get one from [Google AI Studio](https://aistudio.google.com/api-keys). Click **Refresh models**, choose a **Vision model**, and leave **Reasoning effort** at the provider default if you’re unsure. The app keeps the pasted key for this session.

Click **Start annotation** to open the editor. You can label by hand immediately. Click **Run model** when you want the provider to label the displayed frame. Review the result before running more. The editor shows the latest cost and project total when pricing is available. Running the model again on a frame can replace hand-placed points with its predictions.

**Run more when you’re ready.** Click **Run all…** to see how many images the batch will process and the maximum number of API requests. Confirm to start. This covers the folder or the frames you extracted from the video. A batch preserves manual corrections and saves each finished frame. If the connection drops, use **Run all…** again with the same settings to continue from the remaining frames.

## 💾 Review, save, and export

| What you want to do | How to do it |
| --- | --- |
| Zoom in on a feature | Point at it and scroll. Drag the background to pan. Click **Fit** to see the whole image again. |
| Fine-tune a point | Select a point to see a magnified view. Hold **Shift** and press an arrow key to move it one pixel. |
| Remove or restore one point | Right-click the point, or select its name and press **Delete**. Choose **Restore point** to bring back its previous position. |
| Show or hide connecting lines | Toggle **Skeleton** in the image toolbar when your project has connections. |
| Find uncertain placements | Enable **Report confidence** in Setup before a model run. Purple indicates a low model score and yellow a high one. The list shows each score. Hand-edited positions appear gray. |
| Handle hidden landmarks | Leave **Estimate occluded keypoints** off to keep hidden points empty. Turn it on to allow estimates from visible anatomy. |
| Mark a frame as reviewed | Press **A** or click **Accept & next**. |

**Come back later.** Edits save automatically beside your original images or video. Keep the source and the project folder together. Press **Ctrl+C** in the terminal to close the app. To continue, launch it again and reopen the same image folder or video.

**Take your labels into training.** Open **Export**, choose all annotated frames or reviewed frames only, check the count, and click **Export labels** for your chosen format.

- **SLEAP:** Open the exported `.slp` file. It contains the labeled images and editable points.
- **DeepLabCut:** Open the exported project’s `config.yaml`. Keep the labeled images and coordinate files together in the exported folder. For video projects, keep the original video available.

For additional shortcuts, reusable templates, API key environment variables, cost calculations, export formats, and developer tests, see the [reference guide](docs/reference.md).

[MIT license](LICENSE)
