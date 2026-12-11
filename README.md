# Basketball Play Search

**Search an NBA broadcast by what happened on the court.** Ask a question, read the commentary behind the answer, and jump to the moment in the game. For a selected play, compare the broadcast frame with a top-down estimate of where players were standing.

I built this because I wanted to answer questions I actually ask while watching basketball: Who hit that three? What did the referee call? Where was everyone when the play broke down? The useful part was making the answer easy to check. Every example leads back to the broadcast.

![Gradio walkthrough showing Anthony Davis's three-pointer evidence and Draymond Green's foul with a broadcast frame and court map](docs/images/gradio-evidence.jpg)

## The game

On May 19, 2021, the **Los Angeles Lakers beat the Golden State Warriors 103–100** in the Western Conference Play-In Tournament at Staples Center. Stephen Curry scored 37 points, Anthony Davis scored 25, and LeBron James hit the go-ahead three with 58.2 seconds left. The project uses the NBA's full-game replay. The timestamps below are offsets in that video. [NBA game summary](https://www.nba.com/game/0052000121) · [Full broadcast](https://www.youtube.com/watch?v=LPDnemFoqVk)

| Find in the broadcast | What the app shows |
| --- | --- |
| [1:10:33 · Who made the three?](https://www.youtube.com/watch?v=LPDnemFoqVk&t=4233s) | The live Q&A returned **Anthony Davis**, cited **1:10:33–1:10:37**, and surfaced the call that names him. |
| [3:30 · Why did play stop?](https://www.youtube.com/watch?v=LPDnemFoqVk&t=210s) | The extraction run identified a **loose-ball foul on Draymond Green**. The same offset connects the [JSON record](play-analysis/demo-play.json), the annotated frame, and the court projection. |

## Run the app

Create a Python 3.12 environment and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the URL printed by Gradio. **Watch the evidence** opens the saved examples without loading model weights. **Ask a question** runs live retrieval and generation. The first request downloads and loads the Qwen model, so a GPU is recommended. Try **“Who took the three-pointer described around 1:10:33 in the broadcast?”**

<details>
<summary>See the live question interface</summary>

![Gradio Ask a question tab with an example question and separate answer and commentary fields](docs/images/gradio-question.jpg)

</details>

## From a camera angle to a court map

| Broadcast frame with detections | Top-down player estimates |
| --- | --- |
| ![Broadcast frame at 3:30 with player detections around the left basket](play-analysis/demo/frame.png) | ![Regenerated top-down court view with detections concentrated on the left half](play-analysis/demo/court.png) |

The side-by-side view makes the geometry and model behavior visible. The action is concentrated on the left half, and overlapping detections cluster under the basket. The frame also shows a spurious box near the baseline. Colors show two groups of visually similar player crops. This is a single-frame projection with estimated locations.

<details>
<summary>See four more court views</summary>

These are four of the [65 archived projections](play-analysis/court-maps). Each image keeps its original play ID. The labels below are broadcast offsets from the [candidate play archive](play-analysis/plays.json).

| [Play 1 · 1:06](https://www.youtube.com/watch?v=LPDnemFoqVk&t=66s) | [Play 12 · 12:34](https://www.youtube.com/watch?v=LPDnemFoqVk&t=754s) |
| --- | --- |
| ![Archived court projection for play 1](play-analysis/court-maps/play_1_court.png) | ![Archived court projection for play 12](play-analysis/court-maps/play_12_court.png) |
| **[Play 24 · 33:52](https://www.youtube.com/watch?v=LPDnemFoqVk&t=2032s)** | **[Play 46 · 1:07:44](https://www.youtube.com/watch?v=LPDnemFoqVk&t=4064s)** |
| ![Archived court projection for play 24](play-analysis/court-maps/play_24_court.png) | ![Archived court projection for play 46](play-analysis/court-maps/play_46_court.png) |

</details>

## How it works

The **broadcast timestamp** connects three workflows. It lets the app cite the commentary, validate a play record, and seek to the corresponding frame.

| Workflow | Technologies | What they do |
| --- | --- | --- |
| Audio and transcript | **FFmpeg**, **faster-whisper large-v3** | Convert broadcast audio to mono PCM and transcribe it into timestamped segments. |
| Commentary search | **Sentence Transformers**, **MiniLM**, **NumPy** | Embed transcript chunks and rank them by cosine similarity using normalized vectors. Use the original timed segments when a question supplies an explicit offset. |
| Answers and play extraction | **Qwen2.5-7B-Instruct**, **Hugging Face Transformers**, **PyTorch**, **Accelerate** | Generate answers from retrieved commentary and extract candidate plays into JSON. Validate required fields and accept only timestamps that resolve to supplied segments. |
| Video and court geometry | **OpenCV**, **Roboflow Inference**, **Supervision**, **Roboflow Sports** | Seek to a video frame, detect players and court landmarks, and apply a planar homography to project the bottom-center of each detection onto an NBA court diagram. |
| Player crop grouping | **SigLIP**, **UMAP**, **scikit-learn K-means** | Use Roboflow Sports’ prebuilt classifier. SigLIP encodes each player crop, UMAP reduces the feature vectors to three dimensions, and K-means groups similar crops into two colors. |
| Interface and execution | **Python**, **Gradio**, **Jupyter**, **NYU Torch / Slurm** | Browse the saved examples and submit live questions in Gradio. Inspect workflow details in notebooks. Run GPU verification on Torch. |

## Reproduce the outputs

```bash
python -m basketball_search.plays 03:30
```

For court regeneration, install OpenCV, `inference-gpu`, `supervision==0.27.0rc4`, `tqdm`, and the [basketball branch of Roboflow Sports](https://github.com/roboflow/sports/tree/feat/basketball). Use a GPU environment with matching CUDA builds of PyTorch and torchvision. Set `ROBOFLOW_API_KEY` in your environment and provide a local copy of the broadcast.

```bash
python -m basketball_search.court /path/to/game.mp4 03:30
```

Start with [app.py](app.py) for the interface, [basketball_search/](basketball_search/) for the implementation, and the [commentary](commentary-qa/commentary.ipynb) and [play analysis](play-analysis/play_analysis.ipynb) notebooks for interactive walkthroughs.

## What I verified

- A real request to the running Gradio server on Torch returned Anthony Davis, cited the correct broadcast interval, and included the supporting commentary.
- A fresh extraction on Torch returned the Draymond Green foul. Local parser checks covered valid records, missing fields, malformed JSON, and out-of-segment timestamps.
- The court notebook regenerated both demo images on Torch. I compared the map with the annotated frame and checked that the 65 archived maps matched their original image files byte for byte.

The verification covers these selected moments from one broadcast. Player locations are estimates, and appearance clusters can mix uniforms when detections overlap. The archive is available for inspection as candidate output.

## Credits

- Game footage and official game details from the [NBA broadcast](https://www.youtube.com/watch?v=LPDnemFoqVk) and [NBA game summary](https://www.nba.com/game/0052000121).
- Detection and court geometry from [Roboflow Sports](https://github.com/roboflow/sports/tree/feat/basketball). Player crop grouping uses its [TeamClassifier implementation](https://github.com/roboflow/sports/blob/feat/basketball/sports/common/team.py).
- Model and library references for [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
